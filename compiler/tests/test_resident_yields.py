"""What a preparation yields, and how two preparations compare."""

import json
import shutil
from pathlib import Path

import pytest

from compiler.resident.application import load, prepare
from compiler.resident.yields import (
    compare,
    reasons_of,
    statements_of,
    yield_of,
)
from compiler.tests.resident_application_support import (
    fortran_compiler,
    required_fortran,
)

ROOT = Path(__file__).resolve().parents[2]


def package(*entries):
    # An entry of the walls runs one loop inside its parallel ones, in each of two regions.
    return {
        "entries": [
            {
                "region": {
                    "procedure": procedure,
                    "source_loop_spans": [[1, 2]] * nests,
                },
                "entry": {
                    "region_execution": [
                        {"sequential_loops": int(procedure.endswith("walls"))}
                    ]
                    * 2
                },
            }
            for procedure, nests in entries
        ]
    }


def rejected(procedure, reason, **flags):
    return {"procedure": procedure, "reason": reason, **flags}


def test_a_yield_counts_nests_by_procedure_and_names_the_statements_that_leave_the_device():
    summary = {
        "rejected": [
            rejected(
                "m::step", "/tmp/build/fort_inline_1.f90:12: Cannot parallelize"
            ),
            rejected(
                "m::step",
                "unsupported inline numerical statement: Exit_Stmt",
                leave=True,
            ),
        ]
    }
    audit = [
        {"procedure": "m::step", "text": "CALL  finish(a)", "access": "leave"},
        {"procedure": "m::step", "text": "CALL show(a)", "access": "arrays"},
        {"procedure": "m::walls", "text": "CALL peek", "access": "publish"},
    ]
    found = yield_of(
        [package(("m::step", 2), ("m::step", 1), ("m::walls", 1))],
        summary,
        audit,
    )
    assert found == {
        "compiled": {"step": 3, "walls": 1},
        "host": {"step": 2},
        "sequential": {"walls": 2},
        "accesses": {"step": 1},
        "leaves": ["step: (a loop nest)", "step: CALL finish(a)"],
        "publishes": ["walls: CALL peek"],
    }
    # A procedure goes by its name within its module, which it may leave for another.
    assert (
        yield_of(
            [package(("other::step", 3), ("m::walls", 1))], {"rejected": []}, []
        )["compiled"]
        == found["compiled"]
    )
    assert statements_of(audit) == {"step": ["CALL show(a)"]}
    # The reasons go without the files they were found in.
    assert reasons_of(summary) == {
        "step": [
            "Cannot parallelize",
            "unsupported inline numerical statement: Exit_Stmt",
        ]
    }


def test_more_on_the_host_or_a_new_way_off_the_device_is_worse_and_the_reverse_is_better():
    before = {
        "compiled": {"m::step": 3, "m::walls": 1, "m::moved": 2},
        "host": {"m::step": 1, "m::walls": 1},
        "sequential": {"m::walls": 2},
        "accesses": {"m::step": 1, "m::walls": 2},
        "leaves": ["m::step: CALL finish(a)"],
        "publishes": [],
    }
    found = {
        "compiled": {"m::step": 2, "m::walls": 2},
        "host": {"m::step": 2},
        "sequential": {"m::step": 2, "m::walls": 1},
        "accesses": {"m::step": 4, "m::walls": 1},
        "leaves": ["m::walls: IF (masked) CALL correct(a)"],
        "publishes": ["m::step: CALL peek"],
    }
    worse, better = compare(
        before,
        found,
        {"m::step": ["unsupported inline numerical statement: Exit_Stmt"]},
        {"m::step": ["CALL show(a)", "IF (kinds(1) == 3) THEN"]},
    )
    # The nests of a procedure that entries no longer cover are no loss by themselves: they may have moved to
    # another procedure. Where they ended up on the host, or behind a host statement, that shows.
    assert worse == [
        "m::step: 2 loop nests stay on the host, 1 before (unsupported inline numerical statement: Exit_Stmt)",
        "m::step: entries run 2 loops one iteration after another, 0 before",
        "m::step: 4 host statements take arrays from the device, 1 before"
        "\n      CALL show(a)\n      IF (kinds(1) == 3) THEN",
        "m::walls: 1 host statements end the stay on the device, 0 before\n      IF (masked) CALL correct(a)",
        "m::step: 1 host statements bring every value back, 0 before\n      CALL peek",
    ]
    assert better == [
        "m::walls: 0 loop nests stay on the host, 1 before",
        "m::walls: entries run 1 loops one iteration after another, 2 before",
        "m::walls: 1 host statements take arrays from the device, 2 before",
        "m::step: 0 host statements end the stay on the device, 1 before",
    ]
    assert compare(before, before, {}) == ([], [])
    # A statement that ends the stay as it did, with another text, is the statement it was.
    reworded = {**before, "leaves": ["m::step: CALL finish(a, rows)"]}
    assert compare(before, reworded, {}) == ([], [])


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_preparation_says_what_it_yields_and_is_compared_with_an_earlier_one_on_request(
    tmp_path, capsys
):
    application = load(ROOT / "benchmarks/cdu/cdu.toml")
    first = prepare(
        application,
        {},
        tmp_path / "first",
        variant="default",
        fortran=required_fortran(),
    )
    found = first["yields"]
    assert sum(found["compiled"].values()) >= 4
    assert found["host"] == {}
    assert (
        json.loads((tmp_path / "first/prepared.json").read_text())["yields"]
        == found
    )
    # The same preparation yields what the earlier one did.
    capsys.readouterr()
    prepare(
        application,
        {},
        tmp_path / "same",
        variant="default",
        fortran=required_fortran(),
        earlier=tmp_path / "first",
    )
    assert (
        f"yields what the one in {tmp_path / 'first'} does"
        in capsys.readouterr().out
    )

    # The sources change under the description: one loop of a nest now needs what its last iteration left,
    # so it runs its iterations one after another. Every nest is still in an entry, and the results are right.
    shutil.copytree(ROOT / "benchmarks/cdu", tmp_path / "cdu")
    kernel = tmp_path / "cdu/src/cdu.f90"
    assert "          arr(i,j,k) = val\n" in kernel.read_text()
    kernel.write_text(
        kernel.read_text().replace(
            "          arr(i,j,k) = val\n",
            "          arr(i,j,k) = val + 0 * arr(i-1,j,k)\n",
        )
    )
    changed = load(tmp_path / "cdu/cdu.toml")
    with pytest.raises(
        ValueError, match="yields less than the one in"
    ) as failure:
        prepare(
            changed,
            {},
            tmp_path / "less",
            variant="default",
            fortran=required_fortran(),
            earlier=tmp_path / "first",
        )
    assert (
        "set: entries run 1 loops one iteration after another, 0 before"
        in str(failure.value)
    )
    # What was prepared is there to look at, and the other way round it is the better one.
    assert json.loads((tmp_path / "less/prepared.json").read_text())["yields"][
        "sequential"
    ] == {"set": 1}
    capsys.readouterr()
    prepare(
        application,
        {},
        tmp_path / "more",
        variant="default",
        fortran=required_fortran(),
        earlier=tmp_path / "less",
    )
    assert (
        f"Better than in {tmp_path / 'less'}: set: entries run 0 loops one iteration after another, 1 before"
        in capsys.readouterr().out
    )
    # A directory without a preparation, or with one that does not say what it yields, is none to compare with.
    with pytest.raises(ValueError, match="No preparation to compare with"):
        prepare(
            application,
            {},
            tmp_path / "none",
            variant="default",
            fortran=required_fortran(),
            earlier=tmp_path / "missing",
        )
    # Said before anything is prepared.
    assert not (tmp_path / "none").exists()
    (tmp_path / "first/prepared.json").write_text(
        json.dumps(
            {key: value for key, value in first.items() if key != "yields"}
        )
    )
    with pytest.raises(
        ValueError, match="does not say what its preparation yields"
    ):
        prepare(
            application,
            {},
            tmp_path / "old",
            variant="default",
            fortran=required_fortran(),
            earlier=tmp_path / "first",
        )
