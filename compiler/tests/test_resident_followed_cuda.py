"""
Host code that selected routines call, at run time: it finds its arrays where
its statements stand.
"""

import pytest

from compiler.tests.resident_application_support import (
    build_programs,
    count_launches,
    run_twins,
)
from compiler.tests.source_paths import RESIDENT

pytestmark = pytest.mark.cuda

# clear is host code that step calls with a part of the array the entries keep,
# and with all of it as a section.
SWEEPS = RESIDENT / "followed/sweeps/sweeps.f90"

MAIN = RESIDENT / "followed/sweeps/sweeping.f90"


def test_part_of_kept_array_that_followed_host_code_changes_is_hosts_for_call(
    tmp_path,
    resident_builder,
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (SWEEPS,),
        {"sweeping": MAIN},
        ("sweeps::step", "sweeps::relax"),
    )

    # The main program runs in the stay it enters, and is looked at like a
    # followed routine.
    assert prepared["followed"] == ["$program::sweeping", "sweeps::clear"]

    # The routine asks for the array it is handed where its statements stand,
    # also for a part of an array that stands there in one piece.
    found = {
        (finding["routine"], finding["access"])
        for finding in prepared["audit"]
        if finding["routine"].startswith("sweeps::")
    }
    assert found == {("sweeps::clear", "arrays")}

    device, native = run_twins(binaries, "sweeping", tmp_path)
    assert device.output == native.output
    assert count_launches(device.trace) > 0


# A field of several components: one routine takes a component at a time,
# another all of them, and host code reads all of them where only some may be
# kept.
COMPONENTS = RESIDENT / "followed/components/components.f90"

FIELDS = RESIDENT / "followed/components/fields.f90"


def test_array_that_is_bound_whole_and_part_by_part_is_kept_as_it_was_bound_last(
    tmp_path,
    resident_builder,
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (COMPONENTS,),
        {"fields": FIELDS},
        ("components::step", "components::smooth", "components::scale"),
    )
    summary = prepared["selection"]
    assert summary["rejected"] == []

    device, native = run_twins(binaries, "fields", tmp_path)

    # The sum that host code prints in every step is of all components, of which
    # the last smoothing kept one.
    assert device.output == native.output

    # Every nest ran on the device: four smoothings and a scaling in each of the
    # two steps.
    # The mask is not allocated, and one element stands for it.
    launches = count_launches(device.trace)
    assert launches == 2 * 5

    # Each of the two places said once that it took the array from the other.
    assert (
        "\n".join(device.trace).count(
            "Resident array is kept on the device anew as it is bound at components::smooth::a"
        )
        == 1
    )
    assert (
        "\n".join(device.trace).count(
            "Resident array is kept on the device anew as it is bound at components::scale::c"
        )
        == 1
    )
    assert "cannot be kept" not in "\n".join(device.trace)


# raise keeps the element fields of the gases on the device.
# The host loops that follow call routines that reach those fields on their own:
# sum_rates calls a function of its module, and the loops of buoyancy call
# routines that name the gases through a USE of their own, one of which changes
# a field.
GASES = RESIDENT / "followed/forces/forces.f90"

BUOYANT = RESIDENT / "followed/forces/buoyant.f90"


def test_host_code_finds_kept_element_fields_that_routines_it_calls_reach(
    tmp_path,
    resident_builder,
):
    prepared, binaries = build_programs(
        tmp_path,
        resident_builder,
        (GASES,),
        {"buoyant": BUOYANT},
        (
            "gases::raise",
            "gases::sum_rates",
            "forces::buoyancy",
            "forces::buoyancy::apply",
            "forces::buoyancy::damp",
        ),
    )

    # The loop of raise is the one entry: the other loops print, and stay.
    assert prepared["selection"]["entries"] == 1

    device, native = run_twins(binaries, "buoyant", tmp_path)
    assert device.output == native.output

    # Each host loop reads the fields as the device raised them: the sums of
    # theta, then the rates.
    # The field that halve changes is the host's, so the second raise starts
    # from the halved values.
    assert device.output.split() == [
        *["6021.00"] * 4,
        "72.00",
        *["2.00", "2.50", "3.00"],
    ]

    # Both calls of raise ran on the device.
    launches = count_launches(device.trace)
    assert launches == 2
