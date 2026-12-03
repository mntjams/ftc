"""The public CLI exposes authoritative generation results without IR imports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = {
    "shared_entry.cu",
    "shared_interface.f90",
    "scoped-runtime.json",
    "common_functions.cuh",
}


def compile_report(tmp_path, body, *arguments, entry="advance"):
    source = tmp_path / "input.f90"
    source.write_text(
        f"module ordinary\ncontains\nsubroutine {entry}(a,b,n,m)\n"
        "real(8),intent(inout)::a(:,:),b(:,:)\ninteger,intent(in)::n,m\n"
        "integer::i,j\nreal(8)::temporary\n"
        f"{body}\nend subroutine\nend module\n"
    )
    output = tmp_path / "generated"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "--input",
            str(source),
            "--kernel",
            entry,
            "--output-dir",
            str(output),
            "--json",
            *arguments,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result, json.loads(result.stdout), output


def test_json_generation_preserves_ordered_dependences_and_verbose_stderr(
    tmp_path,
):
    result, report, output = compile_report(
        tmp_path,
        """
do j=1,m
  do i=1,n
    b(i,j)=a(i,j)*2.0_8
  enddo
enddo
do j=1,m
  do i=2,n
    a(i,j)=b(i-1,j)+3.0_8
  enddo
enddo
""",
        "--verbose",
    )
    assert result.returncode == 0, result.stderr
    assert report["supported"]
    assert report["reason"] is None
    assert report["parallel_regions"] == 2
    assert report["kernel"] == "advance"
    assert set(report["outputs"]) >= OUTPUTS
    assert {path.name for path in output.iterdir()} == set(report["outputs"])
    assert report["artifact_schema_version"] == 2
    assert "generated_cpp_impl.cpp" not in report["outputs"]
    assert "offload" not in report
    assert report["execution_plan"].count("parallel legality PROVEN") == 2
    graph = report["scoped"]["graph_execution"]
    assert graph["runtime_api"] == "fort_scope_graph_enqueue_v1"
    assert [group["regions"] for group in graph["groups"]] == [[0], [1]]
    assert "Normalized IR:" in result.stderr


def test_json_generation_reports_conditional_and_imperfect_regions(tmp_path):
    result, report, _ = compile_report(
        tmp_path,
        """
if(n>1) then
  do j=1,m
    temporary=a(1,j)
    do i=2,n
      if(a(i,j)>0.0_8) then
        b(i,j)=a(i,j)+temporary
      else
        b(i,j)=temporary
      endif
    enddo
    b(1,j)=temporary
  enddo
else
  do j=1,m
    b(1,j)=a(1,j)
  enddo
endif
""",
    )
    assert result.returncode == 0, result.stderr
    assert report["parallel_regions"] == 2
    assert "host conditional" in report["execution_plan"]
    assert "retained sequential loops: 1" in report["execution_plan"]
    assert len(report["scoped"]["region_execution"]) == 2


@pytest.mark.parametrize(
    ("entry", "body", "reason", "arguments"),
    [
        ("advance", "do i=2,n\na(i,1)=a(i-1,1)\nenddo", "RAW", ()),
        (
            "advance",
            "do i=1,n\na(i,1)=2.0_8\nenddo",
            "conflicts",
            ("--common-header", "shared_entry.cu"),
        ),
    ],
)
def test_json_rejection_does_not_publish_or_replace_outputs(
    tmp_path, entry, body, reason, arguments
):
    output = tmp_path / "generated"
    output.mkdir()
    before = {filename: "existing " + filename for filename in OUTPUTS}
    for filename, text in before.items():
        (output / filename).write_text(text)
    result, report, _ = compile_report(tmp_path, body, *arguments, entry=entry)
    assert result.returncode != 0
    assert report["supported"] is False
    assert reason in report["reason"]
    assert report["outputs"] == []
    assert {path.name: path.read_text() for path in output.iterdir()} == before


def test_json_generation_distinguishes_valid_host_only_entry(tmp_path):
    result, report, _ = compile_report(tmp_path, "a(1,1)=b(1,1)+1.0_8")
    assert result.returncode == 0, result.stderr
    assert report["supported"]
    assert report["parallel_regions"] == 0


def test_json_candidate_list_retains_existing_record_shape(tmp_path):
    compile_report(tmp_path, "do i=1,n\na(i,1)=2.0_8\nenddo")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "--input",
            str(tmp_path / "input.f90"),
            "--list-candidates",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    (record,) = json.loads(result.stdout)
    assert set(record) == {
        "module",
        "name",
        "qualified_name",
        "path",
        "line",
        "annotated",
        "supported",
        "reason",
    }
    assert record["supported"]
    # A host-thread budget the compiler cannot use is the command's error, not every candidate's reason.
    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "compiler",
            "--input",
            str(tmp_path / "input.f90"),
            "--list-candidates",
            "--json",
            "--host-threads",
            "0",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert refused.returncode != 0
    assert (
        "Host thread budget must be positive" in refused.stdout + refused.stderr
    )
