"""ASSOCIATE constructs in the loops of selected procedures are written out as the variables they name."""

import os
import subprocess
from pathlib import Path

import pytest

from compiler.resident.associations import expand_associations
from compiler.resident.build import build
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import (
    cuda_toolchain,
    fortran_compiler,
    required_fortran,
)

HEAD = """module lists
  implicit none
  type point
    integer :: i, k
    real(8) :: weight
    real(8) :: x(3)
  end type
  type(point), allocatable :: points(:)
  real(8), allocatable :: flux(:), a(:), b(:,:)
contains
  subroutine step(n)
    integer, intent(in) :: n
    integer :: j, m
"""
TAIL = """  end subroutine
end module
"""


def written(body):
    return expand_associations(HEAD + body + TAIL, ["lists::step"])


def test_the_names_of_a_construct_in_a_loop_become_the_variables_they_stand_for():
    text, records = written("""    do j = 1, n
      associate(p => points(j), w => a(j))
        if (p%k > 0) flux(p%i) = flux(p%i) + p%weight * w ! p stays p in a comment
        w = w + p%x(2)
      end associate
    end do
""")
    assert (
        text
        == HEAD
        + """    do j = 1, n
        if (points(j)%k > 0) flux(points(j)%i) = flux(points(j)%i) + points(j)%weight * a(j) ! p stays p in a comment
        a(j) = a(j) + points(j)%x(2)
    end do
"""
        + TAIL
    )
    assert records == [
        {"procedure": "lists::step", "line": 15, "names": ["p", "w"]}
    ]


def test_an_inner_construct_is_written_out_with_the_names_of_the_outer_one():
    text, records = written("""    do j = 1, n
      associate(p => points(j))
        associate(c => p%x(m))
          c = c + 1
        end associate
      end associate
    end do
""")
    assert "          points(j)%x(m) = points(j)%x(m) + 1\n" in text
    assert "associate" not in text.split("integer :: j, m\n", 1)[1]
    assert [record["names"] for record in records] == [["p"], ["c"]]


def test_a_keyword_and_a_string_are_no_uses_of_a_name():
    text, _records = written("""    do j = 1, n
      associate(p => a(j))
        call report(p, p = 1, label = 'p')
      end associate
    end do
""")
    assert "        call report(a(j), p = 1, label = 'p')\n" in text


def test_a_comment_before_a_construct_stays_before_its_statements():
    text, records = written("""    do j = 1, n
      ! The weight of the point.
      associate(w => a(j))
        w = 2 * w
      end associate
    end do
""")
    assert (
        "      ! The weight of the point.\n        a(j) = 2 * a(j)\n    end do\n"
        in text
    )
    assert records == [{"procedure": "lists::step", "line": 16, "names": ["w"]}]


def test_a_component_after_a_blank_is_no_use_of_a_name():
    text, _records = written("""    do j = 1, n
      associate(p => points(j), k => m)
        p % k = k
      end associate
    end do
""")
    assert "        points(j) % k = m\n" in text


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            """    do j = 1, n
      associate(c => b(:, j))
        c(1) = 0
      end associate
    end do
""",
            "the selector of c is no variable with scalar subscripts: b(:, j)",
        ),
        (
            """    do m = 1, n
      associate(p => points(j))
        j = j + 1
        p%k = 0
      end associate
    end do
""",
            "the construct changes j, which a selector's subscripts read",
        ),
        (
            """    do j = 1, n
      associate(w => a(j))
        deallocate(a)
      end associate
    end do
""",
            "the construct gives a other storage",
        ),
        (
            """    do j = 1, n
      associate(c => m, w => a(m))
        c = c + 1
        w = 0
      end associate
    end do
""",
            "the construct changes m, which a selector's subscripts read",
        ),
        (
            """    do m = 1, n
      associate(p => points(j))
        do j = 1, 2
          p%k = 0
        end do
      end associate
    end do
""",
            "the construct changes j, which a selector's subscripts read",
        ),
    ],
)
def test_a_construct_whose_names_could_mean_other_variables_stays(body, reason):
    text, records = written(body)
    assert text == HEAD + body + TAIL
    assert records == [
        {"procedure": "lists::step", "line": 15, "reason": reason}
    ]


def test_a_construct_outside_every_loop_and_other_procedures_are_left_alone():
    body = """    associate(p => points(1))
      p%k = 0
    end associate
"""
    assert written(body) == (HEAD + body + TAIL, [])
    looped = "    do j = 1, n\n      associate(p => points(j))\n        p%k = 0\n      end associate\n    end do\n"
    assert expand_associations(HEAD + looped + TAIL, ["lists::other"]) == (
        HEAD + looped + TAIL,
        [],
    )


@pytest.mark.skipif(
    fortran_compiler() is None,
    reason="GNU Fortran is required for preprocessing",
)
def test_a_loop_over_points_that_associates_each_is_an_entry(tmp_path: Path):
    source = tmp_path / "lists.f90"
    source.write_text(
        HEAD
        + """    do j = 1, size(points)
      associate(p => points(j))
        if (p%k > 0) a(p%i) = 2 * p%weight
      end associate
    end do
"""
        + TAIL
    )
    result = prepare(
        ResidentProject((source,), Selection(("lists::step",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert (
        result["selection"]["entries"],
        result["selection"]["rejected"],
    ) == (1, [])
    assert [
        (record["procedure"], record["names"])
        for record in result["associations"]
    ] == [("lists::step", ["p"])]


MAIN = """program main
use lists
implicit none
integer :: j
allocate(points(40), a(60), flux(60), b(2, 2))
do j = 1, 40
  points(j) = point(mod(7 * j, 60) + 1, mod(j, 3), 0.1d0 * j, [1d0, 2d0, 3d0])
end do
a = 0
!$fort enter
call step(40)
!$fort leave
print '(es25.17)', sum(a)
!$fort close
end program
"""


@pytest.mark.cuda
def test_a_loop_over_points_that_associates_each_runs_on_the_device(
    tmp_path: Path,
):
    nvcc, host, fortran, architecture = cuda_toolchain()
    module, source = tmp_path / "lists.f90", tmp_path / "main.f90"
    module.write_text(
        HEAD
        + """    do j = 1, size(points)
      associate(p => points(j))
        if (p%k > 0) a(p%i) = 2 * p%weight
      end associate
    end do
"""
        + TAIL
    )
    source.write_text(MAIN)
    project = ResidentProject(
        (module, source), Selection(("lists::step",), minimum_nests=1)
    )
    prepared = prepare(project, tmp_path / "prepared", fortran=fortran)
    binaries = build(
        prepared,
        tmp_path / "built",
        name="main",
        programs={"main": source},
        fortran=fortran,
        cxx=host,
        nvcc=nvcc,
        architecture=architecture,
        jobs=min(8, os.cpu_count() or 2),
    )

    def run(name, **variables):
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("FORT_")
        }
        environment.update(
            OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", **variables
        )
        result = subprocess.run(
            [str(binaries[name])],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return result.stdout, result.stderr

    output, trace = run("main", FORT_RUNTIME_TRACE="1")
    assert output == run("main-native")[0]
    assert (
        sum(
            line.startswith(
                ("FORT_SCOPED launch ", "FORT_SCOPED graph_kernel ")
            )
            for line in trace.splitlines()
        )
        == 1
    )
