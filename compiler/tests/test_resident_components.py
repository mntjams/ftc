"""An allocatable array that one object of derived type holds is bound like any array."""

import re

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.scopes.resident_entries import export_resident_entries
from compiler.tests.resident_application_support import required_fortran
from compiler.tests.resident_components_support import PROCEDURES, PROFILING


def prepared_text(directory, text):
    module = directory / "profiling.f90"
    module.write_text(text)
    prepared = prepare(
        ResidentProject((module,), Selection(PROCEDURES)),
        directory / "prepared",
        fortran=required_fortran(),
    )
    return prepared, (directory / "prepared/sources/profiling.f90").read_text()


def procedure(text, name):
    return re.split(
        r"\nend (?:subroutine|function)", text[text.index(name) :], maxsplit=1
    )[0]


def test_nests_bind_the_arrays_of_an_object_and_host_code_asks_for_them_by_where_they_stand(
    tmp_path,
):
    prepared, text = prepared_text(tmp_path, PROFILING)
    assert prepared["selection"]["rejected"] == []
    planes = procedure(text, "subroutine planes")
    # Each array is bound under the object's name, with its own bounds.
    for name in ("energy", "flux"):
        assert (
            f"=resident%bind_real64(current%{name},lbound(current%{name}),.true., &\n"
            in planes
        )
        assert f"          lbound(current%{name},1), &\n" in planes
    # The procedure bound to the type of the mean is handed the object. It asks for the array it reads by
    # the name it has there, and for the one it changes through its polymorphic dummy.
    assert prepared["followed"] == ["profiling::add"]
    add = procedure(text, "subroutine add")
    order = [
        "fort_host1 = allocated(profs%energy)",
        "fort_host2 = allocated(self%energy)",
        "if (fort_host1) call resident%observe([ &\n          resident%held(profs%energy)])",
        "if (fort_host2) call resident%host_takes([ &\n          resident%held(self%energy)])",
        "self%energy = self%energy + weight * profs%energy",
    ]
    assert [add.index(item) for item in order] == sorted(
        add.index(item) for item in order
    )
    step = procedure(text, "subroutine step")
    # A function that is not looked into is handed the object whole: every array of it comes up to date.
    peak = step[
        step.index("call mean%add(current, dt)") : step.index(
            "largest = max(largest, peak(current))"
        )
    ]
    for name in ("energy", "flux"):
        assert f"resident%held(current%{name})" in peak
    assert "host_modify" not in peak
    assert "publish" not in peak
    # An array of the same type and name in an object of a list is not one that entries bind here as such,
    # but may be one in memory: no access to one array covers it, so every value comes back.
    last = step[step.index("largest = max(largest, peak(current))") :]
    assert (
        "if (resident%active) call resident%publish()\nruns(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt"
        in last
    )


def test_an_object_that_is_assigned_whole_gives_up_what_entries_keep_of_its_arrays(
    tmp_path,
):
    text = PROFILING.replace(
        "runs(1)%profs%flux(1) = runs(1)%profs%flux(1) + dt\n",
        "if (dt < 0) current = runs(1)%profs\n",
    )
    prepared, text = prepared_text(tmp_path, text)
    finding = next(
        item for item in prepared["audit"] if "current = runs" in item["text"]
    )
    assert (finding["access"], finding["arrays"]) == (
        "arrays",
        ["current%energy", "current%flux"],
    )
    step = procedure(text, "subroutine step")
    # The assignment may allocate the arrays anew: the domain lets go of them first.
    assert "call resident%release(current%energy)" in step
    assert "call resident%release(current%flux)" in step


BOUND = """module types
implicit none
type t
  real :: total(3)
contains
  procedure :: add
  procedure :: peak
end type
type(t) :: state
contains
subroutine add(self, w)
  class(t), intent(inout) :: self
  real, intent(in) :: w(3)
  self%total = self%total + w
end subroutine
function peak(self) result(p)
  class(t), intent(in) :: self
  real :: p
  p = maxval(self%total)
end function
end module
module sel
use types
implicit none
contains
subroutine step(w, out)
  real :: w(3), out
  integer :: k
  do k = 1, 3
    state%total(k) = 0
  end do
  do k = 1, 3
    call state%add(w)
  end do
  out = state%peak()
end subroutine
end module
"""


def test_the_object_of_a_type_bound_procedure_is_handed_to_it_with_its_arrays(
    tmp_path,
):
    source = tmp_path / "types.f90"
    source.write_text(BOUND)
    exported = export_resident_entries(
        [source], ["sel::step"], tmp_path / "exported"
    )
    # The loop that calls add through state stays on the host: add changes what state holds.
    (loop,) = exported["rejected"]
    assert ("types::state%total", "write") in {
        (item["resource"], item["access"]) for item in loop["arrays"]
    }
    # A function bound to the type is a call too: peak reads what state holds, and its statements are followed.
    assert exported["followed"] == ["types::peak"]
    (statement,) = (
        item
        for item in exported["host_statements"]
        if item["procedure"] == "sel::step"
    )
    assert statement["calls"] == ["types::peak"]
    assert [
        (item["resource"], item["access"]) for item in statement["arrays"]
    ] == [("types::state%total", "read")]


def test_what_host_code_does_through_an_associate_name_it_does_to_the_array(
    tmp_path,
):
    source = tmp_path / "m.f90"
    source.write_text("""module m
implicit none
real :: a(10), b(10)
contains
subroutine s(n)
integer :: n, i
do i = 1, n
  a(i) = a(i) + 1
end do
associate (p => a)
  p(1) = 0
  b(2) = p(2)
  associate (q => p, p => b)
    q(3) = p(3)
  end associate
end associate
end subroutine
end module
""")
    exported = export_resident_entries(
        [source], ["m::s"], tmp_path / "exported"
    )
    uses = {
        statement["text"]: [
            (item["resource"], item["name"], item["access"])
            for item in statement["arrays"]
        ]
        for statement in exported["host_statements"]
    }
    # The statements ask for a by the name they see it under.
    assert uses["p(1) = 0"] == [("m::a", "p", "write")]
    assert uses["b(2) = p(2)"] == [
        ("m::a", "p", "read"),
        ("m::b", "b", "write"),
    ]
    # An inner construct may associate a name with an outer associate name, and give an outer one another array.
    assert uses["q(3) = p(3)"] == [
        ("m::a", "q", "write"),
        ("m::b", "p", "read"),
    ]
