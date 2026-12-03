"""A procedure that a nest takes in addresses the arrays it is handed by the bounds it declares for them."""

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_application_support import required_fortran
from compiler.tests.resident_helper_arrays_support import GRADS


def test_a_helper_shifts_its_dummy_by_its_own_bounds_and_hands_it_on_as_it_came(
    tmp_path,
):
    source = tmp_path / "grads.f90"
    source.write_text(GRADS)
    prepared = prepare(
        ResidentProject((source,), Selection(("grads::sums",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["rejected"] == []
    entry = next((tmp_path / "prepared/extracted").glob("*.f90")).read_text()
    # The nest reads its own array by the bounds it has there, and hands the helpers another.
    assert (
        "u((i + 3) - fort_region_lb_u_1 + 1, (j + 3) - fort_region_lb_u_2 + 1)"
        in entry
    )
    function = entry[
        entry.index("PURE FUNCTION fort_helper_0") : entry.index(
            "PURE SUBROUTINE fort_helper_1"
        )
    ]
    # The function names its dummy like the nest names an array of its own: the element it reads is the
    # one its declaration says, and the array goes on to the procedure it calls as it came.
    assert "CALL fort_helper_1(i, j, u, g)" in function
    assert "u((i) - (- 1) + 1, (j) - (- 1) + 1)" in function
    assert (
        "fort_region_lb_u"
        not in entry[entry.index("PURE FUNCTION fort_helper_0") :]
    )
