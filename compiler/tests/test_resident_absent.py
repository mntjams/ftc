"""One element stands for an array that nests read only under conditions and that is not there."""

from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.tests.resident_absent_support import HEAT, PROCEDURES
from compiler.tests.resident_application_support import required_fortran


def test_an_array_without_an_element_that_nests_read_under_conditions_gets_a_stand_in(
    tmp_path,
):
    module = tmp_path / "heat.f90"
    module.write_text(HEAT)
    prepared = prepare(
        ResidentProject((module,), Selection(PROCEDURES)),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    assert prepared["selection"]["rejected"] == []
    text = (tmp_path / "prepared/sources/heat.f90").read_text()
    step, spread, add = (
        text[text.index("subroutine " + name) :].split("end subroutine", 1)[0]
        for name in ("step", "spread", "add")
    )
    # The dummy is there, with or without elements. Without, the entry is handed one element of the block's.
    assert (
        "        if (size(t) > 0) then\n          fort_low_t = lbound(t)\n"
        "          fort_handle_t=resident%bind_real64(t,lbound(t),.true., &\n"
        "          origin='heat::step::t',tolerant=.true.)\n        else\n          fort_low_t = 1\n"
        "          fort_handle_t=resident%bind_real64(fort_none_t,fort_low_t,.true., &\n"
    ) in step
    assert (
        "      real(c_double), save, target :: fort_none_t(1,1) = 0\n" in step
    )
    # An allocatable array is asked first whether it is allocated.
    for name in ("extra", "absent"):
        assert (
            f"        fort_some_{name} = allocated({name})\n"
            f"        if (fort_some_{name}) fort_some_{name} = size({name}) > 0\n"
            f"        if (fort_some_{name}) then\n          fort_low_{name} = lbound({name})\n"
        ) in step
    # The arrays that the nests name wherever they run are bound as they are.
    assert (
        "        fort_handle_u=resident%bind_real64(u,lbound(u),.true., &\n"
        in step
    )
    assert "fort_none_u" not in step
    assert "fort_none_w" not in step
    # So is an array of whose extent the entry makes a value, under a condition or not: one element is
    # not the extent of none. Without the array the nests stay with the host.
    assert (
        "fort_handle_t=resident%bind_real64(t,lbound(t),.true., &\n" in spread
    )
    assert "fort_none_t" not in spread
    # And one that the nests read wherever they run.
    assert "fort_none_t" not in add
