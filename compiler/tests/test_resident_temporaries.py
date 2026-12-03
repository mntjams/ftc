"""A procedure's temporary arrays get storage the domain lends, instead of an allocation in every call."""

from fparser.two.Fortran2003 import Allocate_Stmt, Deallocate_Stmt
from fparser.two.utils import walk

from compiler.frontend.syntax import parse_fortran
from compiler.resident.project import ResidentProject, Selection, prepare
from compiler.scopes.resident_temporaries import _paired
from compiler.tests.resident_application_support import required_fortran

SOURCE = """module smooth
integer :: n
contains
subroutine twice(a)
real(8), contiguous, intent(inout) :: a(:,:,:)
real(8), allocatable :: old(:,:,:){more}
integer :: i, j, k
allocate(old(0:n+1, n, n))
do k = 1, n
do j = 1, n
do i = 0, n+1
old(i,j,k) = a(i+1,j,k)
enddo
enddo
enddo
do k = 1, n
do j = 1, n
do i = 1, n
a(i+1,j,k) = 0.5d0 * (old(i-1,j,k) + old(i+1,j,k))
enddo
enddo
enddo
{use}
deallocate(old)
end subroutine
end module
"""


def prepared(tmp_path, *, use="", more=""):
    tmp_path.mkdir(exist_ok=True)
    source = tmp_path / "smooth.f90"
    source.write_text(SOURCE.format(use=use, more=more))
    result = prepare(
        ResidentProject((source,), Selection(("smooth::twice",))),
        tmp_path / "prepared",
        fortran=required_fortran(),
    )
    return result, (tmp_path / "prepared/sources/smooth.f90").read_text()


def test_an_array_allocated_and_deallocated_in_each_call_is_lent_by_the_domain(
    tmp_path,
):
    result, text = prepared(tmp_path)
    assert result["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]
    # A pointer takes what the domain lends; the two statements ask the domain.
    assert "REAL(KIND = 8), POINTER, CONTIGUOUS :: old(:, :, :)" in text
    assert "allocate(old" not in text
    work = text[text.index("call resident%work(") :]
    assert "[integer :: 0, 1, 1], &\n" in work
    assert "[integer :: n + 1, n, n], old)" in work
    assert work.index("call resident_require(fort_device_run(") < work.index(
        "call resident%work_done(old)"
    )
    # Neither statement is host code that needs the array handed over or released.
    assert result["audit"] == []
    assert "resident%release(" not in text


def test_host_code_that_reads_a_lent_array_asks_whether_the_pointer_is_there(
    tmp_path,
):
    result, text = prepared(tmp_path, use="n = n + 0 * int(old(1,1,1))")
    assert result["temporaries"] == [
        {"procedure": "smooth::twice", "name": "old"}
    ]
    assert [
        (finding["text"], finding["access"]) for finding in result["audit"]
    ] == [("n = n + 0 * INT(old(1, 1, 1))", "arrays")]
    # The statement takes the array from the device where it is there: of a pointer, that is ASSOCIATED.
    access = text[
        text.index("fort_host = resident%active") : text.index(
            "n = n + 0 * int(old(1,1,1))"
        )
    ]
    assert "= associated(old)\n" in access
    assert "allocated(old)" not in text


def test_an_array_used_in_a_way_a_pointer_would_change_stays_an_allocation(
    tmp_path,
):
    for number, (use, more) in enumerate(
        (
            # Whether it is allocated is asked, the whole array is written out, it is handed to unknown code.
            ("if (allocated(old)) n = n", ""),
            ("print *, old", ""),
            ("call other(old)", ""),
            # Another array shares its statement and is no temporary of this kind.
            ("", ", line(:)"),
        )
    ):
        source = (
            SOURCE
            if more == ""
            else SOURCE.replace(
                "allocate(old(0:n+1, n, n))",
                "allocate(old(0:n+1, n, n), line(n))",
            ).replace("deallocate(old)", "deallocate(old, line)")
        )
        directory = tmp_path / str(number)
        directory.mkdir()
        path = directory / "smooth.f90"
        path.write_text(source.format(use=use, more=more))
        result = prepare(
            ResidentProject((path,), Selection(("smooth::twice",))),
            directory / "prepared",
            fortran=required_fortran(),
        )
        assert result["temporaries"] == [], use or more
        assert (
            "allocate(old"
            in (directory / "prepared/sources/smooth.f90").read_text()
        )


def test_each_allocation_needs_its_deallocation_among_the_same_statements():
    def paired(body):
        tree = parse_fortran(
            f"subroutine s(n)\ninteger :: n, i\nreal, allocatable :: a(:,:,:)\n{body}end subroutine\n"
        )
        return _paired(walk(tree, Allocate_Stmt), walk(tree, Deallocate_Stmt))

    pair = "allocate(a(n,n,n))\na = 0\ndeallocate(a)\n"
    # One pair, a pair in each branch, and a pair in each run of a loop.
    assert paired(pair)
    assert paired(f"if (n > 1) then\n{pair}else\n{pair}end if\n")
    assert paired(f"do i = 1, n\n{pair}end do\n")
    # A loop inside the pair may be left; the pair itself may not, nor may its halves stand in two branches.
    assert paired(
        "allocate(a(n,n,n))\ndo i = 1, n\nif (i > 2) exit\nend do\ndeallocate(a)\n"
    )
    assert not paired(
        "do i = 1, n\nallocate(a(n,n,n))\nif (i > 2) exit\ndeallocate(a)\nend do\n"
    )
    assert not paired(
        "if (n > 1) then\nallocate(a(n,n,n))\nelse\ndeallocate(a)\nend if\n"
    )
    assert not paired(
        "allocate(a(n,n,n))\nif (n > 1) then\ndeallocate(a)\nend if\n"
    )
    assert not paired("allocate(a(n,n,n))\nallocate(a(n,n,n))\ndeallocate(a)\n")
    assert not paired("allocate(a(n,n,n))\n")


def test_arrays_that_share_statements_through_others_are_lent_together_or_not_at_all(
    tmp_path,
):
    from compiler.frontend.source_effects import SourceEffects
    from compiler.scopes.resident_temporaries import _temporaries

    # a shares its ALLOCATE with b, b its DEALLOCATE with c, and c is written out whole: none is lent.
    source = tmp_path / "chain.f90"
    source.write_text("""module chain
integer :: n
contains
subroutine work()
real(8), allocatable :: a(:,:,:), b(:,:,:), c(:,:,:)
allocate(a(n, n, n), b(n, n, n))
allocate(c(n, n, n))
a(1, 1, 1) = 0
b(1, 1, 1) = 0
c = 0
print *, c
deallocate(a)
deallocate(b, c)
end subroutine
end module
""")
    analysis = SourceEffects([source])
    assert (
        _temporaries(analysis, analysis.routines["chain::work"], "chain::work")
        == []
    )
