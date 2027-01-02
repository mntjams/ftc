"""An extent is open where a term with a variable is left in its bounds."""

from textwrap import dedent

import pytest

from compiler.frontend.syntax import parse_fortran
from compiler.resident.extents import Extents
from compiler.source_analysis.names import Modules, Names
from compiler.source_analysis.routines import list_routines

SOURCE = dedent("""\
    module work
      use, intrinsic :: iso_fortran_env, only: wp => real64, int32
      implicit none
      integer, parameter :: nb = 3, dim = 1, two = 2
      integer, parameter :: levels(3) = [3, 4, 5]
      integer, parameter :: ip = 4
      integer(4), parameter :: np = 3
      integer(kind=ip), parameter :: mp = np
      integer(selected_int_kind(9)), parameter :: lp = np
      integer, parameter :: widest = max(2, 3)
      real(8), parameter :: half = 0.5d0
      type csr
        integer, allocatable :: ia(:)
        integer :: n
        real(8) :: weights(3)
      end type
    contains
    subroutine step(u, a, first, dims, k, n, m)
      real(8), intent(inout) :: u(:,:)
      type(csr), intent(in) :: a
      integer, intent(in) :: first(:), dims(3), k, n, m
    end subroutine
    end module
    """)

# The bounds of these differ by a constant, or by something not understood.
CLOSED = [
    ("1", "3"),
    ("k", "k + nb - 1"),
    ("(k - 1)*nb + 1", "k*nb"),
    ("(k - 1)*np + 1", "k*np"),
    ("(k - 1)*3 + 1", "k*mp"),
    ("(k - 1)*lp + 1", "k*3"),
    ("(k - 1)*int32 + 1", "k*4"),
    ("(k - 1)*kind(1) + 1", "k*4"),
    # Only the front end knows the values of these.
    ("(k - 1)*mod(7, 4) + 1", "k*mod(7, 4)"),
    ("(k - 1)*3 + 1", "k*mod(7, 4)"),
    ("k", "k + widest"),
    ("k", "k + int(half*8)"),
    ("first(k)", "first((k)) + 2"),
    ("k/nb", "k/3 + 2"),
    ("k*k", "k**two + 2"),
    ("k**0", "3"),
    ("n*k", "k*n + 2"),
    ("2*(k*n)", "2*k*n + 2"),
    ("max(k, 1)", "max(1, k) + 2"),
    ("size(u, dim=1) - 2", "size(u, 1)"),
    ("size(first) - 2", "size(first, 1)"),
    ("size(dim=1, array=u)", "size(u, 1) + 2"),
    ("int(kind=8, a=n)", "n + 2"),
    ("a%ia(k)", "a%ia(k) + nb"),
    ("1", "size(dims)"),
    ("1", "size(a%weights)"),
    ("levels(2)", "levels(2) + 2"),
    ("1", "kind(u)"),
    ("merge(n, m, k == 1)", "merge(n, m, k == 1) + 2"),
    ("size(first, kind=4)", "size(first, 1) + 2"),
    ("1", "len_trim('abc')"),
    ("size(u, 1)", "size(u(:, 1)) + 2"),
    ("size(a%ia, 1)", "size(a%ia, 1, 4) + 2"),
    ("size(u, 1)", "size(u(:, 1), 1) + 2"),
]

OPEN = [
    ("1", "n"),
    ("1", "n/2"),
    ("1", "n*np"),
    ("1", "n*mod(7, 4)"),
    ("(k - 1)*3 + 1", "k*kind(1)"),
    ("1", "int(0.5*n)"),
    ("int(half*n) + 1", "n"),
    ("int(half*real(n, wp)) + 1", "n"),
    ("int(half*real(n, kind=wp)) + 1", "n"),
    ("floor(half*n, kind=4) + 1", "n"),
    ("n - int(half*real(n, kind(1d0)))", "n"),
    ("ceiling(n/2.0)", "n"),
    ("nint(0.25d0*n)", "nint(0.75d0*n)"),
    ("nint(m/half)", "nint(n/half)"),
    # The front end does not know the value of this constant either.
    ("(k - 1)*widest + 1", "k*widest"),
    ("first(widest)", "a%ia(widest)"),
    ("n*widest + 1", "m*widest"),
    ("(k - 1)*levels(1) + 1", "k*levels(1)"),
    ("1", "int(n, kind=4)"),
    ("1", "nint(0.5d0*n)"),
    ("1", "dims(1)"),
    ("1", "levels(k)"),
    # The front end does not know the elements of a constant array.
    ("1", "levels(2)"),
    ("(k - 1)*n + 1", "k*n"),
    ("(k - 1)*n + 1", "min(k*n, m)"),
    ("max(1, k - 1)", "min(n, k + 1)"),
    ("first(k)", "first(k + 1) - 1"),
    ("a%ia(k)", "a%ia(k + 1) - 1"),
    ("1", "a%n"),
    ("1", "size(u, dim=dim)"),
    ("1", "merge(n, m, k == 1)"),
    ("merge(2, 1, k == 1)", "n"),
    ("k", "merge(n, m, k == 1)"),
    # Terms without a common variable cannot cancel.
    ("m*mod(7, 4)", "n"),
    # No source shows these names.
    ("1", "missing"),
    ("(k - 1)*missing + 1", "k*missing"),
    ("1", "count_active()"),
    ("1", "a%count_rows()"),
    ("k", "find_last(k, limit=n)"),
    ("1", "nint(0.5*n, kind=4)"),
    ("pick(k)", "pick(k + 1)"),
    ("1", "size(u)"),
    ("1", "size(a%ia)"),
    ("k*(k - 1)/2 + 1", "k*(k + 1)/2"),
    ("2**(k - 1)", "2**k - 1"),
]


@pytest.fixture(name="extents", scope="module")
def read_extents():
    modules = Modules.read(SOURCE, [])
    (routine,) = list_routines(parse_fortran(SOURCE))
    return Extents(Names(routine, modules))


@pytest.mark.parametrize(("first", "last"), CLOSED)
def test_equal_terms_of_bounds_cancel(extents, first, last):
    assert not extents.is_open(first, last, None)


@pytest.mark.parametrize(("first", "last"), OPEN)
def test_variable_left_in_bounds_opens_extent(extents, first, last):
    assert extents.is_open(first, last, None)


@pytest.mark.parametrize(("step", "is_open"), [("2", False), ("k", True)])
def test_step_with_variable_opens_extent(extents, step, is_open):
    assert extents.is_open("1", "nb", step) is is_open
