! In each step, `show_*` makes one reference after an Entry changed `a`.
! A routine that it can't run writes `a(1)`, and one that it runs reads `a`.
module rows
  implicit none
  real(8), allocatable :: a(:)
  type vec
    real(8) :: x = 1
  end type
  type mat
    real(8) :: x = 1
  end type
  interface put
    module procedure put_int, put_real
  end interface
  interface val
    module procedure val_int, val_real
  end interface
  interface operator(+)
    module procedure add_v, add_m
  end interface
contains
  subroutine put_int(k, x)
    integer, intent(in) :: k
    real(8), intent(out) :: x
    a(1) = k
    x = a(2)
  end subroutine
  subroutine put_real(v, x)
    real(8), intent(in) :: v
    real(8), intent(out) :: x
    x = a(2) + v
  end subroutine
  function val_int(k) result(x)
    integer, intent(in) :: k
    real(8) :: x
    a(1) = k
    x = a(2)
  end function
  function val_real(v) result(x)
    real(8), intent(in) :: v
    real(8) :: x
    x = a(2) + v
  end function
  function add_v(l, r) result(s)
    type(vec), intent(in) :: l, r
    real(8) :: s
    s = a(2) + l%x + r%x
  end function
  function add_m(l, r) result(s)
    type(mat), intent(in) :: l, r
    real(8) :: s
    a(1) = l%x
    s = a(2) - r%x
  end function
end module

! No scope below uses this module.
module other
  use rows, only: a, vec
  implicit none
  interface operator(+)
    module procedure add_w
  end interface
contains
  function add_w(l, r) result(s)
    type(vec), intent(in) :: l, r
    real(8) :: s
    a(1) = l%x
    s = a(2) * r%x
  end function
end module

module work
  use rows
  implicit none
contains
  subroutine gpu_call(x)
    real(8), intent(out) :: x
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call show_call(x)
  end subroutine
  subroutine show_call(x)
    real(8), intent(out) :: x
    call put(1.0d0, x)
  end subroutine
  subroutine gpu_function(x)
    real(8), intent(out) :: x
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call show_function(x)
  end subroutine
  subroutine show_function(x)
    real(8), intent(out) :: x
    x = val(1.0d0)
  end subroutine
  subroutine gpu_operator(x)
    real(8), intent(out) :: x
    integer :: i
    do i = 1, size(a)
      a(i) = a(i) + 1
    end do
    call show_operator(x)
  end subroutine
  subroutine show_operator(x)
    real(8), intent(out) :: x
    type(vec) :: u, v
    x = u + v
  end subroutine
end module
