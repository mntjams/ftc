! The Nest of ELMM's PoissMG2d that subtracts the mean from the finest level.
module Kinds
  implicit none
#ifdef DOUBLE
  integer, parameter :: knd = kind(1d0)
#else
  integer, parameter :: knd = kind(1.)
#endif
end module

module Multigrid2D
  use Kinds
  implicit none
  type TMGArr
    real(knd), allocatable, dimension(:,:) :: Arr
  end type
  type TCoefs
    real(knd) :: dx, dz
    integer :: nx, nz
  end type
  type(TMGArr), allocatable, dimension(:) :: PhiMG, RHSMG, ResMG
  type(TCoefs), allocatable, dimension(:) :: CoefMG
  integer :: LMG
contains
  subroutine Subtract(Phiref)
    real(knd), intent(in) :: Phiref
    integer :: i, k
    do k = 0, CoefMG(LMG)%nz
      do i = 0, CoefMG(LMG)%nx
        PhiMG(LMG)%Arr(i,k) = PhiMG(LMG)%Arr(i,k) - Phiref
      end do
    end do
  end subroutine
end module
