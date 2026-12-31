module counts
implicit none
integer, allocatable :: cell(:)
contains
subroutine histogram(hist, weights, sums)
integer, intent(inout) :: hist(0:)
real(8), intent(in) :: weights(:)
real(8), intent(inout) :: sums(0:)
integer :: i, c
!$omp parallel do private(c) reduction(+:hist)
do i = 1, size(cell)
  c = cell(i)
  hist(c) = hist(c) + 1
end do
!$omp parallel do reduction(+:sums)
do i = 1, size(cell)
  sums(cell(i)) = sums(cell(i)) + weights(i)
end do
end subroutine
end module
