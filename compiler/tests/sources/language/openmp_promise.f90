module m
contains
subroutine plain(x)
x = 1
end subroutine
pure real function twice(x)
twice = 2 * x
end function
subroutine guarded(x)
!$omp atomic
x = x + 1
end subroutine
real function count_calls(x)
!$omp atomic
calls = calls + 1
count_calls = x
end function
subroutine through(x)
call plain(x)
call guarded(x)
end subroutine
subroutine outside(x)
call plain(x)
call library_routine(x)
end subroutine
subroutine bound(o, x)
call o%set(x)
end subroutine
subroutine host(x)
call plain(x)
call inner
contains
subroutine inner
!$ x = 2
end subroutine
end subroutine
subroutine chain(x)
call plain(x); call twice_over(x)
end subroutine
subroutine twice_over(x)
call plain(x)
end subroutine
end module
