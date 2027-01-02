! They take the array as another type, by an interface that no caller shows.
subroutine show_bytes(bytes)
  use iso_c_binding, only: c_char
  character(kind=c_char) :: bytes(16)
  print *, 'bytes', transfer(bytes(1:8), 1d0)
  bytes(9:16) = transfer(5d0, bytes(9:16))
end subroutine
subroutine show_pairs(z)
  complex(8) :: z(2)
  print *, 'pairs', real(z(1)), aimag(z(1))
  z(2) = (7d0, 8d0)
end subroutine
