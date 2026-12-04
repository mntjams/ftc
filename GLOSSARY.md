# Fortran on the GPU

A source-to-source compiler that moves the loop nests of a Fortran application to a GPU. These are the words it
uses for what it reads and what it makes of it.

## Routines

**Routine**:
A Fortran subroutine or function. An **Entry** and a **Helper** are both routines.
_Avoid_: procedure, kernel

**Entry**:
A Fortran module subroutine that the compiler replaces with generated code. The application calls the generated
code in place of the original, from the host, and the loop nests of the entry run on the GPU.
_Avoid_: kernel (a CUDA kernel is one device function that an **Entry** launches)

**Helper**:
A routine of the same module that an **Entry** calls, directly or through other **Helpers**. It is never called in
the generated code: **Inlining** puts its body in the **Entry**.
_Avoid_: subprocedure

**Routine key**:
What identifies a routine: the name of its module and its own name, both in lower case, such as `flow` and `outer`.
A routine written inside another one has the outer routine's name in front, such as `outer::scale`. This keeps it
apart from a routine `scale` written directly in the module.
Fortran allows only one such nesting level (e.g. `(flow, outer::scale)`).
_Avoid_: routine name (the name alone, which two routines can share), routine ID

**Dummy argument**:
A name in the header of a **Routine** that stands for what the caller passes, such as `arr` in
`subroutine scale(arr, val, n)`.
_Avoid_: parameter (in Fortran, a constant), formal argument

**Actual argument**:
What a call passes for a **Dummy argument**, such as `a` in `call scale(a, half, n)`.
_Avoid_: passed value

**Inlining**:
Replacing a call to a **Helper** with the helper's statements. Inside them, each argument name of the helper means
the caller's own variable, not a copy of it, except where **Copy-back** applies.
_Avoid_: expansion

**Inlined-through chain**:
The calls through which **Inlining** reached a statement, such as `CDU at cdu.f90:128 -> CDUadv`. A diagnostic about
the statement names it after "inlined through".
_Avoid_: provenance (the runtime trace records of generated code), stack trace (that is recorded while a program runs)

## Fortran source

**Type spec**:
A type as the Fortran source writes it, such as `integer`, `real(kind=8)` or `double precision`. Several type specs
can mean one type: `real(8)`, `real*8` and `double precision` all mean a REAL of kind 8.
_Avoid_: spelling

**Scalar**:
A single value, not an array: a variable such as `integer :: x`, one element of an array, or a computed value such as `x + 1`.

**Scalar type**:
The type the compiler gives a variable or a value after it reads the source.
An array has a scalar type too: the type of one element.
_Avoid_: compiler type

## Arrays of constant size

**Private array**:
An array of constant bounds that an **Entry** or a **Helper** declares locally. A **Helper**'s argument of constant
bounds is one too: the caller gives it a **Private array**, or an array expression that the compiler first copies into
a new one. The compiler keeps it as one scalar variable per element, so each GPU thread has its own copy.
_Avoid_: local array, fixed array

**Constant array**:
A one-dimensional array of constant bounds that an **Entry** or a **Helper** declares with the Fortran `parameter`
attribute, such as `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`. Its elements never change.
_Avoid_: PARAMETER array, PARAMETER vector, parameter (also used for a **Dummy argument**)

**Fixed vector**:
The value of an array expression whose length is known when the compiler runs, such as `a(i, 1:3)`, `(/ x, y, z /)`
or `w + 1.0` for a **Private array** `w`. It is one scalar expression per element and has no storage of its own:
each element is a variable, an array element or a computed value. It exists only while the compiler reads one
statement.
_Avoid_: array value, short array

**Scalarization**:
Writing a **Private array** or a **Fixed vector** as separate scalars, and writing a loop that indexes a **Private
array** as one copy of its body per iteration.
_Avoid_: unrolling (only the loop part of it), flattening

**Copy-back**:
How an array element, or a section of an array, goes to a **Helper** that may change it: the helper works on a
scalar copy, and after the call each copy is assigned back to the element it came from.
_Avoid_: copy-in/copy-out, write-back
