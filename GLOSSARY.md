# Fortran on the GPU

[Routines](#routines) · [Fortran source](#fortran-source) · [Arrays of constant size](#arrays-of-constant-size) ·
[Nests](#nests) · [Index arrays](#index-arrays) · [Host and GPU](#the-host-and-the-gpu) ·
[Lent storage](#lent-storage) · [Builds](#builds)

## Routines

**Routine**:
A Fortran subroutine or function. An **Entry** and a **Helper** are both routines.
_Avoid_: procedure, kernel

**Module procedure**:
A **Routine** defined in a module.

**Procedure declaration**:
A Fortran declaration such as `procedure(work_i) :: work` that gives `work` the interface `work_i`.

**Procedure statement**:
A Fortran statement that lists **Routines** in a generic interface, such as `module procedure add_ints, add_reals`.

**Procedure pointer**:
A Fortran pointer that can point to a **Routine**, as in `procedure(work_i), pointer :: p => work`.

**Entry**:
A subroutine that the compiler tries to replace with generated code, so that its **Nests** run on the GPU.
It is a module subroutine of the application, or a new subroutine that the compiler makes from loops of a
**Selected routine**.
The application calls the generated code in place of the original.
_Avoid_: kernel (a CUDA kernel is one device function that an **Entry** launches)

**Entry nests**:
The adjacent **Nests** of one statement sequence that one **Entry** replaces.
_Avoid_: region (only a **Parallel region** keeps the word)

**Selected routine**:
A **Routine** in which the compiler looks for **Nests** and tries to turn them into **Entries**.
The application's TOML description selects it for a resident build.
_Avoid_: selected procedure, marked routine

**Threaded routine**:
A **Routine** that several threads may run at once, since an OpenMP construct that stays in the prepared sources may
call it, directly or through other **Routines**. It stays on the host, even if the description selects it.
_Avoid_: parallel routine

**Followed routine**:
A **Routine** that a **Selected routine** reaches by calls and that names arrays it does not own, or reaches one that
does. Its statements get **Host access** of their own where they stand, as those of a **Selected routine** do; a call
into a **Routine** that is not followed gets one **Host access** at the call, for all that the routine may do.

**Helper**:
A **Routine** that an **Entry** calls, directly or through other **Helpers**. It may belong to another module.
**Inlining** puts its body in the **Entry**, so the generated code has no call to it.
_Avoid_: subprocedure

**Embedded helper**:
A copy of a **Helper** that the compiler puts inside an **Entry** made from a **Selected routine**.
The original stays in its own scope for calls that still run on the host.
_Avoid_: helper copy, copied helper, helper clone

**Pruned copy**:
A **Version** without some of the original **Routine**'s optional **Dummy arguments**.
Calls that leave those arguments out can use the pruned copy.
_Avoid_: routine version, helper version

**Outside code**:
A **Routine** that the application's sources do not hold and that cannot name the application's variables: one of a
module that no source holds, such as `mpi`, one with a `BIND(C)` interface and no body in the sources, or one that the
application's description lists, such as an MPI routine that a source declares by an interface of its own. It
changes only what the application hands it: its **Actual arguments**, which it may keep and change during a later
call, as `MPI_Wait` completes an `MPI_Irecv`. A module that no source holds is taken to bring only names that the
description's routine names and patterns match, such as `MPI_*`, and no name where the description lists none.
`omp_lib` is an exception: FTC knows its names.
_Avoid_: external routine (a routine outside any module, which the sources may hold), library (a static or shared
library that the linker takes)

**Opaque call**:
A call for which the compiler cannot rule out reaching other **Routines** in the application, even if it knows
some possible targets. Such a call may change arrays that none of its **Actual arguments** name.
A call of a routine with a [refused form](compiler/README.md#refused-forms) is one.

**Routine key**:
What identifies a **Routine**: the name of its module and its own name, both in lower case, such as `flow` and `outer`.
A routine written inside another one has the outer routine's name in front, such as `outer::scale`. This keeps it
apart from a routine `scale` written directly in the module.
Fortran allows only one such nesting level (e.g. `(flow, outer::scale)`).
_Avoid_: routine name (the name alone, which two routines can share), routine ID

**Header**:
The first statement of a **Routine**, which gives its name and its **Dummy arguments**, such as
`real(8) function f(i) bind(c)`. Fortran calls it the `FUNCTION` statement or the `SUBROUTINE` statement.
_Avoid_: heading, declaration (in Fortran, it gives a variable its type)

**Dummy argument**:
A name in the **Header** of a **Routine** that stands for what the caller passes, such as `arr` in
`subroutine scale(arr, val, n)`.
_Avoid_: parameter (in Fortran, a **Named constant**), formal argument

**Actual argument**:
What a call passes for a **Dummy argument**, such as `a` in `call scale(a, half, n)`.
_Avoid_: passed value

**Function suffix**:
A `RESULT` clause, a `BIND` clause or both, following the **Dummy arguments** in a function's **Header**.
For example, the suffix in `real(8) function f(i) result(r) bind(c)` is `result(r) bind(c)`.
The `RESULT` clause names the result variable. Without it, that variable has the function's name.

**Inlining**:
Replacing a call to a **Helper** with the helper's statements. Inside them, each **Dummy argument** of the helper
means the caller's own variable, not a copy of it, except where **Copy-back** applies.
_Avoid_: expansion

**Inlined-through chain**:
The calls through which **Inlining** reached a statement, such as `CDU at cdu.f90:128 -> CDUadv`. A diagnostic about
the statement names it after "inlined through".
_Avoid_: provenance (the runtime trace records of generated code), stack trace (that is recorded while a program runs)

**Version**:
A copy of a **Routine** that the compiler writes beside it for certain calls reached from a **Selected routine**,
such as `weighted_fort_1` for `weighted`. The call can become part of an **Entry** or stay on the host.
A **Pruned copy** leaves out absent optional **Dummy arguments**. A version for an element of an array of derived
type takes the element's index or the values of the **Element fields** the routine reads.
_Avoid_: variant (a build of a description, such as `sp`), specialization (a **Specialization** is a second body
inside the routine)

**Specialization**:
A second body that a **Routine** gets for the case that the conditions of an `[[assume]]` table hold, without the `IF`
branches they decide. The routine tests the conditions at every call, and runs the specialization where they hold
and its body as written otherwise.
_Avoid_: version (a **Version** is a copy beside the routine)

## Fortran source

**Original line**:
The file and line in the user's sources that a line of a text that the compiler prepared from them stands for:
the line in an included file, the line that statements shared, or the line of the statement that the compiler
wrote lines for. A report names original lines.

**Type spec**:
A type as the Fortran source writes it, such as `integer`, `real(kind=8)` or `double precision`. Several type specs
can mean one type: `real(8)`, `real*8` and `double precision` all mean a REAL of kind 8.
_Avoid_: spelling (two names can have the same spelling and name different objects)

**Initializer**:
The expression after `=` that gives a **Named constant** its value, such as `0.5d0` in `real(8), parameter :: h = 0.5d0`.
_Avoid_: initial value (a loop iterator has one too), initialization (Fortran's name for `= 0.5d0`),
constant expression (a bound or a kind can be one too)

**Named constant**:
A name that the Fortran source gives a value that never changes, with the `parameter` attribute or a `PARAMETER`
statement, such as `wall` in `integer, parameter :: wall = 1`. A **Constant array** is one too.
_Avoid_: parameter (also used for a **Dummy argument**), constant (a literal such as `'x'` is one too)

**Scalar**:
A single value, not an array: a variable such as `integer :: x`, one element of an array, or a computed value such as `x + 1`.

**Scalar type**:
The type the compiler gives a variable or a value after it reads the source.
An array has a scalar type too: the type of one element.
_Avoid_: compiler type

**Element field**:
A component of the elements of an array of derived type, taken as one array, such as `points%dist` for the `dist` of
each `points(i)`. On the GPU, an **Entry** has an array of derived type only as its element fields, each an array
of its own.
_Avoid_: component array (an array component of one object, such as `flow%u`)

**List**:
An allocatable or pointer array component of derived type that an element of a **Table** holds, such as `points(i)%ip`
in `points(i)%ip(j)%coef`. Each element holds a list of its own. The lists of the table, `points%ip`, are those of all
its elements.
_Avoid_: sublist

**Stand-in**:
What a reference through an `ASSOCIATE` name stands for, written with the variables of the **Routine**, such as
`points%left` for `p%left` in `associate (p => points(5))`. An element or a section stands for all of its array.

**Table**:
An array of derived type whose elements hold **Lists**, such as `points` in `points(i)%ip(j)%coef`, or `faces` in
`faces(i, j)%points(k)%flux`.

**Receiver**:
The object that a type-bound call names before its binding, such as `self` in `call self%fill(a)`. The type that its
declaration gives it tells which types' bindings the call may run.
_Avoid_: passed object (a `NOPASS` binding has a receiver, but the call does not pass it)

**Saved tree**:
The parse tree of a source text that the compiler keeps on disk. A later process loads it instead of parsing the
same text again.
_Avoid_: cached tree, parse cache

## Arrays of constant size

**Private array**:
An array of constant bounds that an **Entry** or a **Helper** declares locally. A **Dummy argument** of a **Helper**
with constant bounds is one too: the caller gives it a **Private array**, or an array expression that the compiler first
copies into a new one. The compiler keeps it as one scalar variable per element, so each GPU thread has its own copy.
_Avoid_: local array (a routine can also declare an allocatable array), fixed array

**Constant array**:
A **Named constant** that is a one-dimensional array of constant bounds, declared in an **Entry** or a **Helper**,
such as `real(8), parameter :: c(2) = (/ 0.5d0, 2.0d0 /)`. Its elements never change.
_Avoid_: PARAMETER array, PARAMETER vector, parameter

**Fixed vector**:
The value of an array expression whose length is known when the compiler runs, such as `a(i, 1:3)`, `(/ x, y, z /)`
or `w + 1.0` for a **Private array** `w`. It is one scalar expression per element and has no storage of its own:
each element is a variable, an array element or a computed value. It exists only while the compiler reads one
statement.
_Avoid_: array value (the contents of a stored array), short array (a small module array has storage of its own)

**Scalarization**:
Writing a **Private array** or a **Fixed vector** as separate scalars, and writing a loop that indexes a **Private
array** as one copy of its body per iteration.
_Avoid_: unrolling (only the loop part of it), flattening

**Copy-back**:
How an array element, or a section of an array, goes to a **Helper** that may change it: the helper works on a
scalar copy, and after the call each copy is assigned back to the element it came from.
_Avoid_: copy-in/copy-out, write-back

## Nests

**Nest**:
A `DO` loop with everything inside it, standing among the statements that the host runs. The compiler tries to run each
nest as one or more **Parallel regions**.
_Avoid_: loop nest, kernel

**Parallel region**:
A part of a **Nest** that becomes one CUDA kernel: its **Mapped loops** run their iterations at the same time, which
the compiler has proved safe, made safe by a check when it runs, or taken from an OpenMP directive.
Not OpenMP's parallel region (`!$omp parallel`).
_Avoid_: kernel (the CUDA code made from it)

**Mapped loop**:
A loop of a **Parallel region** whose iterations run at the same time, each on its own GPU threads.
_Avoid_: parallel loop, axis (a loop's place in the schedule), mapped prefix (the loops a **Nest** offers to map)

**Sequential loop**:
A loop inside the **Mapped loops** of a **Parallel region**, whose iterations each GPU thread runs one after another.
_Avoid_: serial loop (serial also means outside OpenMP), retained loop

**Distribution**:
Splitting a loop into loops over the same iterations, one for each part of its body, which run one after another.
The compiler does it where the iterations of the loop cannot run in parallel and those of each new loop can. In
`do i = 2, n` around `b(i) = x(i) * 2` and `c(i) = b(i - 1) + 1`, each iteration reads what the one before it wrote;
distributed, one loop sets every `b(i)` and the next one reads them.
_Avoid_: fission

**Interchange**:
Running loops of a nest outside loops that enclose them in the source, such as `do i` outside `do j` where the source
has `do j` around `do i`. The loops moved outward run their iterations in parallel, and the others run inside each of
those iterations, in the source's order.
_Avoid_: axis order (the order in which the schedule runs the **Mapped loops** of a **Nest** over the GPU's threads)

## Index arrays

**Index array**:
An array or **Element field** that a subscript reads, such as `idx` in `a(idx(i))` or `points%xi` in
`v(points(i)%xi)`.

**Subscript tuple**:
The subscripts of one reference of an array, such as `(idx(i))` in `a(idx(i))`.

**Checked tuple**:
A **Subscript tuple** through which a **Nest** writes or reads an array, with the loops and conditions around it, that
the **Index check** covers in the iterations that reach it.
_Avoid_: requirement (a condition on numerical results), injective (reads are no injectivity condition)

**Index check**:
The test that the call of an **Entry** makes before it runs: that the **Checked tuples** of its **Nests** let their
iterations run at the same time. Where it fails, the original statements run on the host.
_Avoid_: distinct check, injectivity check

## The host and the GPU

**Host access**:
What the generated Fortran announces to the resident runtime before a host statement that reads or changes data that
**Entries** keep on the GPU, so that the host and device copies stay in step.

**Write version**:
A number that the resident runtime keeps for each array it holds, and moves whenever it accepts a write to the array: a
**Host access** that may change it, an **Entry** that writes it, queued or run at once, or a write through the runtime's
device access. It moves when the write is accepted, before it runs. The **Index check** keeps its answer while the write
versions of the arrays it reads stay.
_Avoid_: stamp (the domain's count of host accesses and publications)

## Lent storage

**Lent storage**:
Host and device storage that the resident domain keeps from one call of a **Selected routine** to the next, for a
temporary array that the routine allocates and deallocates in each call.
The array is given it in place of an allocation of its own while values are kept on the device.
_Avoid_: loan

**Site**:
A statement of the generated code that borrows **Lent storage**, where a **Selected routine** allocated a temporary
array. Each site keeps **Slots** of its own.
_Avoid_: place (where an edit goes in the source)

**Slot**:
One allocation of **Lent storage**, of one shape, that a **Site** keeps. A call borrows it until the array's
`DEALLOCATE`. A slot that no call has is idle.
_Avoid_: piece (part of an expression or a line of source), loan

## Builds

**Toolchain**:
The Fortran, C++ and CUDA compilers by path and the CUDA architecture that a build uses.

**Runtime library**:
The resident runtime's sources (`compiler/runtime/`) compiled into a static library and its Fortran modules, which the
resident build of an application links. It is compiled with the application's Fortran options, numerical options and
definitions.

**Build cache**:
A directory that builds share, where each **Runtime library** is compiled once for its sources, **Toolchain** and options,
and an empty project is configured once for each **Toolchain**. A configure starts from the compiler checks of one
already configured, so CMake does not identify the compilers again.
_Avoid_: ccache (the compiler wrapper that keeps single CUDA objects, in a folder of its own; the build cache reuses
whole libraries)

**Host backend**:
What tests use in place of CUDA and a GPU. `g++` compiles the **Entries** of a resident program, the device copies lie in
host memory of their own, and a launch calls its kernel once for each of its threads.
