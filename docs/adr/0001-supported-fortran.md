# FTC states the Fortran it accepts and refuses the rest

Without a stated scope, any legal program could turn out to be a bug. In December 2026, about 47% of
329 issues came from work on or review of other issues, often with Fortran that no application uses.
About 6% came from a real application failing. FTC therefore accepts a list of forms and refuses
everything else with a reason and a line, before it rewrites anything.

| Form | What happens |
| --- | --- |
| `FINAL` binding, submodule, `INCLUDE` line, main program without a `PROGRAM` statement or module in the file of the main program | Preparation stops. |
| `COMMON`, `EQUIVALENCE`, `VOLATILE` or a coarray outside every Routine | Preparation stops, since nothing tells which Routines the form affects. |
| `ENTRY`, `GOTO` or another branch to a label, `COMMON`, `VOLATILE`, coarray, assumed rank, statement function or `DATA` after an executable statement | The Routine can't be selected, followed or used as a Helper. A call to it is an Opaque call. |
| `num_threads`, `if` or `ordered` on an OpenMP `PARALLEL`, `DO` or `DO SIMD` directive | The same, whatever the argument. These clauses can make a loop run in order, which FTC would lose with the directive. |
| Code that FTC can't parse, such as `do concurrent (i = 1:n) shared(a)` or an OpenMP directive with a character constant that continues on the next line | Preparation stops. |
| A fixed-form line that OpenMP reads and that starts with `C$` or `*$` | Preparation stops, since the passes read such a line as a comment. |
| `EQUIVALENCE` among a Routine's own local variables | Accepted, since ELMM's byte swapping needs it. A Nest that uses such storage stays on the host. |

No ELMM or CDU description takes in a source with a form of the first six rows. The test programs of PoisFFT
and the device Poisson solver have statement functions and keep modules in the file of the main program,
but no description uses them.
A line that only OpenMP compiles, such as `!$ goto 10`, counts like any other, since every build of prepared
sources uses OpenMP.

**Growing the scope.** A form comes back only when a real application needs it. Refusing one is a
complete answer to a [finding](../agents/review-rounds.md#handle-each-finding) that depends on it.

## Considered options

- **Support each form when a review finds a fault in it.** We did this and dropped it. Each form needed
  code in several passes, and tests for its combinations with every other form.
- **List the forms to exclude.** A form that nobody thought of would still pass silently. Specialization
  stopped producing issues once it listed what it accepts (#153).
