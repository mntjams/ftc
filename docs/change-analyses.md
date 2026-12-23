# What code may change

Choose the analysis by the decision you need to make. An unresolved call has a different
meaning for each analysis. For example, an empty list of known callees cannot establish purity.

Call these in order.

| API | Task for a single Entry |
| --- | --- |
| [`compiler.frontend.lower_file`](../compiler/frontend/lowering.py) | Lower source to IR |
| [`compiler.analysis.build_execution_plan`](../compiler/analysis/planning.py) | Analyze the IR, without scheduling it |
| [`prepare_function`](../compiler/driver/pipeline.py) | Get optimized IR and a checked, scheduled plan |
| [`compiler.emission.generate_sources`](../compiler/emission/driver.py) | Emit sources from both |

## Name and statement queries

| Question | API | Scope |
| --- | --- | --- |
| What does a name denote? | `frontend.source_effects.SourceEffects` | All sources at selection and export. Unresolved names have no binding. |
| Which names alias? | `resident.names.Names.find_entity` | A Routine and its hosts. Local and host variables share `module=None`. |
| Where was a variable declared? | `Names.find_variable` | Preserves the declaring scope |
| Which references does a statement change? | `frontend.changed_references.list_changed_references` | Syntax only. Each comes with its kind: store, allocate, deallocate or associate. Nothing for what a called Routine changes or the objects of a namelist group. |
| Which names can change? | `resident.associations.list_changed_names` | Names as written, each with its reference. Adds namelist READ objects and every name in a CALL. |
| Through which Dummy arguments can a call change its Actual arguments? | `resident.callees.list_changed_dummies` | A Routine or interface body. A Dummy argument with attributes in a separate statement counts. |

- **Reach** — `Names.find_reach` may return `CALLS` or `ANYTHING` without following calls.
- **Exposure and aliasing** — `find_exposure`, `find_include`, `read_aliasing` and `may_redefine`.
- **Specialization** — `associations.calls_function` and `list_given_names`.

## Decisions during preparation

### Can an Entry inline a Helper?

`scopes.helper_closure.is_pure` and `collect_helper_closure` inspect transitive calls.
Only locals and `INTENT(OUT/INOUT)` Dummy arguments may change.
An unresolved call prevents the purity proof.

### Can a Nest invalidate its Index check?

`scopes.resident_syntax.list_assigned_names` yields lowercase names with repeats.
`collect_assigned_names` keeps each name once and skips loops without a variable.
Callers choose which targets, DO variables and CALL arguments count.
`collect_assigned_scalars` keeps the uncounted-loop marker and can include all argument names.

`scopes.resident_index_writes.list_indirect_writes` counts assignments to plain names
for forwarding. A DO variable or an Actual argument such as `k` or `cfg%limit` can
invalidate forwarding of `k` or `cfg`. The assignment walk exempts an Actual argument
only when `list_changed_dummies` leaves out its Dummy argument: one with `VALUE`, or with
`INTENT(IN)` and no `POINTER`. A separate walk follows pure Helpers to translate their
array reads and check for writes.

### Can a function read Lists during gathering?

`resident.list_gathers._check_called` and `_may_read_lists` follow functions visible locally,
through hosts or modules and via USE across sources. Require declared PURE functions.
A component path through a List or an undeclared path may read one.
Unresolved calls and CALL statements in the Nest prevent gathering.

### Which arrays can host code change?

`scopes.resident_uses.collect_array_uses` and `resident.project.HostAudit.collect_reached`
follow calls after export. They track arrays and pointers by declaring scope, omit scalars
and flag calls that might reach unknown code.

| Change by | Read from |
| --- | --- |
| Assignment, READ item, status or other specifier, ALLOCATE, DEALLOCATE | `list_changed_references` |
| Call | `list_changed_dummies` of each known target. An unknown target may change every Actual argument. |
| READ of a namelist group | `Names.list_namelist_variables`. WRITE reads the same variables. |

A namelist group makes the statement `publish` where:

- the sources do not show a variable of it;
- a separate statement gives the bounds of one, such as `dimension v(10)`;
- the Routine cannot name one that has arrays;
- one is a pointer that may be undefined and may point at values that Entries keep,
  such as `p` where the sources have `integer, pointer :: p(:)`, without `=> null()`, and `p => a`;
- one may hold an array that export does not list, such as `flow%u` of an allocatable `flow`,
  or `box%pts` for `type(point) :: pts(10)`.

## Changes across Routines

[Specialization and private array expansion](resident-rewrites.md) use
`resident.change_summaries.summarize_changes` once per preparation.
Before splitting scattered sums and reductions, both passes share a fresh
`FunctionSummaries` index of the rewritten sources, including Versions and the
selection's Outside code. It follows calls on demand. A call into Outside code
prevents a split because its effects are unknown.

A `ChangeSummary` tracks `names.Variable` by declaring scope and name, lists a Routine's own dummies
by name and excludes locals that live for one call.

| API | Task |
| --- | --- |
| `ChangeSummaries.list_statement_changes` or `trace_statement_changes` | Query a statement or trace the route to a change |
| `ChangeSummaries.handed` | Account for Actual arguments passed on |
| `list_repeatable_functions` | Check calls in private array bounds and in expressions that scattered sums and reductions copy or move |

A call must have known targets, change nothing observable and avoid I/O, stops,
synchronization and external state. The split passes also protect the names another
Nest writes, including those captured by internal routines. Private array expansion
checks what the loop can change, including module and COMMON variables.

Selection, export and change summaries use `read_call_model` on their own parse trees.
`resident.callees.list_calls` and `list_hidden_calls` cover generic specifics, type bindings,
defined operations, assignments, intrinsics and Outside code. `resolve_call` joins explicit targets.
Export keeps the passed object's Dummy argument by name. A known target can coexist with an Opaque call.
When a caller forwards a Dummy argument naming a Routine, export follows the chain of Dummy arguments
to collect known targets. Even a direct caller naming a target cannot rule out a second caller
using a pointer to a Routine. For an internal subroutine, export can check its entire host.
If every reference is a direct call supplying a known Routine for a given Dummy argument,
a simple call through that argument has a complete set of targets. Taking the internal
subroutine's address or passing an unknown target keeps the call Opaque.
A matching source Routine or intrinsic operation can rule out an outside candidate unless an
inner import may hide it. Defined operations can retain an operand through a pointer.

`resolve_end` summarizes possible finalization over a whole Routine.
Export uses the same declarations to distinguish local objects at scope exit from
`INTENT(OUT)` arguments and function results at the caller. It checks assignment and
deallocation against the destination type, including components and parents.

- `outside_code` patterns describe names brought in by missing modules. Outside code can
  change Actual arguments and invoke Routines passed to it. An unmatched external call
  without a source definition makes the summary unknown.
- OpenMP clauses such as `linear(k)` and `reduction(+: s)` can change listed items.
  With `default(private)`, account for referenced variables unless a clause preserves them.
- Unknown summaries include a reason. Check for missing bodies, dummy Routines, procedure pointers,
  FINAL bindings, unsupported intrinsics, unknown or call-capable OpenMP directives,
  unmatched constructs and INCLUDE lines in a Routine's specification part.
