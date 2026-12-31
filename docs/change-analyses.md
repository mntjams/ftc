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

## What does a statement do?

`source_analysis.statement_effects.describe` answers for an expression, a statement, a construct or several statements.

| Answer | Lists |
| --- | --- |
| `reads` | Variables whose value or properties the nodes may read, each with its whole reference. `size(a)` is an inquiry. |
| `changes` | Variables they may change, with the kind of change. An Actual argument counts as handed, whatever its Dummy argument says. |
| `calls` | Parts that may run a Routine: `CALL`, functions, defined operators, redefined operators and assignments, defined input or output, and finalization |
| `jumps` | `EXIT`, `CYCLE`, `RETURN` and `STOP` through which control may leave the nodes, each with the construct it is for |

- **Unknown is an answer.** Where the sources or FTC don't tell, the answer is an `UnknownPart` in place of the list.
  It counts as true and can't be iterated over, so Pyright reports a caller that forgets it. `unknown` collects them all.
- **Everything that may happen counts.** An empty list means that nothing does.
- **Directives** are in `directives` and in no other answer. Change summaries read those of OpenMP.
- **New forms** — A statement that `frontend.control_flow` doesn't list, or that [FTC refuses](../compiler/README.md#refused-forms),
  gives unknown answers.

| For one question alone | API |
| --- | --- |
| May this run a Routine? | `statement_effects.may_call`, or `read_call_kind` for a single node, such as an assignment |
| Which nodes name what they run? | `statement_effects.list_explicit_calls`. `callees.list_calls` resolves them, `callees.list_hidden_calls` the rest. |
| Where may control go? | `frontend.control_flow.list_leaving_jumps`, or `list_jumps` for those that stay inside too. Syntax only. |

Don't list jumps or call-like nodes in a pass. A pass may still list the statements that it can rewrite.

## Name and statement queries

| Question | API | Scope |
| --- | --- | --- |
| What does a name denote? | `frontend.source_effects.SourceEffects` | All sources at selection and export. Unresolved names have no binding. |
| Which names alias? | `source_analysis.names.Names.find_entity` | A Routine and its hosts. Local and host variables share `module=None`. |
| Where was a variable declared? | `Names.find_variable` | Preserves the declaring scope |
| Which references does a statement change? | `frontend.changed_references.list_changed_references` | Syntax only. Each comes with its kind: store, allocate, deallocate or associate. Nothing for what a called Routine changes or the objects of a namelist group. |
| Which values can later statements read before they set them? | `frontend.control_flow.ControlFlow` | One Routine's statements, along loops, branches, `EXIT` and `CYCLE`. The caller describes each statement. Any other statement gives an unknown answer. |
| Can later statements read what a reduction leaves in a scalar? | `source_analysis.later_reads.LaterReads` | One Routine's own scalars, by name. Ask `may_be_hidden` first for reads that no name shows. |
| Can later statements read what an Entry keeps to itself? | `scopes.liveness.collect_later_reads` | One Routine's scalars and private arrays. An unknown answer counts as a read, and so does a variable that an internal Routine names, whatever calls that Routine, or that `DATA` or a statement of its `BLOCK` such as `SAVE` keeps until the next call. A CALL of a generic name reads all that it names and sets nothing. Raises for a CALL whose arguments do not fit the Routine that FTC finds: by a generic name anywhere in the Routine, by another name only where it may follow the Nests. |
| Which names can change? | `source_analysis.associations.list_changed_names` | Names as written, each with its reference. Adds namelist `READ` objects. `describe` adds what calls may change. |
| Through which Dummy arguments can a call change its Actual arguments? | `source_analysis.callees.list_changed_dummies` | A Routine or interface body. A Dummy argument with attributes in a separate statement counts. |

- **Reach** — `Names.find_reach` may return `CALLS` or `ANYTHING` without following calls.
- **Exposure and aliasing** — `find_exposure`, `read_aliasing` and `may_redefine`.
- **Specialization** — `associations.list_given_names`.

## Decisions during preparation

### Can an Entry inline a Helper?

`scopes.helper_closure.is_pure` and `collect_helper_closure` inspect transitive calls.
Only locals and `INTENT(OUT/INOUT)` Dummy arguments may change.
An unresolved call prevents the purity proof, also one of a function, by an operator or through an object.

### Can a Nest invalidate its Index check?

`source_analysis.syntax_queries.list_assigned_names` yields lowercase names with repeats.
`collect_assigned_names` keeps each name once and skips loops without a variable.
Callers choose which targets, `DO` variables and `CALL` arguments count.
`collect_assigned_scalars` keeps the uncounted-loop marker and can include all argument names.

`scopes.resident_index_writes.list_indirect_writes` counts assignments to plain names
for forwarding. A `DO` variable or an Actual argument such as `k` or `cfg%limit` can
invalidate forwarding of `k` or `cfg`. The assignment walk exempts an Actual argument
only when `list_changed_dummies` leaves out its Dummy argument: one with `VALUE`, or with
`INTENT(IN)` and no `POINTER`. A separate walk follows pure Helpers to translate their
array reads and check for writes.

### Can a function read Lists during gathering?

`resident.list_gathers._check_called` and `_may_read_lists` follow functions visible locally,
through hosts or modules and via `USE` across sources. Require declared `PURE` functions.
A component path through a List or an undeclared path may read one.
Unresolved calls and `CALL` statements in the Nest prevent gathering.

### Which arrays can host code change?

`scopes.resident_uses.collect_array_uses` and `resident.project.HostAudit.collect_reached`
follow calls after export. They track arrays and pointers by declaring scope, omit scalars
and flag calls that might reach unknown code.

| Change by | Read from |
| --- | --- |
| Assignment, `READ` item, status or other specifier, `ALLOCATE`, `DEALLOCATE` | `list_changed_references` |
| Call | `list_changed_dummies` of each known target. An unknown target may change every Actual argument. |
| `READ` of a namelist group | `Names.list_namelist_variables`. `WRITE` reads the same variables. |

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
`source_analysis.change_summaries.summarize_changes` once per preparation.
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
checks what the loop can change, including module variables.

### Which Routines can a call reach?

**A known target does not rule out an Opaque call.** One caller may name a Routine
directly while another passes a pointer to a Routine.

- **Call resolution** — Selection, export and change summaries use `read_call_model` on their own parse trees.
  `source_analysis.callees.list_calls` and `list_hidden_calls` cover generic specifics, type bindings,
  defined operations, assignments, intrinsics and Outside code. `resolve_call` joins explicit targets.
  Export keeps the passed object's Dummy argument by name.
- **Receivers** — The declared type of a Receiver excludes bindings that a type-bound call cannot run.
  See [which bindings remain](#which-bindings-can-a-receiver-run).
- **Forwarded Dummy arguments** — When a caller forwards a Dummy argument naming a Routine,
  export follows the chain of Dummy arguments to collect known targets.
- **Internal subroutines** — Export can check the entire host. If every reference is a direct call
  supplying a known Routine for a given Dummy argument, a simple call through that argument has
  a complete set of targets. Taking the subroutine's address or passing an unknown target
  keeps the call Opaque.
- **Outside candidates** — A matching source Routine or intrinsic operation can rule out an
  outside candidate unless an inner import may hide it.

### Which bindings can a Receiver run?

`source_analysis.source_types` knows each derived type by its definition, so types renamed on `USE` and
types of one name in two scopes stay apart. Keywords then filter the bindings that remain.

| Receiver | Bindings |
| --- | --- |
| `type(plane) :: p` | Its own, or the nearest inherited one |
| `class(frame) :: self` | The same, and every override in a type that extends `frame`, at any depth |
| `self%frame` in an extension of `frame` | Those of `type(frame)` |

The declared type also decides which specific bindings a generic name stands for.
A type whose parent the sources do not show may extend any of them, so `class(frame)` keeps its bindings too.
A `PRIVATE` binding stays possible beside one of its name in another module, which GNU Fortran
lets override it although the standard does not.

A call keeps every binding of the name, plus Outside code where a missing module may define the type, if:

- no declaration in the sources gives the Receiver a derived type, as for `class(*)`;
- its type extends, at some step, a type that no source defines;
- `ASSOCIATE` or `SELECT TYPE` binds the name that the Receiver starts from;
- any type has a procedure pointer component of the name;
- the sources show no routine for the binding in the types above.

### Which effects are easy to miss?

- **Finalization** — A type from a module that the sources don't hold can have a finalizer.
  `resolve_end` counts it as Outside code. Types in the sources [can't have one](../compiler/README.md#refused-forms).
- **Defined operations** can retain an operand through a pointer.
- **Outside code** can change Actual arguments and invoke Routines passed to it.
  The `outside_code` patterns describe names brought in by missing modules. An unmatched
  external call without a source definition makes the summary unknown.
- **OpenMP clauses** such as `linear(k)` and `reduction(+: s)` can change listed items.
  With `default(private)`, account for referenced variables unless a clause preserves them.

**Unknown summaries include a reason.** Check for missing bodies, dummy Routines, procedure pointers,
[refused forms](../compiler/README.md#refused-forms), unsupported intrinsics, unknown or call-capable OpenMP directives,
and unmatched constructs.
