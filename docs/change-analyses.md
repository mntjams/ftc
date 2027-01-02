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
| Does a condition ask only for the values of names, as `n > 1` does? | `evaluations.Evaluation.reads_only_names` |
| Where may control go? | `frontend.control_flow.list_leaving_jumps`, or `list_jumps` for those that stay inside too. Syntax only. |

Don't list jumps, call-like nodes or changing statements in a pass. A pass may still list the statements that
it can rewrite, [with a reason next to the list](../CODING_STANDARDS.md#treat-equivalent-fortran-forms-alike).

## May an expression be evaluated again?

A pass may evaluate an expression once more or at another place, such as ahead of a loop.
`source_analysis.evaluations.Evaluation` answers that as four questions. Ask those that your rewrite needs.

| Question | API | Nothing found for |
| --- | --- | --- |
| Does it do more than give a value? | `find_effect` | No calls, calls of functions declared `PURE`, and, with `summaries`, calls of functions that only compute their results |
| May it fail where the source doesn't evaluate it? | `find_failure` | Constants, variables that always exist, their bounds, elements at constant subscripts, and operations without a division of integers |
| May something that it reads have changed in between? | `find_change` | Variables that nothing in the `Between` changes, by their names, by a call or by another name of their storage |
| Do its names mean something else there? | `find_other_meaning` | Names that no `ASSOCIATE`, `BLOCK`, `FORALL` or implied `DO` gives anew |

- **Answers** — Each is the first `Obstacle` with its reason, or None where the sources show that there is none.
- **All four at once** — `find_obstacle_before` asks whether the expression can be evaluated once, just before the
  statements that evaluate it now. `decides_ahead` adds that it reads no array, for conditions that the host asks.
- **Inquiries** — `size(a)` changes only with the bounds of `a`, not with its elements.

`Between` holds what runs in between. Make it once for all expressions of a loop or **Nest**.

| Calls in it | Pass | Each call may change |
| --- | --- | --- |
| Any | Nothing more | What it is handed and every variable that it can reach. A routine declared `PURE` changes only what its `INTENT` says. |
| Followed through the sources | `summaries=` | What its change summary says |
| Those of an **Entry** | `helpers=`, or `scopes.resident_calls.follow_nests` | What a **Helper** is handed and its `INTENT` says |
| Functions known to only compute their results | `pure=True` | Nothing |

## What does a name mean?

One resolver answers for every pass, for Entry extraction and for direct compilation: `frontend.resolver.Resolver`.
The innermost scope that names a name gives its meaning: an `ASSOCIATE`, `SELECT TYPE` or `BLOCK` construct around the place,
the Routine, its hosts and their module. A `USE` belongs to the scope that holds it, with its renames.

| Question | API |
| --- | --- |
| Which scope gives a name its meaning? | `Resolver.find_meaning`, or `find_origins` for each meaning that it may have |
| What does it mean at a node of a Routine? | `associations.Scopes`, also through associate names |
| What does a declaration say? | `names.Names`, by name in one Routine, or `look_at` a node of it |
| Which variable with a resource of the export is it? | `SourceEffects.find_variable`, or `find_known_variable` for a Nest |
| Which Routines does it call? | `callees.list_calls` for a call, `SourceEffects.resolve_routine` for a name alone |
| Which derived type is it, and which type declares a component? | `SourceTypes.find_type` or `SourceEffects.find_type`, then `SourceType.find_component`. Each type has one record, known by its definition. |

- **Three answers** — Each lookup gives what it found, `None` or `UNKNOWN`.
  Pyright reports a caller that forgets one, unless it only tests for a truth value.
  - `None` means that there is none: no scope names it, or it is something else, such as a Routine.
  - `UNKNOWN` means that the sources don't tell. A module without a source may bring the name, two `USE` statements
    disagree, or a separate statement such as `target :: w(8)` keeps the type declaration from telling all.
- **Unknown stays unknown** — Refuse, or count every variable that the name may be (`list_possible_variables`).
  `find_known_variable` raises, which keeps the Nest on the host.
- **Generic names** — A generic name keeps the Routines of each scope around the call that makes it generic.
  A call whose arguments fit none of the nearer ones runs one of a host.
- **Modules without a source** — For calls, they bring the names that `outside_code` lists.
  For variables, a whole `USE` of one may bring any name.
- **Kept per source** — `SourceReader` keeps what a source alone says with its tree, and a tree is kept by its text.
  So an edit of one source reads that source again and no other. What depends on other sources, a `Resolver` keeps.

## Name and statement queries

| Question | API | Scope |
| --- | --- | --- |
| Which names alias? | `source_analysis.names.Names.find_entity` | A Routine and its hosts. Local and host variables share `module=None`. |
| Where was a variable declared? | `Names.find_variable` | Preserves the declaring scope |
| Which references does a statement change by itself? | `frontend.changed_references.list_changed_references`, or `collect_changed_names` for the names alone | Syntax only. Each comes with its kind: store, allocate, deallocate or associate. Nothing for what a called Routine changes or the objects of a namelist group. `describe` adds both. |
| Which values can later statements read before they set them? | `frontend.control_flow.ControlFlow` | One Routine's statements, along loops, branches, `EXIT` and `CYCLE`. The caller describes each statement. Any other statement gives an unknown answer. |
| Can later statements read what a reduction leaves in a scalar? | `source_analysis.later_reads.LaterReads` | One Routine's own scalars, by name. Ask `may_be_hidden` first for reads that no name shows. |
| Can later statements read what an Entry keeps to itself? | `scopes.liveness.collect_later_reads` | One Routine's scalars and private arrays. An unknown answer counts as a read, and so does a variable that an internal Routine names, whatever calls that Routine, or that `DATA` or a statement of its `BLOCK` such as `SAVE` keeps until the next call. A CALL by a generic name of several Routines reads all that it names and sets nothing. Raises for a CALL that may follow the Nests and whose arguments do not fit the one Routine that FTC finds. |
| Can the call around an Actual argument change it? | `source_analysis.callees.may_change_argument` | All targets of the call. Without the sources' Routines, only one declared `PURE` is known. |
| Through which Dummy arguments can a call change or read its Actual arguments? | `frontend.dummies.read_passing`, or `Binding.passing` for a variable of `SourceEffects` | A Routine or interface body, with attributes from any statement. See [the rule](#may-a-call-change-an-actual-argument). |
| Which Actual argument is for which Dummy argument? | `frontend.arguments.pair_arguments`, or `source_analysis.callees.pair_call_arguments` with `PASS` and the caller's interface | One reference. The result has the pairs, the first misplaced argument with its reason, and the missing Dummy arguments. |
| What type, kind and rank does a value have? | `source_analysis.value_types.ValueTypes` | A Routine's scopes. What the sources do not show is None. `callees.make_value_types` adds the results of source functions. |
| What value does an INTEGER constant expression have? | `frontend.kinds.ConstantEvaluator` | Any scope of the sources. Literals, named constants, `+`, `-`, `*`, `/`, `**`, `KIND` of a literal and the `SELECTED_*_KIND` functions. Any other expression has no value. |

- **Reach** — `Names.find_reach` may return `CALLS` or `ANYTHING` without following calls.
- **Exposure and aliasing** — `find_exposure`, `read_aliasing` and `may_redefine`.
- **Specialization** — `associations.list_given_names`.

## Decisions during preparation

### Can an Entry inline a Helper?

`scopes.helper_closure.is_pure` and `collect_helper_closure` inspect transitive calls.
Only locals and `INTENT(OUT/INOUT)` Dummy arguments may change.
An unresolved call prevents the purity proof, also one of a function, by an operator or through an object.

Before the export, `ChangeSummaries.runs_host_code` tells whether a `CALL` surely runs a Routine that can be no Helper.
Where the sources leave that open, it is False.

### Can a Nest invalidate its Index check?

`scopes.resident_index_writes` asks one `Between` of the Nest for all that changes, and one of each pure Helper
that it follows.

- **Forwarding** — An Index check writes out the value of a scalar such as `k` after `k = idx(i)`. The Nest may
  assign `k` once, and change nothing that the value reads.
- **Conditions** — A `DO` variable or a changed Actual argument such as `k` or `cfg%limit` invalidates a
  condition that reads `k` or `cfg`.

### Can a function read Lists during gathering?

`resident.list_gathers._check_called` and `_may_read_lists` follow functions visible locally,
through hosts or modules and via `USE` across sources. Require declared `PURE` functions.
A component path through a List or an undeclared path may read one.
Unresolved calls and `CALL` statements in the Nest prevent gathering.

### Which arrays can host code change?

`scopes.resident_uses.collect_array_uses` reads the shared answer about the statements (`statement_effects.describe`)
and the calls in them, and sorts what they name by array. `resident.host_access.HostAudit` adds what the host
Routines behind the calls do, and [decides which access the code gets](residency.md#plain-statements).

| Found | Read from |
| --- | --- |
| The arrays that a reference names, and the components that it reaches beside them | `scopes.resident_references.read_reference` |
| What a call does with an Actual argument | `Passing.may_change` for each Dummy argument of each known target. An unknown target may change every Actual argument. |
| Whether a call gets the argument in its place or a copy | `scopes.resident_arguments.find_handed_copy` |
| Arrays that end with their Routine or `BLOCK` | `scopes.resident_lifetimes.collect_ending_arrays` |

**No answer is not the same as no array.** A name that the sources do not show comes back as `Reference(unknown=True)`, and
the code publishes. The record of a Routine without an analysis says so too. `HostAudit` stops with an error if a called
Routine has no record at all.

A component goes by the type that declares it, such as `frames::frame%u`. So the audit can tell whether an Entry may
keep it in any object, also in one that the code reaches through a pointer or an element.

### May a call change an Actual argument?

`frontend.dummies.Passing` has the one rule. An attribute counts wherever it stands, in the type
declaration or in a statement such as `intent(in) :: x`.

| Dummy argument | May change it | May use its value |
| --- | --- | --- |
| No `INTENT` | Yes | Yes |
| `INTENT(IN)`, or `VALUE` | No | Yes |
| `INTENT(IN)` with `POINTER` | Yes, its target | Yes |
| `INTENT(OUT)` | Yes | No |
| `INTENT(INOUT)` | Yes | Yes |
| Not known | Yes | Yes |

Two callers add a policy:

- **Helpers** must state `INTENT` or `VALUE` for each Dummy argument, as a `PURE` Routine does.
- **Direct compilation** takes an Entry's scalar without `INTENT` for `INTENT(IN)` and its array for
  `INTENT(INOUT)`. A write to such a scalar is an error.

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
| `list_repeatable_functions` | Which functions may an expression call again? [`Evaluation`](#may-an-expression-be-evaluated-again) asks this with `summaries`. |

Such a function must have known targets, change nothing observable and avoid I/O, stops,
synchronization and external state. `Evaluation.find_change` also follows the names that it and the functions
it calls read, including those that an internal routine takes from its host.

### Which Routines can a call reach?

**A known target does not rule out an Opaque call.** One caller may name a Routine
directly while another passes a pointer to a Routine.

- **Call resolution** — Selection, export and change summaries use `call_model.read_call_model` on their own parse trees.
  `source_analysis.callees.list_calls` and `list_hidden_calls` cover generic specifics, type bindings,
  defined operations, assignments, intrinsics and Outside code. `resolve_call` joins explicit targets.
  Export keeps the passed object's Dummy argument by name.
- **Arguments** — A call drops the targets whose Dummy arguments its arguments cannot be for, by number,
  keyword or a missing required one. If they fit none, all targets stay and the call may run another
  Routine, with the first mismatch as the reason.
  A generic reference also [compares types, kinds and ranks](#which-routine-does-a-generic-reference-run).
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

### Which Routine does a generic reference run?

`callees.list_calls` and `list_hidden_calls` decide it for every pass: selection, export, change summaries,
Host access, copies, Threaded routines and `TARGET`. No pass filters their targets again.

**A specific Routine goes only if the sources prove that it can't run.** A wrong drop gives wrong values and no error,
while a Routine too many costs a transfer.

| Reference | Specific Routines to choose among |
| --- | --- |
| `call put(x)`, `y = val(x)` | Those of each scope that makes the name generic, the nearest scope first |
| `call obj%put(x)` | Those of the generic binding in the Receiver's type and the types that it extends |
| `u + v`, `u .plus. v`, `a = b` | Those of each interface in sight, after `USE`, `ONLY`, `PRIVATE` and renames, and of both operands' generic bindings |

Each answer of `_takes_call` is yes, no, or None where the sources don't tell.

- **No** — The number or a keyword is wrong, or a known type, kind or rank can't match. Kinds count by value, so
  `real(8)`, `double precision` and `real(rp)` are one. `type(t)` takes a declared type `t`, and `class(t)` also its extensions.
  Ranks must be equal unless the Routine is `ELEMENTAL`.
- **Yes** — Each argument surely fits. Then no other Routine of the same interface runs, since Fortran requires them
  to differ for every call, and none of a scope further out. This never counts between two interfaces for an operator.
- **None** — The Routine stays. So it is for a type from a missing module, a name under a type guard, an array for an
  `ELEMENTAL` Routine, an argument that names a Routine, `SEQUENCE` and `BIND(C)` types with two definitions, and a
  Routine with `NO_ARG_CHECK` or `IGNORE_TKR`. The compiler chooses the kind of an operation on two `LOGICAL` kinds, and
  GNU Fortran gives the default kind to an associate name of any `LOGICAL` operation, so both kinds stay open.

| If no Routine is left | The reference |
| --- | --- |
| The name is also that of a derived type or an intrinsic Routine | constructs an object, or runs the intrinsic Routine |
| The types allow intrinsic assignment or an intrinsic operation | has that meaning |
| A module that no source holds may define the operation | runs Outside code |
| Otherwise | is an unknown call: all targets stay, and it has a reason |

- **Overrides** — The declared type of an operand or Receiver chooses the binding. All overrides in its extensions stay,
  although their own Dummy argument is narrower.
- **Intrinsic assignment** runs the type-bound assignments of the components and of the parent, at any depth. An interface
  for a component's type alone doesn't count. A call for an assignment has both sides as `actuals` only if one of its
  Routines surely runs.
- **`PRIVATE` generic bindings** count only in their module.
- **A module without a source** may pass on each interface for an operator or assignment that the sources have. Such
  Routines stay, unless one in sight surely takes the operands.

**GNU Fortran differs from the standard** in some cases. FTC keeps the Routines of both.

| Case | What GNU Fortran runs |
| --- | --- |
| A `PRIVATE` generic binding outside its module, where an extension has an accessible one of the same name | That binding too |
| `a .op. b`, where the binding passes `b` and the type of `a` has the generic binding too | What the type of `a` binds, although `b` may override it |
| A component whose type binds any assignment, and an interface in sight that takes the component | The Routine of the interface |
| An associate name of a `LOGICAL` operation | The Routine for the default kind |

### Which bindings can a Receiver run?

`source_analysis.source_types` knows each derived type by its definition, so types renamed on `USE` and
types of one name in two scopes stay apart. The arguments then filter the bindings that remain.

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
