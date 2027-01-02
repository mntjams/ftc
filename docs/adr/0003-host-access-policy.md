# Host access is precise only for plain statements

[Host access](../residency.md#host-access) that is too narrow gives wrong results silently. Access that is
too wide only costs a transfer. It also produced more issues than any other decision (41 of 187),
since each fix added precision for one more form. So FTC names single arrays only where it understands
the whole statement.

| Statement | Access |
| --- | --- |
| Assignment, `WHERE`, `FORALL`, condition, loop, `WRITE`, `PRINT`, `ALLOCATE`, `DEALLOCATE`, `MOVE_ALLOC`, or a call whose targets and arguments are known, if each kept array has a name of its own there | The arrays it reads or changes |
| Anything else, such as `READ`, or a statement that reaches a kept array through a pointer, an associate name, an allocatable object or an element of an array of objects | Publish all values |
| Code that may run an Entry and then use, change or free what the Entry keeps | End the epoch |

`HostAudit.decide` in `compiler/resident/host_access.py` is the only place that chooses. The export describes what
code does, and the splice writes what was decided. A new form thus publishes until someone proves that it is plain.

**What ELMM master needs to stay precise.** These forms run in its time step, in the Routines named here:

- **Masked and indexed assignments** — `OutTStep` counts `Scalar_Intermitency` in a `WHERE`. `PoissSOR` has three
  `FORALL` constructs, though no benchmark selects that solver.
- **Output** — `Profiles_Save` has 19 loops with `WRITE`, which run whenever the time loop saves profiles.
  `OutputTimeSeries` writes its buffers from the time loop when they are full.
- **Components of all elements** — `GroundUstarUVW` and its siblings read `points%ustar` through Lists, and
  `OutTStep` reads `probes%ui`. An Entry keeps such a component for all elements at once.
- **Sections that stand in one piece** — `Profiles_Save` hands over `p%temp(1:Prnz)`.
- **Local arrays** — FTC releases an array before its storage ends with its Routine or `BLOCK`, and the epoch goes on.
  `MomentumDiffusion_4ord_5point` (`Fl`) and `Profiles_Save` (`sssgs`) do this.
- **Callbacks** — The `associated` guard keeps the epoch open for the boundary Routines that
  `ScalarDiffusion_implicit` gets.
- **Callees** — Receiver types of type-bound calls and targets of procedure pointers tell which Routines run.

**Objects passed by C address** publish like other pointers. FTC still proves which object a call such as
`pthread_create(..., c_funloc(SaveBuffers), c_loc(Dnp))` hands over, since a thread may use it while Nests run.
Without the proof, the Nests that fill frames stay on the host. `TFrameDomain_DoSave`,
`TSurfaceFrameDomain_DoSave` and `TStaggeredFrameDomain_DoSave` save frames this way.

Other precision needs a [protected run](0002-protected-elmm-runs.md) that loses coverage or gains a transfer without it.
