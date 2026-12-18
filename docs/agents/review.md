# Reviewing a refusal

Read this when a change adds, narrows or moves a place where the compiler refuses: **Specialization** raising `ValueError`, a **Pruned copy** given a reason, an ASSOCIATE construct that stays, a nest that stays on the host. Such a change is reviewed with **probes**: small Fortran programs, each run through gfortran as written and as the compiler leaves it.

## Steps

1. **List the ways around the refusal.** Name every Fortran construct that can break the fact the refusal guards.
   For Specialization that fact is "nothing changes a tested variable", and the ways include: an assignment, an associate name, an argument of a call or a function reference, a pointer, a TARGET or EQUIVALENCE alias, an internal routine through its host, a USE rename, a COMMON block, a namelist READ.
   Done when each way names its construct, not a category.
2. **Probe each way.** Write a program that uses it, run it through the compiler, and run the original and the result through gfortran.
   A program the compiler transforms whose printed values differ is a **soundness** finding: report it with both outputs.
   Done when every way has a probe that the compiler refuses or whose values agree.
3. **Probe the correct code beside it.** Write programs that come close to the refusal and are right, such as an array where a function could be, an intrinsic, or a pointer pointed elsewhere.
   One that the change now refuses is an **over-refusal** finding.
   Done when each new condition of the refusal has such a probe.
4. **Check a difference against main before reporting it.** A behaviour that differs from main is a finding only once the same probe runs on main and gives another answer.
   Run main from an export: `git archive mntjams/main compiler | tar -x -C <dir>`, then run the probe with `PYTHONPATH=<dir>` from inside `<dir>`.

## Tools

- `run_program` and `specialize_step` in `compiler/tests/test_resident_specialize.py` build and run a probe with gfortran.
- `find_fortran_compiler` and `require_fortran` in `compiler/tests/resident_application_support.py` find gfortran.
- A finding becomes a test in the change's test file, with gfortran's values for both texts.
