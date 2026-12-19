## Commits

Prefer multiple shorter commits.
A short subject naming what changed, like `Refactor type spec lowering test`.
The body of a commit that belongs to an issue must reference it, as `Part of #12`.
The pull request that finishes the issue says `Closes #12` in its description.
Only a short summary or clarification of a decision is allowed in the body.
It is recommended that the body stays empty for most commits.

## Verification

Which checks fit which change: `docs/verification.md`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on the fork `mntjams/ftc` (never upstream), via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.

### Reviews

A review of a change that adds or narrows a refusal probes it with gfortran. See `docs/agents/review.md`.
