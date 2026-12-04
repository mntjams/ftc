## Commits

Prefer multiple shorter commits.
A short subject naming what changed, like `Refactor type spec lowering test`.
The body of a commit that belongs to an issue must reference it, as `Part of #12`.
Once the review is finished and its fixes are committed, amend the last commit to say `Closes #12` instead.
Only a short summary or clarification of a decision is allowed in the body.
It is recommended that the body stays empty for most commits.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on the fork `mntjams/ftc` (never upstream), via `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.
