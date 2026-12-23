---
description: Review a pull request with the reviewer and security agents and summarise what blocks a merge
argument-hint: <pr-number-or-url>
---

Review pull request $ARGUMENTS.

1. Fetch it yourself with `gh pr view $ARGUMENTS` and `gh pr diff $ARGUMENTS`.
   If `gh` is not authenticated, say so and stop.
2. Size it with the routing policy. For an S-sized diff, review it yourself.
3. Otherwise run `reviewer` and `security` in parallel. Give each the diff,
   the PR description and the paths touched. They are read-only.
4. If either reports something it could not confirm, check it yourself or
   send one `scout` to confirm it.
5. Reply with: a verdict (merge / changes needed), blockers with file and
   line, non-blocking notes, and what nobody verified.

Do not comment on the pull request, approve it or push anything unless the
user asks.
