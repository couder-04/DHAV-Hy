---
description: Verify the working tree and draft the commit message, changelog entry and PR description
argument-hint: [version or short note]
---

Prepare a release of the current changes. Note from the user: $ARGUMENTS

1. Run `verifier`. If it is not green, stop and report what failed.
2. If the diff touches auth, input handling, file access or dependencies and
   `security` has not reviewed it in this session, run `security`.
3. Run `docs` if behaviour, setup steps or an interface changed and the
   documentation does not say so yet.
4. Run `release` with the diff summary and the plan. It drafts the commit
   message, the changelog entry and the PR description.
5. Show the drafts to the user.

Stop there. Commit, tag, push and open the pull request only when the user
says to.
