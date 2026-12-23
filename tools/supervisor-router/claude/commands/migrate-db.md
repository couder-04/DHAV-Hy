---
description: Plan and write a database schema migration with a rollback, then review it
argument-hint: <what should change in the schema>
---

Schema change requested: $ARGUMENTS

This is an L task. Follow the routing policy with these specifics:

1. `scout`: find the migration tool, the existing migrations directory, the
   naming convention and every place the affected tables are read or written.
2. `planner`: produce the steps. The plan must keep the currently deployed
   code working (add before remove) and name a rollback for each step.
3. `critic`: check the plan for locks, long backfills and data loss.
4. `db-migrator`: write the migration. Scope is the migrations directory
   only. It runs against a local or throwaway database, never a shared one.
5. `backend` or `implementer`: update the code that uses the schema, in a
   separate step with its own file scope.
6. `tester`, then `reviewer`, then `verifier`.

Before step 4, show the user the plan and the rollback and wait for a yes.
Never run a migration against a database that is not local.
