You are finishing a code refactor in ${PULSAR_LOCAL}/deep (a new local git repo, no commits).
The old flat folder ${PULSAR_LOCAL}/pulsar-design-wt/design/pipeline is the REFERENCE: read it, never edit it.

Already done (by Claude): files copied into this layout, imports rewritten to package form, sys.path hacks removed,
pyproject.toml + editable install in ./.venv (use ${PULSAR_LOCAL}/deep/.venv/bin/python for everything).
  deep/s0/worlds.py  deep/s1/sense.py
  deep/s2/{targets,features,importance,guesser,nets,baselines,rivals,fades,metrics,evaluate,plots}.py
  deep/data/{collect,dataset,split,pack,clean,analysis,validate,falls_summary}.py + drivers.json   (was s2data/ + mech/*.py)
  deep/training/{trainer,train,experiments}.py   deep/training/job/{scheduler,tasks,gpu_worker,telemetry,report,run,dry,screen}.py + rules.json (was s2job/)
  param/ (PARAM sbatch + sh)   garuda/ (was mech/: pbs, sh, requirements txt)   kaggle/ (was kaggle_collect/)
  tests/{run_tests,test_mutations,test_fix_p1,e2e_dry}.py  tests/s2/{test_compare,test_guesser_p1,test_features,test_nets}.py
  tests/data/{test_dataset_p1,test_s2data}.py  tests/training/{test_train_p1,test_trainer,test_s2job}.py
Rule: NO logic changes. Only paths, imports, entry points. Behaviour must stay identical.

Your tasks:
1. Write tests/run_all.py: runs tests.run_tests.run(out/"rt") (75 checks incl. its 6 suites) then the run() of
   tests.s2.test_features, tests.s2.test_nets (run() takes no arg), tests.data.test_s2data, tests.training.test_trainer,
   tests.training.test_s2job (each into out/<name>); prints "[pass]/[FAIL] suite: name" lines and a final count line;
   exit 1 on any FAIL. Usage: `.venv/bin/python -m tests.run_all <scratch dir>` from the repo root.
   Baseline in the old folder: 75 + 14 + 14 + 12 + 17 + 19 = 151 pass. The new repo must give exactly 151 pass.
2. Run it (scratch dir under /tmp/claude-1000/-home-noblehalogen-InterIIT26-pulsar-design-wt/17fb7747-5cfc-4165-8b4f-d185b8538edc/scratchpad/refactor/run1)
   and fix every failure caused by the move (wrong import path, module looked up by old flat name, file paths via
   __file__, subprocess calls that ran "python file.py" -> must become "python -m deep....", strings like
   "s2job.x"/"s2data.x"/module names used by importlib or by test_mutations / test_fix_p1 F14.3, which runs with
   python -I so the package must be importable from the installed venv). Also run `.venv/bin/python -m tests.e2e_dry <dir>`
   (must print E2E OK and LOADER PATH OK) and `python -m deep.training.job.screen` on the e2e fake pack if easy.
3. Cluster scripts (param/*.sbatch *.sh, garuda/*.pbs *.sh, kaggle/*.py *.json): replace old paths
   `$SRC/design/pipeline/...`, `pulsar_design/design/pipeline/...`, `design/pipeline/drivers.json`, `cd .../design/pipeline`,
   `python collect.py`, `python -m s2job.run`, `s2job/rules.json`, `mech/...`, `kaggle_collect/...` with the new layout
   (code root = repo root; drivers at deep/data/drivers.json; run modules with `python -m deep.data.collect`,
   `python -m deep.training.job.run`, `python -m deep.training.job.screen`, `python -m deep.training.train`,
   `python -m deep.data.validate`, and export PYTHONPATH=<code root> before them so no install is needed on clusters).
   Keep job names (pulsar_*), accounts, resources, everything else unchanged. Then `bash -n` every .sh/.sbatch/.pbs.
   Update docstring usage lines in python files that say `python tests/x.py`, `python mech/validate.py`, `python -m s2job.run` etc.
4. Write README.md (short, plain sentences): what each module is (s0, s1, s2, data, training, training/job, param, garuda,
   kaggle, tests), how to install (`uv venv --python 3.12 .venv && uv pip install -e ".[collect]"`), how to run tests,
   how to submit the screen job, and that designs/docs live in pulsar-design-wt/design. Add a .gitignore (.venv, __pycache__, *.pyc, runs/, out/).
5. Final checks: `grep -rn "sys.path.insert"` (only deep/data/collect.py driver-scripts line allowed),
   `grep -rn "design/pipeline\|s2job\|s2data\|kaggle_collect\|mech/"` over the repo (should be nothing except
   historical comments that name old docs; list any you leave and why).
Never run simulation or real training (the tiny synthetic tests are fine). Never git commit. Do not touch files outside
${PULSAR_LOCAL}/deep except scratch output. At the end print: files changed, test counts, anything you could not fix.
