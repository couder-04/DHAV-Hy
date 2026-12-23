import re
from pathlib import Path
R = Path("${PULSAR_LOCAL}/deep")
def sub(f, old, new, count=1):
    p = R / f; s = p.read_text(); n = s.count(old)
    assert n == count, f"{f}: {old!r} found {n}x"
    p.write_text(s.replace(old, new))
# 1. generic sys.path lines that point into the old flat folder
pat = re.compile(r"^[ \t]*sys\.path\.insert\(0, str\((?:Path\(__file__\)\.resolve\(\)\.parents?\[?\d?\]?|Path\(__file__\)\.resolve\(\)\.parent|HERE(?:\.parent)?)\)\)[^\n]*\n", re.M)
for p in list(R.rglob("*.py")):
    s = p.read_text(); s2 = pat.sub("", s)
    if s2 != s: p.write_text(s2); print("path hack removed:", p.relative_to(R), s.count("sys.path.insert") - s2.count("sys.path.insert"))
sub("deep/training/job/run.py", "if __package__ in (None, \"\"):\n", "")
sub("deep/training/job/tasks.py", "PIPE = HERE.parent\nif str(PIPE) not in sys.path:\n    sys.path.insert(0, str(PIPE))\n",
    "PIPE = HERE.parents[2]                                # the repo root: code hash, test commands\n")
for f in ("deep/data/split.py", "deep/data/clean.py", "deep/data/analysis.py"):
    p = R / f; s = p.read_text(); s2 = re.sub(r"^from \. import _PIPE[^\n]*\n", "", s, flags=re.M); assert s2 != s; p.write_text(s2)
# 2. job test commands (C1S): run suites as modules from the repo root
sub("deep/training/job/tasks.py", 'cmds = [[py, str(PIPE / "tests" / "run_tests.py"), str(out / "rt")]]',
    'cmds = [[py, "-m", "tests.run_tests", str(out / "rt")]]')
sub("deep/training/job/tasks.py", 'cmds += [[py, str(PIPE / "tests" / f"{s}.py"), str(out / s)] for s in call.ctx.rules.get("c1s_suites", [])]',
    'cmds += [[py, "-m", SUITE_MODULE[s], str(out / s)] for s in call.ctx.rules.get("c1s_suites", [])]')
sub("deep/training/job/tasks.py", 'RULES_PATH = HERE / "rules.json"\n',
    'RULES_PATH = HERE / "rules.json"\n'
    'SUITE_MODULE = {"test_s2data": "tests.data.test_s2data", "test_features": "tests.s2.test_features",\n'
    '                "test_nets": "tests.s2.test_nets", "test_s2job": "tests.training.test_s2job",\n'
    '                "test_trainer": "tests.training.test_trainer"}\n')
# 3. trainer code hash: files under the package
sub("deep/training/trainer.py", 'CODE = ["trainer.py", "nets.py", "guesser.py", "features.py", "dataset.py", "targets.py", "sense.py", "worlds.py",\n        "s2data/pack.py", "s2data/split.py", "s2data/clean.py"]',
    'CODE = ["training/trainer.py", "s2/nets.py", "s2/guesser.py", "s2/features.py", "data/dataset.py", "s2/targets.py",\n        "s1/sense.py", "s0/worlds.py", "data/pack.py", "data/split.py", "data/clean.py"]')
sub("deep/training/trainer.py", "        p = HERE / f\n", "        p = HERE.parent / f\n")
# 4. experiments: train as a module
sub("deep/training/experiments.py", 'subprocess.run([sys.executable, str(HERE / "train.py"), ', 'subprocess.run([sys.executable, "-m", "deep.training.train", ')
# 5. trainer spec for the GPU worker
sub("deep/training/job/gpu_worker.py", '"trainer:train_run"', '"deep.training.trainer:train_run"')
sub("tests/training/test_s2job.py", 'trainer="test_s2job:fake_trainer", loader="test_s2job:fake_loader"',
    'trainer="tests.training.test_s2job:fake_trainer", loader="tests.training.test_s2job:fake_loader"')
sub("tests/training/test_s2job.py", "PIPE = Path(__file__).resolve().parents[1]\n", "PIPE = Path(__file__).resolve().parents[2]      # the repo root\n")
# 6. run_tests: suites by package path
sub("tests/run_tests.py", "            m = __import__(mod)\n", "            m = importlib.import_module(SUITE_PKG[mod] + \".\" + mod)\n")
sub("tests/run_tests.py", "import json\n", "import importlib\nimport json\n")
sub("tests/run_tests.py", 'SUITES = ("test_compare"', 'SUITE_PKG = {"test_compare": "tests.s2", "test_dataset_p1": "tests.data", "test_guesser_p1": "tests.s2",\n             "test_train_p1": "tests.training", "test_mutations": "tests", "test_fix_p1": "tests"}\nSUITES = ("test_compare"')
# 7. mutation tests: find the module file through the package
sub("tests/test_mutations.py", "PIPE = HERE.parent\n", 'MODULE = {"sense": "deep.s1.sense", "dataset": "deep.data.dataset", "train": "deep.training.train"}\n')
sub("tests/test_mutations.py", '    path = PIPE / f"{mod}.py"\n', '    path = Path(importlib.util.find_spec(MODULE[mod]).origin)\n')
sub("tests/test_mutations.py", "from pathlib import Path\n", "import importlib.util\nfrom pathlib import Path\n")
# 8. collect.py: drivers on its own folder only
sub("deep/data/collect.py", "HERE = Path(__file__).resolve().parent\nsys.path.insert(0, str(HERE))\n", "HERE = Path(__file__).resolve().parent\n")
print("ok")
