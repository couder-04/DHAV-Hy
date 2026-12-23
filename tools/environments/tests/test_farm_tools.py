"""Adding environments and scoring, checking them, locking releases and re-scoring old runs."""
import json

import pytest
import yaml

from envsuite import farm_tools as T
from envsuite import farms as F

SCORING = "# s\n\n```formula\nscore = mean(scenario_scores())\n```\n"


@pytest.fixture
def root(tmp_path):
    f = tmp_path / "farm_x"
    (f / "environments" / "dash_standing").mkdir(parents=True)
    (f / "environments" / "dash_standing" / "env.yaml").write_text("uses: dash_standing\n")
    (f / "scoring").mkdir()
    (f / "scoring" / "scoring_v1.md").write_text(SCORING)
    (f / "farm.yaml").write_text("name: farm_x\nsuite: v1.2.2\nrelease: 0\nscoring: scoring_v1.md\n")
    return tmp_path


def problems(root):
    return [p.problem for p in T.check("farm_x", root=root)]


def test_new_env_creates_a_valid_folder_with_no_code_change(root):
    path = T.new_env("farm_x", "my_course", root=root)
    assert path.name == "env.yaml" and problems(root) == []
    assert "my_course" in F.load_farm("farm_x", root=root).envs


def test_new_env_refuses_a_duplicate_or_a_bad_name(root):
    with pytest.raises(ValueError, match="already"):
        T.new_env("farm_x", "dash_standing", root=root)
    with pytest.raises(ValueError, match="name"):
        T.new_env("farm_x", "../escape", root=root)


def test_new_scoring_copies_the_latest_to_the_next_version(root):
    assert T.new_scoring("farm_x", root=root).name == "scoring_v2.md"
    assert (root / "farm_x" / "scoring" / "scoring_v2.md").read_text() == SCORING
    assert F.load_farm("farm_x", root=root).scoring_path.name == "scoring_v1.md"    # active only after a release


def test_check_names_a_typo_in_an_env_file(root):
    (root / "farm_x" / "environments" / "dash_standing" / "env.yaml").write_text("course: {bumpz_m: 1}\n")
    assert any("dash_standing" in p and "bumpz_m" in p for p in problems(root))


def test_check_catches_a_broken_formula(root):
    (root / "farm_x" / "scoring" / "scoring_v1.md").write_text("```formula\nscore = open('x')\n```\n")
    assert any("scoring_v1.md" in p for p in problems(root))


def test_release_locks_digests_and_scoring(root):
    assert T.release("farm_x", root=root) == 1
    rel = yaml.safe_load((root / "farm_x" / "releases" / "1.yaml").read_text())
    assert rel["release"] == 1 and "dash_standing" in rel["digests"] and rel["scoring"] == "scoring_v1.md"
    assert F.load_farm("farm_x", root=root).release == 1


def test_a_second_release_needs_a_change(root):
    T.release("farm_x", root=root)
    with pytest.raises(ValueError, match="nothing changed"):
        T.release("farm_x", root=root)


def test_a_new_scoring_file_becomes_active_at_the_next_release(root):
    T.release("farm_x", root=root)
    T.new_scoring("farm_x", root=root)
    assert T.release("farm_x", root=root) == 2
    assert F.load_farm("farm_x", root=root).scoring_path.name == "scoring_v2.md"


def test_a_release_with_problems_is_refused(root):
    (root / "farm_x" / "scoring" / "scoring_v1.md").write_text("no block")
    with pytest.raises(ValueError, match="scoring_v1.md"):
        T.release("farm_x", root=root)


def test_check_catches_a_hand_edited_release(root):
    T.release("farm_x", root=root)
    path = root / "farm_x" / "releases" / "1.yaml"
    path.write_text(path.read_text().replace("scoring_v1.md", "scoring_v9.md"))
    assert any("edited" in p for p in problems(root))


def test_check_catches_a_released_scoring_file_being_edited(root):
    T.release("farm_x", root=root)
    (root / "farm_x" / "scoring" / "scoring_v1.md").write_text(SCORING + "\nmore words\n")
    assert any("scoring_v1.md" in p and "released" in p for p in problems(root))


def test_rescore_fills_scores_and_marks_what_needs_a_rerun(root, tmp_path):
    (root / "farm_x" / "scoring" / "scoring_v1.md").write_text('```formula\nscore = metric("a.score") + 1\n```\n')
    runs = tmp_path / "runs"
    (runs / "good").mkdir(parents=True)
    (runs / "old").mkdir()
    (runs / "good" / "results.json").write_text(json.dumps({"scenarios": {"a": {"score": 4.0}}}))
    (runs / "old" / "results.json").write_text(json.dumps({"scenarios": {}}))
    T.release("farm_x", root=root)
    got = {r["run"]: r for r in T.rescore("farm_x", runs, root=root)}
    assert got["good"]["score"] == 5.0 and got["old"]["score"] is None and got["old"]["needs_rerun"] == ["a.score"]
    saved = json.loads((runs / "good" / "farm_x@1.json").read_text())
    assert saved["score"] == 5.0 and saved["scoring"] == "scoring_v1.md"


def test_shipped_farms_are_clean_and_released():
    for name in F.list_farms():
        assert [p.problem for p in T.check(name)] == [], name
        assert F.load_farm(name).release == T._releases(F.ROOT / name)[-1]      # the farm.yaml points at its newest release


def test_an_unknown_farm_creates_nothing_and_lists_the_real_ones(root):
    with pytest.raises(ValueError, match="unknown farm 'farm_typo'.*farm_x"):
        T.new_env("farm_typo", "a_course", root=root)
    with pytest.raises(ValueError, match="unknown farm"):
        T.new_scoring("farm_typo", root=root)
    assert not (root / "farm_typo").exists()


def test_rescore_of_a_missing_or_empty_folder_says_so(root, tmp_path):
    with pytest.raises(ValueError, match="no such folder"):
        T.rescore("farm_x", tmp_path / "nowhere", root=root)
    (tmp_path / "empty").mkdir()
    assert T.rescore("farm_x", tmp_path / "empty", root=root) == []
