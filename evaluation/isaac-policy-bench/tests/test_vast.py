"""Vast scripts: no network and no real keys. Checks that renting requires an explicit y, shows the price first, never
echoes secrets, and refuses when the price is unknown."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vast"))
import offers  # noqa: E402

OFFERS = [{"id": 111, "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.42, "disk_space": 200.0, "inet_down": 900.0,
           "inet_up": 500.0, "reliability2": 0.99, "driver_version": "570.1", "cuda_max_good": 12.8, "geolocation": "US",
           "storage_cost": 0.1},
          {"id": 222, "gpu_name": "RTX 4090", "num_gpus": 1, "disk_space": 100.0, "inet_down": 100.0}]       # no price


def sandbox(tmp_path):
    d = tmp_path / "proj"
    shutil.copytree(ROOT / "vast", d / "vast", ignore=shutil.ignore_patterns(".offers.json"))
    (d / "vast" / ".offers.json").write_text(json.dumps(OFFERS))
    return d


def run(d, script, args, stdin, env_extra):
    env = {"PATH": "/usr/bin:/bin", "PYTHON": sys.executable, **env_extra}
    return subprocess.run(["bash", str(d / "vast" / script), *args], input=stdin, capture_output=True, text=True, env=env)


def test_offer_lookup_and_table():
    assert offers.lookup(OFFERS, 111)["dph"] == 0.42
    assert offers.lookup(OFFERS, 222) is None                  # no price -> refuse
    assert offers.lookup(OFFERS, 999) is None
    t = offers.table(OFFERS)
    assert "0.420" in t and "n/a" in t


def test_rent_shows_price_and_aborts_without_y(tmp_path):
    d = sandbox(tmp_path)
    r = run(d, "rent.sh", ["111", "2"], "n\n", {"VAST_API_KEY": "SECRET_VAST_VALUE", "NGC_API_KEY": "SECRET_NGC_VALUE"})
    assert "0.42" in r.stdout and "per hour" in r.stdout.lower() and "destroy" in r.stdout.lower()
    assert "aborted, nothing rented" in r.stdout and r.returncode != 0
    assert "SECRET_VAST_VALUE" not in r.stdout + r.stderr and "SECRET_NGC_VALUE" not in r.stdout + r.stderr


def test_rent_requires_keys_and_refuses_unpriced_offer(tmp_path):
    d = sandbox(tmp_path)
    r = run(d, "rent.sh", ["111"], "y\n", {})
    assert r.returncode != 0 and "VAST_API_KEY" in r.stderr
    r = run(d, "rent.sh", ["222"], "y\n", {"VAST_API_KEY": "x", "NGC_API_KEY": "y"})
    assert r.returncode != 0 and "no price" in r.stderr


def test_destroy_requires_typing_the_id(tmp_path):
    d = sandbox(tmp_path)
    r = run(d, "destroy.sh", [], "wrong\n", {"VAST_API_KEY": "x", "INSTANCE_ID": "42"})
    assert "nothing destroyed" in r.stdout and r.returncode != 0


def test_readme_puts_destroy_first():
    first = (ROOT / "README.md").read_text().lstrip().splitlines()
    head = "\n".join(first[:12]).lower()
    assert "destroy" in head
