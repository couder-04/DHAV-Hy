#!/usr/bin/env python3
"""Provider pools: which ones this machine can use, how much each has served
today, and whether their models answer.

    scripts/pools.py                    # status table (also: ccr pools)
    scripts/pools.py --probe            # one tool call per configured model, per usable pool
    scripts/pools.py --probe notrain    # same, through the notrain gateway
    scripts/pools.py --key-names public # env var names a profile may use (for the scripts)

A pool is one provider quota; see litellm/pools.json. Standard library only.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF_DIR = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"),
                        "claude-supervisor-router")
ENV_FILE = os.path.join(CONF_DIR, "gateway.env")
STATE_FILE = os.path.join(CONF_DIR, "state", "pools.json")
PORTS = {"public": 4000, "notrain": 4001}
# How the harness addresses one pool's model directly (the wildcard routes in the configs).
WILDCARD = {"kilo": "kilo/", "ovh": "ovh/", "zai": "zai/"}


def load_pools():
    with open(os.path.join(REPO, "litellm", "pools.json")) as handle:
        return json.load(handle)["pools"]


def deployments(profile):
    """[(tier, model, pool, order)] for every model_list entry of a profile's config.
    Read as text so no YAML library is needed."""
    text = open(os.path.join(REPO, "litellm", "config.%s.yaml" % profile)).read()
    text = "\n".join(line.split(" #", 1)[0] for line in text.splitlines() if not line.lstrip().startswith("#"))
    section = text.split("model_list:", 1)[1].split("\nrouter_settings:", 1)[0]
    rows = []
    for block in re.split(r"\n  - model_name:", section)[1:]:
        tier = block.splitlines()[0].strip().strip("\"'")
        model = re.search(r"^\s+model:\s*(\S+)", block, re.M)
        pool = re.search(r"^\s+pool:\s*(\S+)", block, re.M)
        order = re.search(r"^\s+order:\s*(\d+)", block, re.M)
        rows.append((tier, model.group(1).strip("\"'") if model else None,
                     pool.group(1) if pool else None, int(order.group(1)) if order else None))
    return rows


def profile_pools(profile, pools):
    used = {pool for _, _, pool, _ in deployments(profile)}
    return [name for name in pools if name in used]


def key_names(profile, pools):
    names = []
    for name in profile_pools(profile, pools):
        spec = pools[name]
        for var in ([spec["key"]] if spec.get("key") else []) + list(spec.get("also", [])):
            if var not in names:
                names.append(var)
    return names


def keys_present():
    present = set()
    try:
        for line in open(ENV_FILE):
            match = re.match(r"^([A-Z0-9_]+)=(.+)$", line.strip())
            if match:
                present.add(match.group(1))
    except OSError:
        pass
    return present


def pool_ready(spec, present):
    return all(var in present for var in ([spec["key"]] if spec.get("key") else []) + list(spec.get("also", [])))


def status():
    pools = load_pools()
    present = keys_present()
    try:
        state = json.load(open(STATE_FILE))
    except (OSError, ValueError):
        state = {}
    now = time.time()
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    notrain = set(profile_pools("notrain", pools))
    print("%-11s %-15s %-12s %-16s %s" % ("pool", "profiles", "key", "served today", "state"))
    ready = 0
    for name in profile_pools("public", pools):
        spec = pools[name]
        if not spec.get("key"):
            key = "not needed"
        elif pool_ready(spec, present):
            key = "set"
        else:
            key = "MISSING"
        ready += key != "MISSING"
        usage = (state.get("usage") or {}).get(name) or {}
        served = usage.get("requests", 0) if usage.get("day") == today else 0
        cap = spec.get("per_day") or (spec.get("per_hour") and "%d/hour" % spec["per_hour"]) or (
            spec.get("tokens_per_day") and "%dK tok" % (spec["tokens_per_day"] // 1000))
        served_text = "%d%s" % (served, " of %s" % cap if cap else "")
        block = (state.get("blocks") or {}).get(name)
        if key == "MISSING":
            text = "unused. Key: %s" % spec.get("signup")
        elif block and block["until"] > now:
            text = "%s, until %s" % (block["reason"], datetime.datetime.fromtimestamp(block["until"]).strftime("%H:%M"))
        else:
            text = "ok"
        print("%-11s %-15s %-12s %-16s %s" % (
            name, "public+notrain" if name in notrain else "public", key, served_text, text))
    print("\n%d of %d pools usable on this machine. Keys go in %s" % (ready, len(profile_pools("public", pools)), ENV_FILE))
    print("Add a key, restart the gateway (ccr down && ccr up), then check it: ccr pools --probe")


def harness_name(model, pool):
    """The name that reaches exactly this model through the gateway's wildcard routes."""
    if pool in WILDCARD:
        return WILDCARD[pool] + model.split("/", 1)[1]
    return model


def probe(profile):
    pools = load_pools()
    present = keys_present()
    seen, targets, skipped = set(), [], []
    for tier, model, pool, order in deployments(profile):
        if order is None or (model, pool) in seen:
            continue
        seen.add((model, pool))
        if pool_ready(pools[pool], present):
            targets.append(harness_name(model, pool))
        elif pool not in skipped:
            skipped.append(pool)
    if skipped:
        print("No key, not probed: %s" % ", ".join(skipped))
    print("Probing %d models through the %s gateway (2 requests each)...\n" % (len(targets), profile))
    command = [sys.executable, os.path.join(REPO, "harness", "qualify.py"),
               "--base-url", "http://127.0.0.1:%d" % PORTS[profile],
               "--checks", "tool_roundtrip", "--no-save", "--models"] + targets
    return subprocess.call(command)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key-names", metavar="PROFILE", choices=sorted(PORTS))
    parser.add_argument("--probe", nargs="?", const="public", choices=sorted(PORTS), metavar="PROFILE")
    args = parser.parse_args()
    if args.key_names:
        print(" ".join(key_names(args.key_names, load_pools())))
    elif args.probe:
        sys.exit(probe(args.probe))
    else:
        status()


if __name__ == "__main__":
    main()
