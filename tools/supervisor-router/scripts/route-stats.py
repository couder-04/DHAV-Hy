#!/usr/bin/env python3
"""Summarise logs/routes.jsonl: requests per pool, per tier and real model,
failures, and the most common failure reasons.

    scripts/route-stats.py            # since the last quota reset (00:00 UTC)
    scripts/route-stats.py --all      # everything logged
    scripts/route-stats.py --since 2026-11-10T09:00
"""
import argparse
import collections
import datetime
import json
import os
import re

LOG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "claude-supervisor-router", "logs", "routes.jsonl")


def reason(error):
    if not error:
        return "?"
    for pattern, label in (
        (r"free-models-per-day|per[\s_-]?day|daily", "daily cap of the pool"),
        (r"per[\s_-]?hour|hourly", "hourly cap of the pool"),
        (r"AuthenticationError|authentication", "key rejected"),
        (r"NotFoundError", "model not found at the provider"),
        (r"No deployments available", "tier in cooldown"),
        (r"rate-limited upstream|temporarily rate-limited", "upstream provider rate limit"),
        (r"RateLimitError", "rate limit (other)"),
        (r"Timeout", "timeout"),
        (r"ContextWindow|context length", "context too long"),
    ):
        if re.search(pattern, error, re.I):
            return label
    return error.split(":")[0][:40]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--since", help="ISO time, e.g. 2026-11-10T09:00")
    args = parser.parse_args()
    # Default window: since the last quota reset (00:00 UTC), in local time
    # like the log.
    reset = datetime.datetime.now(datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    since = None if args.all else (args.since or reset.astimezone().strftime("%Y-%m-%dT%H:%M:%S"))

    rows = []
    try:
        with open(LOG) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if since and row.get("ts", "") < since:
                    continue
                rows.append(row)
    except OSError:
        raise SystemExit("route-stats: no %s yet (is the gateway running with route_logger?)" % LOG)

    table = collections.defaultdict(lambda: [0, 0, 0.0])
    by_pool = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    for row in rows:
        key = (row.get("tier") or "?", "%s: %s" % (row.get("pool") or "-", row.get("model") or "?"))
        by_pool[row.get("pool") or "-"][0 if row.get("status") == "ok" else 1] += 1
        entry = table[key]
        if row.get("status") == "ok":
            entry[0] += 1
            entry[2] += row.get("seconds") or 0
        else:
            entry[1] += 1
            reasons[(key[1], reason(row.get("error")))] += 1

    print("%-12s %6s %6s" % ("pool", "ok", "fail"))
    for pool, (ok, fail) in sorted(by_pool.items(), key=lambda item: -item[1][0]):
        print("%-12s %6d %6d" % (pool, ok, fail))
    print()
    print("%-9s %-45s %6s %6s %8s" % ("tier", "pool: model", "ok", "fail", "avg s"))
    for (tier, model), (ok, fail, secs) in sorted(table.items()):
        print("%-9s %-45s %6d %6d %8s" % (tier, model[:45], ok, fail, "%.1f" % (secs / ok) if ok else "-"))
    if reasons:
        print("\nfailures")
        for (model, why), count in reasons.most_common(10):
            print("  %4d  %-45s %s" % (count, model[:45], why))
    print("\n%d requests%s" % (len(rows), "" if not since else " since %s" % since))


if __name__ == "__main__":
    main()
