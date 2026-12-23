"""Tests for litellm/pool_guard.py and for the shape of the gateway configs.

    python3 -m unittest discover -s tests
"""
import datetime
import json
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "litellm"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import pool_guard  # noqa: E402
import pools as pools_tool  # noqa: E402

POOLS = {
    "alpha": {"key": "ALPHA_KEY", "per_day": 3},
    "beta": {"key": None, "per_hour": 2},
    "gamma": {"key": "GAMMA_KEY", "also": ["GAMMA_ACCOUNT"], "tokens_per_day": 100},
}
NOON = datetime.datetime(2026, 11, 12, 12, 0, tzinfo=datetime.timezone.utc).timestamp()


def dep(pool, ident, order=1):
    return {"litellm_params": {"model": "x/%s" % ident, "order": order}, "model_info": {"id": ident, "pool": pool}}


class Clock:
    def __init__(self, now=NOON):
        self.now = now

    def __call__(self):
        return self.now


def state(env=None, path=None, clock=None):
    env = {"ALPHA_KEY": "k", "GAMMA_KEY": "k", "GAMMA_ACCOUNT": "a"} if env is None else env
    return pool_guard.PoolState(POOLS, path, env, clock or Clock())


class KeyTests(unittest.TestCase):
    def test_pool_without_its_key_is_never_used(self):
        s = state(env={})
        self.assertEqual([d["model_info"]["id"] for d in s.filter([dep("alpha", "a1"), dep("beta", "b1")])], ["b1"])

    def test_keyless_pool_needs_nothing(self):
        self.assertTrue(state(env={}).has_key("beta"))

    def test_every_listed_variable_is_required(self):
        self.assertFalse(state(env={"GAMMA_KEY": "k"}).has_key("gamma"))

    def test_unknown_pool_passes_through(self):
        s = state(env={})
        self.assertEqual(len(s.filter([dep("mystery", "m1"), {"litellm_params": {"model": "plain"}}])), 2)


class FailureTests(unittest.TestCase):
    def test_daily_quota_blocks_until_utc_midnight(self):
        clock = Clock()
        s = state(clock=clock)
        s.record_failure("alpha", "a1", 429, "RateLimitError: Rate limit exceeded: free-models-per-day")
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "hard")
        self.assertEqual(s.filter([dep("alpha", "a1"), dep("beta", "b1")]), [dep("beta", "b1")])
        clock.now = NOON + 11 * 3600 + 3540      # 23:59 UTC
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "hard")
        clock.now = NOON + 12 * 3600 + 60        # 00:01 UTC next day
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "ok")

    def test_hourly_quota_blocks_for_twenty_minutes(self):
        clock = Clock()
        s = state(clock=clock)
        s.record_failure("beta", "b1", 429, "RateLimitError: 200 requests per hour exceeded")
        self.assertEqual(s.verdict(dep("beta", "b1"))[0], "hard")
        clock.now += 21 * 60
        self.assertEqual(s.verdict(dep("beta", "b1"))[0], "ok")

    def test_plain_429_rests_the_pool_but_it_stays_a_last_resort(self):
        clock = Clock()
        s = state(clock=clock)
        s.record_failure("alpha", "a1", 429, "RateLimitError: slow down")
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "soft")
        # with an alternative, the rested pool is skipped
        self.assertEqual(s.filter([dep("alpha", "a1"), dep("beta", "b1")]), [dep("beta", "b1")])
        # alone, it is still offered rather than failing the request outright
        self.assertEqual(s.filter([dep("alpha", "a1")]), [dep("alpha", "a1")])
        clock.now += pool_guard.REST_SECONDS + 1
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "ok")

    def test_upstream_429_on_one_model_does_not_rest_the_pool(self):
        s = state()
        message = "RateLimitError: google/gemma:free is temporarily rate-limited upstream. Please retry shortly"
        self.assertIsNone(s.record_failure("alpha", "a1", 429, message))
        self.assertEqual(s.verdict(dep("alpha", "a2"))[0], "ok")

    def test_rejected_key_blocks_the_whole_pool(self):
        s = state()
        s.record_failure("alpha", "a1", 401, "AuthenticationError: bad key")
        self.assertEqual(s.verdict(dep("alpha", "a2"))[0], "hard")

    def test_missing_model_blocks_only_that_deployment(self):
        s = state()
        s.record_failure("alpha", "a1", 404, "NotFoundError: no such model")
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "hard")
        self.assertEqual(s.verdict(dep("alpha", "a2"))[0], "ok")

    def test_server_errors_and_timeouts_change_nothing(self):
        s = state()
        self.assertIsNone(s.record_failure("alpha", "a1", 500, "InternalServerError: boom"))
        self.assertIsNone(s.record_failure("alpha", "a1", None, "Timeout: 180s"))
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "ok")

    def test_all_hard_blocked_returns_nothing(self):
        s = state(env={})
        self.assertEqual(s.filter([dep("alpha", "a1"), dep("gamma", "g1")]), [])


class CapTests(unittest.TestCase):
    def test_request_cap_makes_a_pool_last_resort(self):
        s = state()
        for _ in range(3):
            s.record_success("alpha")
        self.assertEqual(s.verdict(dep("alpha", "a1"))[0], "soft")
        self.assertEqual(s.filter([dep("alpha", "a1"), dep("beta", "b1")]), [dep("beta", "b1")])

    def test_token_cap(self):
        s = state()
        s.record_success("gamma", tokens=60)
        self.assertEqual(s.verdict(dep("gamma", "g1"))[0], "ok")
        s.record_success("gamma", tokens=60)
        self.assertEqual(s.verdict(dep("gamma", "g1"))[0], "soft")

    def test_hourly_count_resets_with_the_hour_and_daily_with_the_day(self):
        clock = Clock()
        s = state(clock=clock)
        s.record_success("beta")
        s.record_success("beta")
        self.assertTrue(s.over_cap("beta"))
        clock.now += 3600
        self.assertFalse(s.over_cap("beta"))
        for _ in range(3):
            s.record_success("alpha")
        clock.now += 24 * 3600
        self.assertFalse(s.over_cap("alpha"))


class PersistenceTests(unittest.TestCase):
    def test_blocks_and_counts_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "state", "pools.json")
            first = state(path=path)
            first.record_success("alpha")
            first.record_failure("alpha", "a1", 429, "RateLimitError: daily limit reached")
            second = state(path=path)
            self.assertEqual(second.verdict(dep("alpha", "a1"))[0], "hard")
            self.assertEqual(second.usage["alpha"]["requests"], 1)

    def test_corrupt_state_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "pools.json")
            with open(path, "w") as handle:
                handle.write("{not json")
            self.assertEqual(state(path=path).verdict(dep("alpha", "a1"))[0], "ok")


class PoolOfTests(unittest.TestCase):
    def test_explicit_pool_wins(self):
        self.assertEqual(pool_guard.pool_of({"pool": "kilo"}, "openrouter/x", None), "kilo")

    def test_host_then_prefix(self):
        self.assertEqual(pool_guard.pool_of({}, "openai/x", "https://api.kilo.ai/api/gateway"), "kilo")
        self.assertEqual(pool_guard.pool_of({}, "openrouter/a/b:free", None), "openrouter")
        self.assertIsNone(pool_guard.pool_of({}, "openai/x", "http://127.0.0.1:9"))


# ---- the shipped configs ----
class ConfigTests(unittest.TestCase):
    TIERS = ("t-fast", "t-code", "t-reason", "t-long")

    def setUp(self):
        self.pools = pool_guard.load_pools()

    def check(self, config):
        rows = pools_tool.deployments(config)
        self.assertTrue(rows)
        for tier, model, pool, order in rows:
            self.assertIn(pool, self.pools, "%s: %s has no known pool" % (config, model))
        for tier in self.TIERS:
            mine = [r for r in rows if r[0] == tier]
            self.assertTrue(mine, "%s has no %s deployments" % (config, tier))
            orders = [r[3] for r in mine]
            self.assertEqual(sorted(orders), list(range(1, len(mine) + 1)),
                             "%s: %s orders must run 1..n without gaps or repeats" % (config, tier))
        return rows

    def test_public_config(self):
        rows = self.check("public")
        for tier in self.TIERS:
            pools = {r[2] for r in rows if r[0] == tier}
            self.assertGreaterEqual(len(pools), 2, "%s must span more than one pool" % tier)
            keyless = [r for r in rows if r[0] == tier and self.pools[r[2]]["key"] is None]
            self.assertTrue(keyless, "%s needs a pool that works with no key" % tier)

    def test_notrain_config_uses_only_no_train_pools(self):
        for tier, model, pool, order in self.check("notrain"):
            self.assertTrue(self.pools[pool].get("no_train"), "%s (%s) is not a no-train pool" % (model, pool))

    def test_local_model_profile_is_gone(self):
        self.assertFalse(os.path.exists(os.path.join(REPO, "litellm", "config.private.yaml")))
        self.assertFalse(os.path.exists(os.path.join(REPO, "litellm", "ollama")))

    def test_pools_file_is_well_formed(self):
        for name, spec in self.pools.items():
            self.assertIn("key", spec, name)
            self.assertIsInstance(spec.get("no_train"), bool, name)
        json.dumps(self.pools)



class SettingsTests(unittest.TestCase):
    def test_both_profiles_refuse_to_run_without_a_sandbox(self):
        # On Linux the sandbox can fail to start (AppArmor). Claude Code would
        # then run commands unsandboxed with only a warning.
        for profile in ("public", "notrain"):
            data = json.load(open(os.path.join(REPO, "claude", "settings.%s.json" % profile)))
            self.assertIs(data["sandbox"].get("enabled"), True, profile)
            self.assertIs(data["sandbox"].get("failIfUnavailable"), True, profile)


class KeyNameTests(unittest.TestCase):
    def test_notrain_gateway_is_given_only_no_train_keys(self):
        pools = pool_guard.load_pools()
        allowed = set()
        for spec in pools.values():
            if spec.get("no_train"):
                allowed.update(([spec["key"]] if spec["key"] else []) + spec.get("also", []))
        names = pools_tool.key_names("notrain", pools)
        self.assertTrue(names)
        self.assertLessEqual(set(names), allowed)

    def test_public_key_names_cover_every_keyed_pool_in_use(self):
        pools = pool_guard.load_pools()
        names = pools_tool.key_names("public", pools)
        for name in pools_tool.profile_pools("public", pools):
            if pools[name]["key"]:
                self.assertIn(pools[name]["key"], names)

    def test_harness_name_reaches_the_wildcard_route(self):
        self.assertEqual(pools_tool.harness_name("openai/cohere/north-mini-code:free", "kilo"), "kilo/cohere/north-mini-code:free")
        self.assertEqual(pools_tool.harness_name("openrouter/a/b:free", "openrouter"), "openrouter/a/b:free")


if __name__ == "__main__":
    unittest.main()
