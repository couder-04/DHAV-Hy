"""LiteLLM callback: keep requests away from provider pools that cannot serve.

A pool is one provider quota (see pools.json). Every tier lists deployments
from several pools, in `order`. LiteLLM already moves to the next order when
a deployment fails; this guard stops it from asking a pool that is known to
be unusable, so a spent quota costs one failed request instead of one per
call:

  - the pool's key is not in the gateway's environment      -> never used
  - the provider said the daily or hourly quota is spent    -> skipped until it resets
  - the key was rejected (401)                              -> skipped for an hour
  - the model does not exist there (404)                    -> that deployment skipped
  - a plain 429                                             -> rested briefly
  - our own count reached the pool's published cap          -> used only as a last resort

Decisions are kept in ~/.config/claude-supervisor-router/state/pools.json so
they survive a gateway restart, and `ccr pools` reads the same file.

PoolState has no LiteLLM dependency and is covered by tests/test_pool_guard.py.
Never raises into a request: on any internal error the deployments pass through.
"""
import datetime
import json
import os
import re
import time

try:  # the tests import this file without LiteLLM installed
    from litellm.integrations.custom_logger import CustomLogger
except Exception:  # pragma: no cover
    CustomLogger = object

HERE = os.path.dirname(os.path.abspath(__file__))
POOLS_FILE = os.path.join(HERE, "pools.json")
STATE_FILE = os.path.join(
    os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"),
    "claude-supervisor-router", "state", "pools.json",
)

# A 429 whose text says the long window is spent, not the per-minute one.
LONG_WINDOW = re.compile(r"per[\s_-]?day|daily|\bTPD\b|\bRPD\b|per[\s_-]?hour|hourly|per[\s_-]?month|monthly", re.I)
# How to recognise a pool when a log event carries no model_info.
PREFIXES = (
    ("openrouter/", "openrouter"), ("gemini/", "gemini"), ("mistral/", "mistral"),
    ("nvidia_nim/", "nvidia"), ("cerebras/", "cerebras"), ("cloudflare/", "cloudflare"),
)
HOSTS = (("api.kilo.ai", "kilo"), ("cloud.ovh.net", "ovh"), ("api.z.ai", "zai"))

REST_SECONDS = 30          # plain 429
KEY_REJECTED_SECONDS = 3600
MISSING_MODEL_SECONDS = 6 * 3600
HOURLY_BLOCK_SECONDS = 20 * 60


def load_pools(path=POOLS_FILE):
    with open(path) as handle:
        return json.load(handle)["pools"]


def pool_of(model_info=None, model=None, api_base=None):
    """Name of the pool a deployment belongs to, or None."""
    if model_info and model_info.get("pool"):
        return model_info["pool"]
    for host, name in HOSTS:
        if api_base and host in api_base:
            return name
    for prefix, name in PREFIXES:
        if model and model.startswith(prefix):
            return name
    return None


def next_utc_midnight(now):
    day = datetime.datetime.fromtimestamp(now, datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return (day + datetime.timedelta(days=1)).timestamp()


class PoolState:
    def __init__(self, pools, path=None, env=None, clock=time.time):
        self.pools = pools
        self.path = path
        self.env = os.environ if env is None else env
        self.clock = clock
        self.blocks = {}   # "pool" or "d:<deployment id>" -> {"until", "reason", "hard"}
        self.usage = {}    # pool -> {"day", "requests", "tokens", "hour", "hour_requests"}
        self._load()

    # ---- persistence ----
    def _load(self):
        if not self.path:
            return
        try:
            with open(self.path) as handle:
                data = json.load(handle)
            self.blocks = data.get("blocks", {})
            self.usage = data.get("usage", {})
        except (OSError, ValueError):
            pass

    def _save(self):
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            temp = "%s.%d.tmp" % (self.path, os.getpid())
            with open(temp, "w") as handle:
                json.dump({"blocks": self.blocks, "usage": self.usage}, handle)
            os.replace(temp, self.path)
        except OSError:
            pass

    # ---- facts ----
    def has_key(self, pool):
        spec = self.pools.get(pool)
        if spec is None:
            return True
        names = ([spec["key"]] if spec.get("key") else []) + list(spec.get("also", []))
        return all(self.env.get(name) for name in names)

    def _windows(self, pool):
        now = datetime.datetime.fromtimestamp(self.clock(), datetime.timezone.utc)
        day, hour = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%dT%H")
        row = self.usage.setdefault(pool, {})
        if row.get("day") != day:
            row.update({"day": day, "requests": 0, "tokens": 0})
        if row.get("hour") != hour:
            row.update({"hour": hour, "hour_requests": 0})
        return row

    def over_cap(self, pool):
        spec = self.pools.get(pool) or {}
        row = self._windows(pool)
        return (
            ("per_day" in spec and row["requests"] >= spec["per_day"])
            or ("per_hour" in spec and row["hour_requests"] >= spec["per_hour"])
            or ("tokens_per_day" in spec and row["tokens"] >= spec["tokens_per_day"])
        )

    def block(self, key):
        """The active block on a pool name or 'd:<id>', or None."""
        entry = self.blocks.get(key)
        if entry and entry["until"] > self.clock():
            return entry
        if entry:
            del self.blocks[key]
        return None

    def _set_block(self, key, seconds_or_until, reason, hard, absolute=False):
        until = seconds_or_until if absolute else self.clock() + seconds_or_until
        self.blocks[key] = {"until": until, "reason": reason, "hard": hard}

    # ---- events ----
    def record_success(self, pool, tokens=0):
        if not pool:
            return
        row = self._windows(pool)
        row["requests"] += 1
        row["hour_requests"] += 1
        row["tokens"] += tokens or 0
        self._save()

    def record_failure(self, pool, deployment_id=None, status=None, message=""):
        """Decide what a failed request says about the pool. Returns the action taken."""
        message = message or ""
        action = None
        if status == 401 or "AuthenticationError" in message:
            if pool:
                self._set_block(pool, KEY_REJECTED_SECONDS, "key rejected by the provider", True)
                action = "pool blocked: key rejected"
        elif status == 404 or "NotFoundError" in message:
            if deployment_id:
                self._set_block("d:%s" % deployment_id, MISSING_MODEL_SECONDS, "model not found at the provider", True)
                action = "deployment blocked: model not found"
        elif status == 429 or "RateLimitError" in message:
            if not pool:
                return None
            spec = self.pools.get(pool) or {}
            if LONG_WINDOW.search(message):
                if re.search(r"hour", message, re.I) or ("per_hour" in spec and "per_day" not in spec):
                    self._set_block(pool, HOURLY_BLOCK_SECONDS, "hourly quota spent", True)
                else:
                    self._set_block(pool, next_utc_midnight(self.clock()), "daily quota spent", True, absolute=True)
                action = "pool blocked: quota spent"
            elif re.search(r"upstream", message, re.I):
                # An aggregator saying one model's own provider is busy. The
                # rest of the pool is fine; LiteLLM's cooldown rests the model.
                return None
            else:
                self._set_block(pool, REST_SECONDS, "rate limited", False)
                action = "pool rested"
        if action:
            self._save()
        return action

    # ---- the decision ----
    def verdict(self, deployment):
        """'ok', 'soft' (use only if nothing better) or 'hard' (never), with a reason."""
        params = deployment.get("litellm_params") or {}
        info = deployment.get("model_info") or {}
        pool = pool_of(info, params.get("model"), params.get("api_base"))
        if pool and not self.has_key(pool):
            return "hard", "no key for %s" % pool
        entry = self.block("d:%s" % info.get("id")) if info.get("id") else None
        entry = entry or (self.block(pool) if pool else None)
        if entry:
            return ("hard" if entry["hard"] else "soft"), entry["reason"]
        if pool and self.over_cap(pool):
            return "soft", "%s reached its published cap" % pool
        return "ok", ""

    def filter(self, deployments):
        verdicts = [(d, self.verdict(d)[0]) for d in deployments]
        usable = [d for d, v in verdicts if v == "ok"]
        if usable:
            return usable
        # Nothing clean: a rested pool or one past our own estimate may still answer.
        return [d for d, v in verdicts if v == "soft"]


class PoolGuard(CustomLogger):
    def __init__(self):
        try:
            self.state = PoolState(load_pools(), STATE_FILE)
        except Exception:
            self.state = None

    async def async_filter_deployments(self, model, healthy_deployments, messages, request_kwargs=None, parent_otel_span=None):
        if self.state is None:
            return healthy_deployments
        try:
            return self.state.filter(healthy_deployments)
        except Exception:
            return healthy_deployments

    @staticmethod
    def _identify(kwargs):
        params = kwargs.get("litellm_params") or {}
        info = params.get("model_info") or (params.get("metadata") or {}).get("model_info") or {}
        return pool_of(info, kwargs.get("model"), params.get("api_base")), info.get("id")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        if self.state is None:
            return
        try:
            pool, _ = self._identify(kwargs)
            standard = kwargs.get("standard_logging_object") or {}
            tokens = (standard.get("prompt_tokens") or 0) + (standard.get("completion_tokens") or 0)
            self.state.record_success(pool, tokens)
        except Exception:
            pass

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        if self.state is None:
            return
        try:
            pool, deployment_id = self._identify(kwargs)
            error = kwargs.get("exception")
            status = getattr(error, "status_code", None)
            self.state.record_failure(pool, deployment_id, status, "%s: %s" % (type(error).__name__, error))
        except Exception:
            pass


pool_guard = PoolGuard()
