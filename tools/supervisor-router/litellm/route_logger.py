"""LiteLLM callback: one JSON line per request saying which real model served it.

The gateway's own log shows only the tier name Claude Code asked for. This
records the deployment behind it, so a tier whose answers go bad (tool calls
written as text, garbled output) can be traced to one model, and so you can
see which models use up the daily quota.

Written to ~/.config/claude-supervisor-router/logs/routes.jsonl. Summarise
with scripts/route-stats.py. Loaded from config.*.yaml under
litellm_settings.callbacks. Never raises: logging must not break a request.
"""
import datetime
import json
import os

from litellm.integrations.custom_logger import CustomLogger

LOG = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "claude-supervisor-router", "logs", "routes.jsonl")


class RouteLogger(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write(kwargs, "ok", start_time, end_time, None)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        error = kwargs.get("exception")
        self._write(kwargs, "fail", start_time, end_time, error)

    def _write(self, kwargs, status, start_time, end_time, error):
        try:
            params = kwargs.get("litellm_params") or {}
            meta = params.get("metadata") or {}
            usage = {}
            standard = kwargs.get("standard_logging_object") or {}
            if standard:
                usage = {"in": standard.get("prompt_tokens"), "out": standard.get("completion_tokens")}
            row = {
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "tier": meta.get("model_group") or standard.get("model_group"),
                "model": kwargs.get("model") or standard.get("model"),
                "api_base": params.get("api_base"),
                "pool": (params.get("model_info") or meta.get("model_info") or {}).get("pool"),
                "status": status,
                "seconds": round((end_time - start_time).total_seconds(), 1) if start_time and end_time else None,
                "tokens": usage or None,
            }
            if error is not None:
                row["error"] = ("%s: %s" % (type(error).__name__, error))[:300]
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            with open(LOG, "a") as handle:
                handle.write(json.dumps(row) + "\n")
        except Exception:
            pass


route_logger = RouteLogger()
