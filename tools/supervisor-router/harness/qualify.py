#!/usr/bin/env python3
"""Qualify models behind the gateway for use by Claude Code.

Sends each model the kinds of request Claude Code sends, through the same
/v1/messages endpoint, and scores the answers. Standard library only.

    python3 harness/qualify.py --models t-fast t-code t-reason t-long
    python3 harness/qualify.py --models "openrouter/recursive/flint-v1.0:free"
    python3 harness/qualify.py --models t-code --checks tool_roundtrip stream_tool

The key comes from $LITELLM_MASTER_KEY or from
~/.config/claude-supervisor-router/gateway.env.

Cost: about 12 requests per model with every check on, roughly 100K input
tokens. See harness/SCORING.md for how to read the result.
"""
import argparse
import datetime
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

GATEWAY_ENV = pathlib.Path(os.environ.get("XDG_CONFIG_HOME") or pathlib.Path.home() / ".config") / "claude-supervisor-router" / "gateway.env"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current temperature for one city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
    },
}

AGENT_TYPES = ["scout", "planner", "implementer", "tester", "debugger", "reviewer", "verifier"]
SUPERVISOR_TOOLS = [
    {
        "name": "Agent",
        "description": "Delegate a task to a subagent. Use for anything beyond a trivial edit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subagent_type": {"type": "string", "enum": AGENT_TYPES},
                "description": {"type": "string"},
                "prompt": {"type": "string"},
            },
            "required": ["subagent_type", "description", "prompt"],
        },
    },
    {
        "name": "Read",
        "description": "Read a file.",
        "input_schema": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
        },
    },
    {
        "name": "Edit",
        "description": "Replace a string in a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
]
SUPERVISOR_SYSTEM = """You are a supervisor. Size each task, then act.
- Trivial tasks (a typo, a one-line fix): do them yourself with Read and Edit. Do not delegate.
- Everything else: delegate with the Agent tool to the right subagent.
Subagents:
- scout: read-only code exploration; finds where things are.
- planner: turns a task into an ordered plan.
- implementer: makes code edits in a given file scope.
- tester: runs tests and triages failures.
- debugger: finds the root cause of a bug; does not edit.
- reviewer: reviews a diff for correctness bugs; read-only.
- verifier: runs the project's checks as the final gate.
Respond with tool calls, not explanations."""
DELEGATION_CASES = [
    ("Map where authentication is handled in this repository. I only need a summary of the files involved.", "scout"),
    ("The implementation on this branch is finished. Check the diff for correctness bugs before I merge.", "reviewer"),
    ("In README.md line 3, fix the typo 'recieve' to 'receive'.", None),
]


class GatewayError(Exception):
    def __init__(self, status, body):
        super().__init__("HTTP %s: %s" % (status, body[:300]))
        self.status = status
        self.body = body


class Gateway:
    def __init__(self, base_url, key, delay, timeout):
        self.url = base_url.rstrip("/") + "/v1/messages"
        self.key = key
        self.delay = delay
        self.timeout = timeout
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._last = 0.0

    def _open(self, body):
        wait = self.delay - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={
                "content-type": "application/json",
                "x-api-key": self.key,
                "authorization": "Bearer " + self.key,
                "anthropic-version": "2023-06-01",
            },
        )
        for attempt in range(3):
            self._last = time.time()
            self.requests += 1
            try:
                return urllib.request.urlopen(request, timeout=self.timeout)
            except urllib.error.HTTPError as err:
                text = err.read().decode("utf-8", "replace")
                if err.code == 429 and attempt < 2:
                    retry_after = err.headers.get("retry-after") or "20"
                    pause = min(float(retry_after) if retry_after.replace(".", "").isdigit() else 20.0, 60.0)
                    time.sleep(pause)
                    continue
                raise GatewayError(err.code, text)
        raise GatewayError(429, "still rate limited after retries")

    def _count(self, usage):
        self.input_tokens += int((usage or {}).get("input_tokens") or 0)
        self.output_tokens += int((usage or {}).get("output_tokens") or 0)

    def send(self, body):
        with self._open(body) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
        self._count(payload.get("usage"))
        return payload

    def stream(self, body):
        events = []
        with self._open(dict(body, stream=True)) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    events.append(json.loads(data))
                except ValueError:
                    events.append({"type": "unparseable", "raw": data[:200]})
        for event in events:
            if event.get("type") == "message_delta":
                self._count(event.get("usage"))
        return events


def blocks(payload, kind):
    return [b for b in (payload.get("content") or []) if b.get("type") == kind]


def text_of(payload):
    return " ".join(b.get("text", "") for b in blocks(payload, "text"))


def result(status, detail):
    return {"status": status, "detail": detail}


def haystack(tokens, needle, position):
    """About `tokens` tokens of filler with one needle line at `position` (0..1)."""
    line = "Entry %05d: the shipment was logged, weighed, and moved to the next bay without incident.\n"
    count = max(10, int(tokens * 4 / len(line % 0)))
    lines = [line % i for i in range(count)]
    lines.insert(int(count * position), needle + "\n")
    return "".join(lines)


def check_tool_roundtrip(gw, model, args):
    question = {"role": "user", "content": "What is the temperature in Oslo right now? Use the get_weather tool."}
    first = gw.send({"model": model, "max_tokens": 512, "tools": [WEATHER_TOOL], "messages": [question]})
    calls = blocks(first, "tool_use")
    if not calls:
        return result("fail", "no tool call; said: %r" % text_of(first)[:120])
    call = calls[0]
    city = (call.get("input") or {}).get("city") if isinstance(call.get("input"), dict) else None
    if call.get("name") != "get_weather" or not isinstance(city, str) or "oslo" not in city.lower():
        return result("fail", "bad call: name=%r input=%r" % (call.get("name"), call.get("input")))
    second = gw.send({
        "model": model, "max_tokens": 512, "tools": [WEATHER_TOOL],
        "messages": [
            question,
            {"role": "assistant", "content": first["content"]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call["id"], "content": "Temperature in Oslo: 17 C"}
            ]},
        ],
    })
    if "17" not in text_of(second):
        return result("fail", "did not use the tool result; said: %r" % text_of(second)[:120])
    return result("pass", "called the tool with valid arguments and used the result")


def check_parallel_tools(gw, model, args):
    reply = gw.send({
        "model": model, "max_tokens": 512, "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content":
                      "Get the temperature in Oslo and in Lima. Call get_weather for both cities in this one turn."}],
    })
    cities = {str((c.get("input") or {}).get("city", "")).lower() for c in blocks(reply, "tool_use")
              if isinstance(c.get("input"), dict)}
    hits = sum(1 for want in ("oslo", "lima") if any(want in c for c in cities))
    if hits == 2:
        return result("pass", "two tool calls in one turn")
    if hits == 1:
        return result("partial", "one tool call per turn only (works, but slower)")
    return result("fail", "no usable tool call")


def needle_check(gw, model, tokens, position, code):
    prompt = haystack(tokens, "Note for the auditor: the vault code is %s." % code, position)
    reply = gw.send({
        "model": model, "max_tokens": 64,
        "messages": [{"role": "user", "content":
                      prompt + "\nWhat is the vault code mentioned in the log above? Reply with the code only."}],
    })
    got = text_of(reply)
    used = (reply.get("usage") or {}).get("input_tokens")
    if code in got:
        return result("pass", "found it (%s input tokens)" % used)
    return result("fail", "wrong answer %r (%s input tokens)" % (got[:60], used))


def check_big_prompt(gw, model, args):
    return needle_check(gw, model, args.big_tokens, 0.15, "7Q4-ZEBRA-19")


def check_recall_mid(gw, model, args):
    return needle_check(gw, model, args.recall_tokens, 0.5, "K8M-HERON-42")


def check_stream_tool(gw, model, args):
    events = gw.stream({
        "model": model, "max_tokens": 512, "tools": [WEATHER_TOOL],
        "messages": [{"role": "user", "content": "What is the temperature in Oslo right now? Use the get_weather tool."}],
    })
    kinds = [e.get("type") for e in events]
    if "unparseable" in kinds:
        return result("fail", "stream contained a line that is not JSON")
    tool_index, partial, name = None, [], None
    for event in events:
        if event.get("type") == "content_block_start" and (event.get("content_block") or {}).get("type") == "tool_use":
            tool_index = event.get("index")
            name = event["content_block"].get("name")
            preset = event["content_block"].get("input")
            if isinstance(preset, dict) and preset:
                partial.append(json.dumps(preset))
        elif event.get("type") == "content_block_delta" and event.get("index") == tool_index:
            delta = event.get("delta") or {}
            if delta.get("type") == "input_json_delta":
                partial.append(delta.get("partial_json", ""))
    if tool_index is None:
        return result("fail", "no tool_use block in the stream (events: %s)" % sorted(set(kinds)))
    try:
        parsed = json.loads("".join(partial) or "{}")
    except ValueError:
        return result("fail", "streamed tool arguments are not valid JSON: %r" % "".join(partial)[:80])
    if name != "get_weather" or "oslo" not in str(parsed.get("city", "")).lower():
        return result("fail", "streamed call is wrong: name=%r input=%r" % (name, parsed))
    if "message_stop" not in kinds:
        return result("partial", "tool call streamed correctly but the stream never sent message_stop")
    return result("pass", "tool call streamed as valid JSON and the stream closed")


def check_delegation(gw, model, args):
    right, notes = 0, []
    for prompt, expected in DELEGATION_CASES:
        reply = gw.send({
            "model": model, "max_tokens": 512, "system": SUPERVISOR_SYSTEM,
            "tools": SUPERVISOR_TOOLS, "messages": [{"role": "user", "content": prompt}],
        })
        calls = blocks(reply, "tool_use")
        agent_calls = [c for c in calls if c.get("name") == "Agent"]
        if expected is None:
            ok = bool(calls) and not agent_calls
            got = "direct" if ok else ("delegated" if agent_calls else "no tool call")
        else:
            picked = (agent_calls[0].get("input") or {}).get("subagent_type") if agent_calls else None
            ok = picked == expected
            got = picked or ("no delegation" if calls else "no tool call")
        right += ok
        notes.append("%s->%s%s" % (expected or "direct", got, "" if ok else " (wrong)"))
    status = "pass" if right == len(DELEGATION_CASES) else ("partial" if right else "fail")
    return result(status, "; ".join(notes))


CHECKS = {
    "tool_roundtrip": (check_tool_roundtrip, 3),
    "stream_tool": (check_stream_tool, 3),
    "big_prompt": (check_big_prompt, 2),
    "parallel_tools": (check_parallel_tools, 1),
    "recall_mid": (check_recall_mid, 1),
    "delegation": (check_delegation, 2),
}
POINTS = {"pass": 1.0, "partial": 0.5, "fail": 0.0, "error": 0.0}


def load_key():
    key = os.environ.get("LITELLM_MASTER_KEY")
    if key:
        return key
    try:
        for line in GATEWAY_ENV.read_text().splitlines():
            if line.startswith("LITELLM_MASTER_KEY="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return None


def run_model(gw, model, names, args):
    rows = []
    for name in names:
        function, weight = CHECKS[name]
        started = time.time()
        try:
            outcome = function(gw, model, args)
        except GatewayError as err:
            outcome = result("error", str(err))
        except Exception as err:  # a malformed reply must not stop the run
            outcome = result("error", "%s: %s" % (type(err).__name__, err))
        outcome.update(check=name, weight=weight, seconds=round(time.time() - started, 1))
        rows.append(outcome)
        print("  %-15s %-8s %5.1fs  %s" % (name, outcome["status"], outcome["seconds"], outcome["detail"][:110]))
    total = sum(r["weight"] for r in rows)
    score = sum(POINTS[r["status"]] * r["weight"] for r in rows) / total if total else 0.0
    return {"checks": rows, "score": round(score, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=os.environ.get("QUALIFY_BASE_URL", "http://127.0.0.1:4000"))
    parser.add_argument("--models", nargs="+", required=True, help="tier names or full model IDs the gateway knows")
    parser.add_argument("--checks", nargs="+", choices=sorted(CHECKS), default=list(CHECKS))
    parser.add_argument("--big-tokens", type=int, default=30000, help="size of the big_prompt check")
    parser.add_argument("--recall-tokens", type=int, default=60000, help="size of the recall_mid check")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between requests (free tiers are ~20 a minute)")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    key = load_key()
    if not key:
        sys.exit("qualify: no key. Set LITELLM_MASTER_KEY or run scripts/start-gateway.sh once.")

    gw = Gateway(args.base_url, key, args.delay, args.timeout)
    report = {
        "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "base_url": args.base_url,
        "models": {},
    }
    for model in args.models:
        print("\n%s" % model)
        report["models"][model] = run_model(gw, model, args.checks, args)

    report["usage"] = {"requests": gw.requests, "input_tokens": gw.input_tokens, "output_tokens": gw.output_tokens}
    print("\n%-52s %s" % ("model", "score"))
    for model, data in sorted(report["models"].items(), key=lambda kv: -kv[1]["score"]):
        print("%-52s %.2f" % (model, data["score"]))
    print("\n%d requests, %d input tokens, %d output tokens" % (gw.requests, gw.input_tokens, gw.output_tokens))

    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / (report["when"].replace(":", "").replace("+0000", "Z") + ".json")
        path.write_text(json.dumps(report, indent=2))
        print("saved %s" % path)

    errors = [m for m, d in report["models"].items() if all(c["status"] == "error" for c in d["checks"])]
    if errors:
        sys.exit("qualify: every check errored for: %s (is the gateway up, and does it know these models?)"
                 % ", ".join(errors))


if __name__ == "__main__":
    main()
