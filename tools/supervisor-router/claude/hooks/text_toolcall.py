#!/usr/bin/env python3
"""Stop / SubagentStop hook: catch tool calls written as plain text.

Weak models behind the gateway sometimes print a tool call instead of
making one ("<tool_call>Glob<param_key>..." or a bare {"name": ...,
"arguments": ...} object). Claude Code sees ordinary text, treats it as the
final answer and ends the turn having done nothing. This hook spots that in
the last assistant message and asks the model once to make the call
properly.

  exit 0  -> stopping is allowed
  exit 2  -> keep going; stderr says why
"""
import json
import re
import sys

from _common import read_input

FENCED = re.compile(r"```.*?```", re.S)
TEXT_CALL = re.compile(
    r"<\s*/?\s*(tool_call|tool_use|function_calls?|invoke\b)"
    r"|<\|tool_call\|>|\[TOOL_CALLS\]|<param_key>"
    r"|^\s*\{\s*\"name\"\s*:\s*\"[\w.-]+\"\s*,\s*\"(arguments|parameters|input)\"\s*:",
    re.I | re.M,
)


def last_assistant(path):
    """(text, made_a_real_tool_call) for the last assistant message."""
    text, called = "", False
    try:
        with open(path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or row.get("type") != "assistant":
                    continue
                content = (row.get("message") or {}).get("content") or []
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                text = " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
                called = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
    except OSError:
        return "", False
    return text, called


def main():
    data = read_input()
    if data.get("stop_hook_active"):
        return
    path = data.get("agent_transcript_path") or data.get("transcript_path")
    if not path:
        return
    text, called = last_assistant(path)
    if called or not text:
        return
    if not TEXT_CALL.search(FENCED.sub("", text)):
        return
    print(
        "text-toolcall: your last message contains a tool call written as text, so "
        "nothing ran. Make the call with the tool itself, or, if you are finished, "
        "give the final answer without tool syntax.",
        file=sys.stderr,
    )
    sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # never trap a session because the hook broke
        print("text-toolcall: hook error (%s), not checked." % exc, file=sys.stderr)
        sys.exit(0)
