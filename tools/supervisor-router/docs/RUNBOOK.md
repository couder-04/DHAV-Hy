# Runbook

## Daily use

```bash
scripts/start-gateway.sh public          # terminal 1, leave running
cd <project> && <repo>/scripts/cc.sh     # terminal 2
scripts/budget-alert.sh                  # any time: requests used today
```

Logs: `~/.config/claude-supervisor-router/logs/gateway-<profile>.log`.
Per-project agent log: `<project>/.claude/state/agents.jsonl`.

## Something is wrong

| Symptom | Likely cause | Do this |
|---|---|---|
| 401 from the gateway | key in the project differs from `gateway.env` | `install.sh <project> --force`, restart Claude Code |
| `cc: the gateway key is still a placeholder` | installed before the gateway ever ran | start the gateway once, then `install.sh <project> --force` |
| 404 mentioning "data policy" | OpenRouter account disallows endpoints that train, and the model's only endpoint does | pick another model, or change the setting at openrouter.ai/settings/privacy (public code only) |
| 404 for a model that used to work | the free model was withdrawn | remove it from `config.public.yaml`, run `qualify.py`, promote the best remaining model |
| 429 "temporarily rate-limited upstream" | one model's own provider is busy | nothing; the tier's next model takes over within seconds. If constant, move that model down the `order` |
| 429 "No deployments available" | every pool of the tier is spent, resting or has no key | `ccr pools` shows which and until when. Add another pool's key, run fewer agents, or wait |
| A tier is answered by an unexpected model | its first pools are spent or blocked | expected. `ccr pools` and `ccr stats` show why and who served |
| A pool stays blocked after you fixed its key | the guard remembers a rejected key for an hour | delete `~/.config/claude-supervisor-router/state/pools.json`, then `ccr down && ccr up` |
| 401 or 403 from Kilo or OVHcloud | they changed how anonymous calls are accepted | Kilo takes the token `anonymous`; OVHcloud an empty token (`extra_headers` in the config). Re-test with `ccr pools --probe` |
| 422 "unknown variant" from an OpenAI-compatible pool | LiteLLM sent the Responses API | keep `use_chat_completions_url_for_anthropic_messages: true` in the config |
| 402 from OpenRouter | account balance is negative | top up; free models are blocked below zero |
| Tool calls malformed or looping | the model is too weak for the role | run `qualify.py` on the tier; replace the model |
| Subagent ran on the wrong model | Claude Code older than 2.1.251, or `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` is set | update Claude Code; unset the variable |
| Edits cut off mid-file | output limit of the model is below `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | lower that value in the profile, reinstall with `--force` |
| Context overflow errors | compaction window larger than the model's real window | lower `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (minimum 100000) |
| Session will not stop | `.claude/verify.sh` fails | fix what it reports; it gives up after 3 attempts and says the work is unverified |
| Stop hook never runs checks | `.claude/verify.sh` runs nothing for this project | edit it by hand to call the project's lint and tests |
| A hook blocks something legitimate | pattern too broad | edit the hook in this repo, add a test in `tests/test_hooks.py`, reinstall with `--force` |
| `WebSearch` returns nothing or errors | the tool is untested on non-Anthropic backends | use LiteLLM's web-search interception with a search provider, or add a search MCP server you trust |
| Settings change has no effect | settings are read at startup | restart Claude Code |
| Need stock Claude Code now | — | `install.sh <project> --off`, restart |

## Fault injection

Run these once after setup and after any gateway change. Each has a designed
outcome; anything else is a bug.

| Inject | How | Designed outcome |
|---|---|---|
| Rate limit | set `rpm: 1` on a tier's two models, restart, send 3 requests | 429 from the gateway with a retry-after header; Claude Code backs off; no storm of retries in the log |
| Dead primary | change a tier's `order: 1` model ID to a nonsense name | first request falls to `order: 2`; `state/pools.json` shows that one deployment blocked for six hours |
| Spent pool | add `"openrouter": {"until": <now+600>, "reason": "test", "hard": true}` under `blocks` in `state/pools.json`, restart, send requests | every tier is served by another pool; `ccr stats` shows no OpenRouter request |
| Missing key | comment a key out of `gateway.env`, restart | `ccr pools` shows the pool MISSING; no request is sent to it |
| Context overflow | set `max_input_tokens: 2000` on `t-code`, send a long prompt | request is served by `t-long`, not truncated |
| Gateway down | stop the gateway mid-task | Claude Code reports a connection error; no half-written file; resuming works after restart |
| Failing checks | make `.claude/verify.sh` exit 1, change a file, let Claude finish | Stop is blocked with the script's output, three times, then allowed with an "UNVERIFIED" notice |
| Scope breach | ask the `tester` agent to edit a non-test file | `guard_write` blocks it with the reason |
| Notrain boundary | `scripts/verify-profile.sh <project>` with the notrain gateway running | every check `ok`, including "holds no key of a pool outside the no-train set" |
| Tier attribution | run one agent per tier, then read the gateway log | each request shows the tier's model, not the supervisor's |

## Changing models

1. Add the candidate to `config.public.yaml` under a tier with its `pool`,
   or call it through its pool's wildcard without adding it:
   `openrouter/<id>`, `kilo/<id>`, `ovh/<id>`, `gemini/<id>`, `mistral/<id>`,
   `nvidia_nim/<id>`, `cerebras/<id>`, `cloudflare/<id>`, `zai/<id>`.
2. `python3 harness/qualify.py --models "kilo/<id>"`. Run it twice.
   `ccr pools --probe` does the quick version for every configured model.
3. Apply the binding rules in `harness/SCORING.md`.
4. Put the winner at `order: 1` and renumber the rest: orders in a tier must
   run 1..n with no gaps (a unit test checks this). Keep a tier's first
   backups in a different pool from its primary. Restart the gateway.

A new provider: add it to `litellm/pools.json` (key name, `no_train` only if
its terms say so), add its deployments and a wildcard route to the config,
and add its prefix or host to `pool_guard.py` so failures are attributed.
5. `harness/golden.sh` on at least two tasks. Keep the change only if nothing
   that passed now fails.

## Maintenance

| When | What |
|---|---|
| After every Claude Code update | `qualify.py` on all tiers; one golden task |
| Weekly | `scripts/weekly-harness.sh`; `ccr pools --probe`; remove models that error on every check |
| Monthly | re-read each pool's free-tier terms and limits; update `litellm/pools.json` |
| Monthly | rotate provider keys and the gateway key; `install.sh --force` each project; re-run the fault injections |
| Before raising a pin | read the release notes; prefer versions at least two weeks old; change one pin at a time |

Pinned versions and where they live:

| What | Pin | File |
|---|---|---|
| LiteLLM | 1.106.4 | `scripts/start-gateway.sh` |
| Context7 MCP | 4.4.4 | `mcp/mcp.public.json` |
| GitHub MCP server | v2.0.3 | `mcp/mcp.public.json` |
