# Architecture

## Design rules

1. **Providers are not agents.** A provider supplies models. An agent is a
   role bound to a tier. The two meet only in `litellm/config.*.yaml`.
2. **Exactly one gateway** sits in front of Claude Code. Chained routers
   break streaming and make failures impossible to attribute.
3. **Indirection through tiers.** Claude Code and the agents know four
   names: `t-fast`, `t-code`, `t-reason`, `t-long`. Real model IDs appear in
   one file.
4. **No cross-tier fallback.** A review that silently ran on the scout model
   looks like a review and is not one. Within a tier, backup models in other
   provider pools; across tiers, an error.
5. **The supervisor orchestrates.** Subagents cannot spawn subagents, so
   every hand-off is a decision the supervisor makes with the report in hand.
6. **Rules live in hooks, not prompts.** Free models follow prompts
   unreliably. Anything that must hold is checked by a script.
7. **Models are qualified, not assumed.** A model gets a tier by passing the
   harness, not by appearing in a table.
8. **A pool is a quota, not a model.** Two models behind one provider account
   share an allowance. Backups that matter sit in a different pool.

## Request path

```
Claude Code
  model alias (haiku | sonnet | opus)        from the agent's frontmatter
    → ANTHROPIC_DEFAULT_{HAIKU,SONNET,OPUS}_MODEL   t-fast | t-code | t-reason
      → POST http://127.0.0.1:4000/v1/messages
        → LiteLLM: model group lookup
          → pool guard drops deployments whose pool has no key or a spent quota
            → lowest remaining order; on failure the next order
              → provider
```

How the settings map (`claude/settings.*.json`):

| Setting | Value | Effect |
|---|---|---|
| `ANTHROPIC_MODEL` | `t-code` | the supervisor's own model |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | `t-fast` | agents with `model: haiku`, and Claude Code's background calls |
| `ANTHROPIC_DEFAULT_SONNET_MODEL` | `t-code` | agents with `model: sonnet` |
| `ANTHROPIC_DEFAULT_OPUS_MODEL` | `t-reason` | agents with `model: opus` |
| `CLAUDE_CODE_SUBAGENT_MODEL` | `t-code` | default for agents with no `model:`. Since Claude Code 2.1.251 an agent's own `model:` wins over this |
| `ANTHROPIC_CUSTOM_MODEL_OPTION` | `t-long` | adds `t-long` to the `/model` picker |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | `128000` | compact well before the smallest tier's window |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `16384` | stay under the smallest output limit among the candidates |
| `CLAUDE_CODE_DISABLE_THINKING` | `1` | other providers do not return Claude-style thinking blocks |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | `1` | do not send beta headers a gateway may reject |

The supervisor runs on `t-code` because that tier passed the harness's
`delegation` check on 2026-11-10, while `t-fast` and `t-reason` only partly
did. Re-check after any model change: the supervisor should be a tier that
passes `delegation`.

## Gateway behaviour

Set in `litellm/config.public.yaml` and `config.notrain.yaml`:

| Setting | Why |
|---|---|
| `order: 1..n` per deployment | the sequence a tier tries. LiteLLM falls to the next order when a deployment fails |
| `model_info.pool` | which quota the deployment draws on (`litellm/pools.json`) |
| `callbacks: pool_guard` | removes deployments of unusable pools before the order is applied |
| `optional_pre_call_checks: [enforce_model_rate_limits]` | makes `rpm` a limit instead of a weight |
| `enable_pre_call_checks` + `model_info.max_input_tokens` | catches context overflow before the request is sent |
| `context_window_fallbacks` to `t-long` | overflow moves up; nothing is truncated |
| `fallbacks: []` | no cross-tier fallback |
| `drop_params: true` | drops Anthropic-only request fields other providers reject |
| `use_chat_completions_url_for_anthropic_messages: true` | OpenAI-compatible pools get chat/completions, not the Responses API |
| `num_retries: 2`, `cooldown_time: 20` | a failing deployment rests briefly; a long cooldown locks a tier out mid-task |

## Pools and the guard

```
request for t-code
  deployments:  openrouter(1)  kilo(2)  openrouter(3)  ovh(4)  mistral(5)  cerebras(6)
  guard:        ok             ok       ok             ok      no key      no key
  order filter: openrouter(1) is tried
      429 "free-models-per-day"  → guard blocks pool openrouter until 00:00 UTC
      LiteLLM retries on the next order → kilo(2) answers
next request for t-code
  guard:        spent          ok       spent          ok      no key      no key
  order filter: kilo(2) is tried first; OpenRouter is not asked at all
```

`litellm/pool_guard.py` is a LiteLLM callback with three jobs:

- **Filter** (`async_filter_deployments`, which LiteLLM runs before it applies
  `order`): drop deployments whose pool has no key in the gateway's
  environment, or is blocked. If nothing clean is left, offer the ones that
  are only resting or past our own count.
- **Learn** (failure events): turn a provider's refusal into a block with an
  expiry. The table is in the README under "Provider pools".
- **Count** (success events): requests and tokens per pool per UTC day and
  hour, compared with the published caps in `pools.json`.

State lives in `~/.config/claude-supervisor-router/state/pools.json` so a
gateway restart does not forget a spent quota. `ccr pools` reads it.

Three things no config can fix:

- **Backups are different models.** A tier that moves from pool 1 to pool 3
  is still the same tier by name, but not the same model. The harness
  qualifies each one; it cannot make them equal.
- **Per-IP pools are shared.** Kilo and OVHcloud count by IP address, so a
  team behind one address shares them.
- **Usable context is `min(window, tokens-per-minute cap)`.** A 1M-window
  model behind a 250K-per-minute cap accepts 250K.

## Task flow

```
            ┌──────────── supervisor ────────────┐
 S task  →  │ does it directly                   │
            │                                    │
 M task  →  │ scout → implementer → tester → verifier
            │                                    │
 L task  →  │ triage → mapper ∥ scout → planner → critic
            │   → implementers (worktrees, ≤3) → tester
            │   → reviewer ∥ security → verifier → release
            └────────────────────────────────────┘
```

Every arrow passes through the supervisor: it reads the report, checks it
against the code and writes the next brief. Reports are capped at 300 words
in a fixed format so the supervisor's context stays small. That matters more
here than on a normal setup, because every request resends the context.

## Enforcement layers

| Layer | Stops | Strength |
|---|---|---|
| Agent `tools:` list | an agent calling a tool its role has no use for | firm; applied by Claude Code |
| `guard_write.py` + `agent-scopes.json` | writes outside a role's files; secrets; guardrail files | firm for Write and Edit |
| `guard_bash.py` | common destructive or secret-reading commands; shell writes outside a role's files | tripwire; pattern matching can be evaded |
| `guard_agent.py` | delegating to an agent that is not installed; the supervisor entering worktrees or editing code after it has delegated | firm for Agent, EnterWorktree, Write and Edit; tripwire for Bash |
| `require_verify.py` | declaring "done" on changes that fail the project's checks, in the main tree or any worktree under `.claude/worktrees/` | firm; runs the checks itself |
| Permission deny rules | reads of `.env`, `~/.ssh`, the gateway key file | firm for file tools; partial for Bash |
| Sandbox | Bash reaching outside the project or the network | the actual boundary |

The written routing policy alone did not hold on the free `t-code`
supervisor in testing. It delegated to built-in agents and did the work
itself, which is why `guard_agent.py` exists.

The Stop hook decides from the working tree, not from what a model says. It
fingerprints HEAD, tracked changes and untracked files at session start, and
runs `.claude/verify.sh` only when the tree differs from both that baseline
and the last state that passed. A session that only answers a question is
never asked to verify anything.

## Harness

`harness/qualify.py` sends protocol-level probes through `/v1/messages`, the
endpoint Claude Code uses. `harness/golden.sh` runs five small real tasks
through Claude Code itself. The first is cheap enough to run weekly; the
second is the regression test for every change to agents, hooks or models.
`harness/SCORING.md` has the rules for binding models to tiers.
