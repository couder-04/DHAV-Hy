# Key policy

## Where keys live

| Key | Lives in | Who can read it |
|---|---|---|
| Provider keys (one per pool; names in `litellm/pools.json`, listed by `ccr pools`) | `~/.config/claude-supervisor-router/gateway.env`, mode 600 | the gateway process only |
| `LITELLM_MASTER_KEY` | the same file, and each project's `.claude/settings.local.json` as `ANTHROPIC_AUTH_TOKEN` | the gateway and Claude Code |
| Sidecar keys | the sidecar's own config or container | that sidecar only |

`scripts/start-gateway.sh` starts the gateway with a clean environment that
holds only the keys the profile may use: every pool's for public, only the
no-train pools' for notrain. A pool with no key is not used.

Do not `export` provider keys in the shell you launch Claude Code from. Every
Bash call, hook and sidecar inherits that shell. `scripts/cc.sh` strips them
if you forget.

## Default mode: master key, no database

The gateway runs with one master key and no database. Claude Code sends that
key for the supervisor and for every subagent, because Claude Code has one
auth token per session. Per-agent keys are not possible.

What you get in this mode: per-deployment `rpm` enforcement, cooldowns,
retries and context-window fallback. What you do not get: virtual keys,
per-key budgets or spend tracking. Those need Postgres.

## Optional: virtual keys and budgets

Start Postgres, then point the gateway at it:

```bash
docker run -d --name litellm-db -p 127.0.0.1:5432:5432 \
  -e POSTGRES_PASSWORD=change-me -e POSTGRES_DB=litellm postgres:17
echo 'DATABASE_URL=postgresql://postgres:change-me@127.0.0.1:5432/litellm' \
  >> ~/.config/claude-supervisor-router/gateway.env
```

Add `DATABASE_URL` to the `KEEP` list in `scripts/start-gateway.sh`, restart,
and create one key per consumer:

| Key for | Models | Why separate |
|---|---|---|
| Claude Code | `t-fast`, `t-code`, `t-reason`, `t-long` | daily budget for interactive work |
| Harness | `openrouter/*` and the tiers | weekly runs cannot eat the day's budget |
| Each sidecar | one tier at most | untrusted code gets a capped, revocable key |

This path is documented by LiteLLM but has not been run from this repo.

## Rotation

Monthly: rotate provider keys in their dashboards, replace them in
`gateway.env`, restart the gateway. Rotating the master key also means
re-running `install.sh <project> --force` so each project picks it up.
