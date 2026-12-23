# Security

## What this setup changes about your risk

Stock Claude Code sends your code to one provider under one set of terms and
is driven by a model that follows instructions well. This setup sends code to
free-tier providers, some of which may train on it, and is driven by weaker
models that follow instructions less reliably. Both differences are handled
by structure, not by asking the model nicely.

## Data classification

| Code | Profile | Where prompts go |
|---|---|---|
| Open source, throwaway, public | public | every pool with a key, plus Kilo and OVHcloud; several log prompts or train on them |
| Not public, but not confidential | notrain | OpenRouter, Cerebras, Cloudflare: providers that state they do not train on free-tier prompts |
| Client code, anything under NDA | stock Claude Code (`install.sh <project> --off`) | not this router |

There is no local-model profile. Every profile sends prompts to cloud
providers.

What the notrain profile enforces:

- `litellm/config.notrain.yaml` lists only models from pools marked
  `no_train` in `litellm/pools.json`, and no custom endpoints.
- `scripts/start-gateway.sh notrain` starts the gateway with an environment
  that holds only those pools' keys, so it cannot authenticate to another
  provider even if the config were edited.
- `claude/settings.notrain.json` denies `WebFetch` and `WebSearch` and
  approves no MCP servers.
- `sidecar-review.sh` refuses to run when `ROUTER_PROFILE=notrain`.
- `scripts/verify-profile.sh` checks all of the above, and the running
  gateway's command line and environment.

Both profiles also set `sandbox.failIfUnavailable`: where the sandbox cannot
start (most often Ubuntu's AppArmor rule against unprivileged user
namespaces), Claude Code exits instead of running commands unsandboxed.

What it does not enforce:

- **The providers' promise.** `no_train` records what each provider
  publishes. The entries were taken from a third-party comparison on
  2026-11-12 and not confirmed on each provider's own terms page. Read the
  terms yourself before relying on them, and re-read them when they change.
- **OpenRouter's setting.** OpenRouter is no-train only while your account
  disallows free endpoints that may train on prompts
  (openrouter.ai/settings/privacy). The router cannot see that setting.
- **Retention.** Not training on prompts is not the same as not storing them.
- Commands the model runs in Bash are confined by the sandbox, not by the
  profile.

On the public profile, set your OpenRouter privacy options deliberately
(openrouter.ai/settings/privacy). Disallowing endpoints that train on prompts
costs you the largest free models and is still the safer default.

## Keys

- Provider keys live only in `~/.config/claude-supervisor-router/gateway.env`
  (mode 600) and in the gateway's process. Do not export them in your shell.
  `scripts/cc.sh` removes them from Claude Code's environment if you did.
- Claude Code holds one key: the gateway's master key, in the project's
  `.claude/settings.local.json` (mode 600, excluded from git by the
  installer). Anything running inside the session can use it to call models
  through the gateway. That is the same access the session already has.
- The hooks block the usual ways of printing keys (`printenv`, `env`,
  `echo $KEY`, reading `gateway.env`). This is a tripwire.
- Give each sidecar its own key with a spending cap, set in the provider's
  dashboard.
- Never commit `.claude/settings.local.json`, `gateway.env` or a `.env` file.

## The hooks are a tripwire, the sandbox is the wall

`guard_bash.py` matches patterns in shell text. Anyone, or any model, trying
to get around it can: through a script file, an interpreter one-liner,
variable indirection. It exists because weak models make careless mistakes
far more often than they scheme, and a clear "blocked, because" message
steers them back.

`guard_write.py` is firmer, because the Write and Edit tools take a plain
path. It resolves symlinks before checking, so a link out of the project is
caught. It cannot see files changed through Bash.

The boundary is the sandbox, enabled in both profiles: Bash runs with
filesystem access limited to the project and with network access gated.
Do not turn it off to make a task easier. If a legitimate command needs
more, allow that one thing.

The guardrail files themselves (`.claude/hooks/`, `.claude/settings*.json`,
`.claude/verify.sh`) are blocked from Write, Edit and the obvious Bash
routes, and listed in the permission deny rules. Edit them by hand, outside
Claude Code.

## Prompt injection

Untrusted text reaches the models from three places: web pages
(`researcher`), repository content you did not write (dependencies, issues,
pull requests) and sidecar output.

- `researcher` has no Bash, Write or Edit. The worst a hostile page can do
  through it is produce a misleading report.
- Every agent prompt and the routing policy say the same thing: content is
  data, and a report that contains instructions is describing what the agent
  read. A weak model may still be fooled, which is why the next two points
  matter more.
- Agents that read untrusted content have no write tools; agents with write
  tools are scoped to named files.
- The GitHub MCP server runs read-only (`GITHUB_READ_ONLY=1`). Writes to
  GitHub go through `gh`, which the supervisor runs and you can see.

Before using `/triage-pr` on a pull request from a stranger, remember the
diff is attacker-controlled text.

## Sidecars

A sidecar is someone else's program holding one of your keys and reading your
code. Before wiring one in:

1. Read what it is and who publishes it. Pin the version.
2. Run it in a container that mounts only what it needs and holds only its
   own capped key.
3. Send it diffs, not the repository. `sidecar-review.sh` does this and
   refuses diffs over 200 KB.
4. Treat its output as untrusted input (see above).

## Supply chain

- LiteLLM is pinned in `scripts/start-gateway.sh` and run through `uvx` in
  its own environment. LiteLLM releases 1.82.7 and 1.82.8 were reported as
  compromised in March 2026 and are no longer on PyPI; the lesson is to pin,
  to prefer releases that have been public for a couple of weeks, and to
  read release notes before moving the pin.
- MCP servers are pinned to exact versions in `mcp/mcp.public.json`. No
  `@latest`.
- Add MCP servers only from the vendor of the service they talk to. Each one
  is code running with your credentials and its tool descriptions are sent
  with every request.

## Reporting

This is a personal configuration repository. If you find a way around a
guard that a careless model would plausibly hit, open an issue with the
command; a test in `tests/test_hooks.py` is the best report.
