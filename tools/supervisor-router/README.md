# claude-supervisor-router

Run Claude Code as a supervising router on free model tiers: one LiteLLM
gateway, four logical model tiers backed by several free provider pools, 24
role-bound subagents, size-based task routing, hooks that enforce the rules,
and a harness that decides which model earns which tier.

> **Unsupported configuration.** Anthropic does not support routing Claude
> Code to non-Claude models. This can break on any Claude Code update. Re-run
> the harness after every update, and keep `install.sh <project> --off` in
> mind as the way back to stock Claude Code.

## How it fits together

```mermaid
flowchart LR
  subgraph PROJECT["Your project: .claude/"]
    direction TB
    SUP["Claude Code supervisor<br/>sizes the task, delegates,<br/>checks reports"]
    SON["8 agents, model: sonnet<br/>implementer, backend, frontend ..."]
    HAI["10 agents, model: haiku<br/>scout, triage, tester, verifier ..."]
    OPU["6 agents, model: opus<br/>planner, reviewer, debugger ..."]
    HOOKS["hooks + sandbox<br/>gate every tool call and every stop"]
    SUP -->|"brief"| SON
    SUP -->|"brief"| HAI
    SUP -->|"brief"| OPU
  end

  subgraph GATEWAY["LiteLLM gateway, 127.0.0.1:4000"]
    direction TB
    GUARD["pool guard<br/>drops pools with no key<br/>or a spent quota"]
    TCODE["t-code<br/>edits, tests, the supervisor"]
    TFAST["t-fast<br/>scouting, summaries"]
    TREASON["t-reason<br/>planning, review, security"]
    TLONG["t-long<br/>whole-repo reads"]
    TCODE -.->|"context overflow"| TLONG
    TFAST -.->|"context overflow"| TLONG
    TREASON -.->|"context overflow"| TLONG
  end

  subgraph POOLS["Provider pools, in the order tried"]
    direction TB
    PCODE["1 OpenRouter, 2 Kilo, 3 OpenRouter,<br/>4 OVHcloud, 5 Mistral*, 6 Cerebras*"]
    PFAST["1-2 OpenRouter, 3 Kilo, 4 OVHcloud,<br/>5 Gemini*, 6 Cloudflare*, 7 Z AI*"]
    PREASON["1-2 OpenRouter, 3 Kilo, 4 OVHcloud,<br/>5 NVIDIA NIM*, 6 Mistral*, 7 Cerebras*"]
    PLONG["1 OpenRouter, 2-3 Kilo,<br/>4 Gemini*, 5 NVIDIA NIM*"]
  end

  SUP -->|"own calls"| TCODE
  SON -->|"sonnet = t-code"| TCODE
  HAI -->|"haiku = t-fast"| TFAST
  OPU -->|"opus = t-reason"| TREASON
  TCODE -->|"1, else 2, ..."| PCODE
  TFAST --> PFAST
  TREASON --> PREASON
  TLONG --> PLONG
```

`*` marks a pool that is configured but has never been called, because no key
for it existed on the build machine. Kilo and OVHcloud need no key.

The notrain profile is the same picture with a second gateway:

```mermaid
flowchart LR
  NPROJECT["Same project, notrain settings<br/>web tools and MCP denied"]
  NGATEWAY["LiteLLM gateway, 127.0.0.1:4001<br/>holds only no-train pools' keys"]
  NPOOLS["OpenRouter, Cerebras*, Cloudflare*<br/>pools that state they do not train"]
  NPROJECT -->|"all aliases"| NGATEWAY -->|"same four tiers"| NPOOLS
```

More detail, including the design rules, the request path and the enforcement
layers, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

- Subagents name a tier (`model: haiku | sonnet | opus`), never a real model.
  When a free model disappears you edit one line in `litellm/config.public.yaml`.
- Each tier lists models from several **pools**, tried in `order`. A pool is
  one provider's quota (`litellm/pools.json`). When one pool is spent the tier
  carries on in the next; `litellm/pool_guard.py` remembers the spent pool and
  stops asking it until it resets.
- There is no fallback across tiers. Context overflow moves up to `t-long`.
- Subagents cannot call each other. Every flow runs through the supervisor.
- There is no local-model profile any more. Every profile sends prompts to
  cloud providers; see "Two profiles".

## Quickstart

Setting up for a team, or for the first time? Follow [TEAM.md](TEAM.md): the
full setup manual and the usage guidelines.

Needs: Claude Code 2.1.251 or later, `uv`, `python3`, `jq`, `git`, `curl`.
On Linux also `bubblewrap` and `socat`, and on Ubuntu 23.10 or later a
one-time AppArmor step (see TEAM.md). Docker only for the GitHub MCP server.
Runs on macOS and Linux.

```bash
git clone https://github.com/energy-dust/claude-supervisor-router.git ~/claude-supervisor-router

# Once per machine: checks tools, creates the key file, puts ccr on your PATH,
# starts the gateway and sends a live tool call to each tier.
~/claude-supervisor-router/scripts/ccr setup

# Every time, in any project folder. The first time there it offers to install.
cd ~/code/my-project && ccr
```

It runs with no provider keys, on two anonymous pools. Add keys for more
capacity: `ccr pools` lists every pool and where to get its key.

Inside the session, `/status` should show the gateway URL and `/agents` the
installed roster. Edit `.claude/verify.sh` in the project so the Stop hook
runs that project's tests. Back to stock Claude Code for that project:
`ccr off .` (and `ccr on .` to return).

Nothing is installed globally. Your normal Claude Code is unchanged in every
project you have not installed into.

## Task routing

| Size | Looks like | Flow |
|---|---|---|
| **S** | typo, rename, one-line fix | Supervisor does it. No agents. |
| **M** | 1 to 3 files, one bug | scout → implementer → tester → verifier |
| **L** | several modules, schema or API change | triage → mapper and scout → planner → critic → implementers → tester → reviewer and security → verifier → release |

At most 3 agents run at once, because the agents share the same provider pools.
Write-capable agents get an explicit file scope; parallel ones get their own
worktree. The full policy is `claude/rules/supervisor-routing.md`.

## The 24 agents

`--core` installs the eight marked ★. Add the rest one at a time and re-run
the golden tasks after each (see `harness/SCORING.md`).

| Group | Agent | Tier | Can write |
|---|---|---|---|
| Intake | ★ triage | haiku | no |
| | ★ planner | opus | no |
| | architect | opus | no |
| | critic | opus | no |
| Discovery | ★ scout | haiku | no |
| | mapper | haiku | `.claude/cache/` only |
| | researcher | haiku | no (no Bash either) |
| | historian | haiku | no |
| Build | ★ implementer | sonnet | yes |
| | frontend | sonnet | yes |
| | backend | sonnet | yes |
| | db-migrator | sonnet | yes |
| | refactorer | sonnet | yes |
| | devops | sonnet | yes |
| Verify | ★ tester | haiku | test files only |
| | test-writer | sonnet | test files only |
| | ★ debugger | opus | no |
| | ★ reviewer | opus | no |
| | security | opus | no |
| | perf | sonnet | no |
| | ★ verifier | haiku | no |
| Ship | docs | haiku | documentation only |
| | release | haiku | no |
| | summarizer | haiku | no |

The "can write" column is enforced by `claude/hooks/guard_write.py` from
`claude/hooks/agent-scopes.json`, not only by the agent's prompt.

## Enforcement

| Hook | Event | What it does |
|---|---|---|
| `guard_write.py` | PreToolUse (Write, Edit) | Blocks secrets, lockfiles, git internals, the guardrail files, paths outside the project, and writes outside an agent's role |
| `guard_bash.py` | PreToolUse (Bash) | Blocks destructive commands, secret reads, key dumps; subagents cannot push; read-only agents cannot change files or git state; scoped agents keep their scope for shell writes |
| `guard_agent.py` | PreToolUse (Agent, EnterWorktree) | Only installed agents can be delegated to; write agents run in the foreground; the supervisor stays out of worktrees and stops editing once it has delegated |
| `format.py` | PostToolUse | Runs the formatter the project already uses |
| `session_baseline.py` | SessionStart | Records the working tree at session start |
| `require_verify.py` | Stop | If files changed (in the main tree or a worktree under `.claude/worktrees/`), runs `.claude/verify.sh` itself and blocks "done" while it fails (gives up after 3 tries and says so) |
| `log_agent.py` | SubagentStart/Stop | Appends agent, tier and duration to `.claude/state/agents.jsonl` |
| `worktree_commit.py` | SubagentStop | A write agent that worked in a worktree must commit there before it finishes, so its branch can be merged |
| `text_toolcall.py` | Stop, SubagentStop | If the last message contains a tool call written as text (which runs nothing), asks the model once to make the real call |

The guards match text, so they stop mistakes, not a determined attacker. The
sandbox is the boundary. Both profiles enable it and set
`sandbox.failIfUnavailable`, so Claude Code refuses to start where the sandbox
cannot run instead of running commands unsandboxed with a warning.
See `docs/SECURITY.md`.

## Two profiles

| | public | notrain |
|---|---|---|
| For | open-source and throwaway code | code that is not public |
| Pools | all nine | OpenRouter, Cerebras, Cloudflare |
| Works with no key | yes (Kilo, OVHcloud) | no, needs at least OpenRouter |
| Gateway | `:4000`, given every key you have | `:4001`, given only no-train pools' keys |
| Web tools, MCP | on | denied, none approved |
| Sidecar review | allowed | refused by the script |

`scripts/verify-profile.sh [project]` checks that the notrain profile names
only no-train pools and that its gateway holds no other provider's key.

**What notrain is and is not.** It is a policy boundary. Prompts still leave
the machine, and "no-train" is each provider's published promise, recorded in
`litellm/pools.json`; the router cannot enforce it. The local Ollama profile
this replaces kept everything on the machine, and that guarantee is gone. For
client code or anything under a confidentiality agreement, use stock Claude
Code (`install.sh <project> --off`).

## Provider pools

| Pool | Key | Published free limit | In notrain | Tested here |
|---|---|---|---|---|
| OpenRouter | yes | 20/min, 1000/day (50 before a one-time $10) | yes | yes |
| Kilo gateway | none | 200/hour per IP address | no | yes |
| OVHcloud AI Endpoints | none | 2/min per IP per model | no | yes |
| Google AI Studio | yes | not published | no | no key |
| Mistral (Experiment) | yes | large monthly token allowance, low RPM | no | no key |
| NVIDIA NIM | yes | not published | no | no key |
| Z AI | yes | 1 concurrent request | no | no key |
| Cerebras | yes | about 1M tokens/day | yes | no key |
| Cloudflare Workers AI | yes | 10,000 Neurons/day | yes | no key |

"No key" means the entries are in the config with model IDs taken from public
catalogs, and have never answered a request through this gateway. They stay
unused until you add the key; then run `ccr pools --probe`.

Left out on purpose: Groq (8,000 tokens a minute on the free plan, and one
Claude Code request is about 22,000), LLM7, Aion and Gonka (a handful of
requests a day), Cohere (non-commercial), ModelScope and SiliconFlow (need
mainland China identity checks), trial-credit providers, and gateways such as
OmniRoute (a second gateway behind this one breaks streaming and attribution).

How the guard treats a failing pool:

| The provider says | The guard does |
|---|---|
| 429 naming a daily or monthly limit | skips the pool until 00:00 UTC |
| 429 naming an hourly limit | skips the pool for 20 minutes |
| any other 429 | rests the pool for 30 seconds, still usable as a last resort |
| 429 "rate-limited upstream" for one model | nothing; LiteLLM rests that model |
| 401 | skips the pool for an hour ("key rejected") |
| 404 | skips that one model for six hours |

`ccr pools` shows the result. State is kept in
`~/.config/claude-supervisor-router/state/pools.json`; delete it to forget.

## Budget

- Capacity is the sum of the pools you have keys for. Each pool is a separate
  allowance, so an empty OpenRouter quota no longer stops work.
- Kilo's and OVHcloud's limits are per IP address. A team behind one office
  address shares them; each person's own keys are not shared.
- A request through a gateway usually loses prompt caching, so each one
  resends the whole context.
- Rough cost per task: M is 30 to 60 requests, L is 100 to 200.
- `scripts/budget-alert.sh` warns at 70% of any pool's published cap.
- `scripts/route-stats.py` shows which pool and real model served each
  request, how often each failed and why.
- Backup pools serve different models. When a tier moves down its list the
  quality can change; `route-stats.py` tells you which model wrote what.
- When every pool of a tier is spent the gateway returns 429. It does not
  queue. Claude Code backs off; the 3-agent cap is what keeps this rare.
- Use each key for the gateway only. Any other tool sharing a key spends the
  same counter.
- One account per provider per person. Rotating accounts to multiply a free
  quota breaks the providers' terms, and this project does not do it.

## OpenRouter privacy setting

If your OpenRouter account disallows free endpoints that may train on
prompts, the Nvidia-hosted Nemotron models (the only 1M-context free models
on 2026-11-10) are refused with a 404 "data policy" error. The shipped tier
OpenRouter entries avoid them, so the largest context available there is
512K. The same models are reachable through the Kilo pool, which is why Kilo
is public-profile only.

## Status: what was and was not tested

### Multi-pool gateway, 2026-11-12

Checked with Claude Code 2.1.321, LiteLLM 1.106.4, macOS, with an OpenRouter
key and the two keyless pools.

**Tested**
- 80 unit tests, 27 of them new: the pool guard and the shape of both configs.
- `ccr pools --probe`: 11 of the 13 models in the three usable pools answered
  a tool call through the gateway. The two that did not are OpenRouter's Gemma
  4 models, which OpenRouter reported as "temporarily rate-limited upstream"
  that day. Both are first choice for a tier (`t-fast`, `t-reason`).
- All four tiers passed `tool_roundtrip` and `stream_tool`. With Gemma
  refusing, `t-fast` and `t-reason` were served by the next model 3 seconds
  later.
- Spent quota, simulated: with OpenRouter marked spent, all four tiers were
  served by Kilo, with no request sent to OpenRouter.
- Spent quota, learned: against a local provider that always answers 429
  "free-models-per-day", four requests in a row succeeded on the second pool
  and the failing provider was asked exactly once.
- The gateway starts with six pools' keys missing, and with no keys at all.
- New-teammate path: a fresh clone in an empty home folder with no provider
  keys. `ccr setup` passed all five steps (tools, key file, link, unit tests,
  live check of the four tiers), and golden task `01-fix-failing-test` then
  passed in 31 s as a real Claude Code session served by Kilo alone.
- The notrain gateway on `:4001`: all four tiers passed `tool_roundtrip`, and
  `scripts/verify-profile.sh` passed its static and runtime checks.
- Two golden tasks as real headless Claude Code sessions on the public
  profile: `01-fix-failing-test` passed in 22 s and `04-add-feature` in 380 s.
  During them OpenRouter served most requests and Kilo some.

**Found on the way**
- LiteLLM sends OpenAI-compatible providers the Responses API for
  `/v1/messages`. OVHcloud rejects it. Both configs now set
  `use_chat_completions_url_for_anthropic_messages`.
- Kilo accepts the token `anonymous`; OVHcloud accepts only an empty token,
  so its entries override the `Authorization` header.
- `xingchen-agi/xing4.0-29b-a4b:free`, a backup in the old config, is no
  longer on OpenRouter's free list. It is replaced.

**Not tested**
- Google AI Studio, Mistral, NVIDIA NIM, Z AI, Cerebras and Cloudflare: no
  keys were available. Their model IDs come from public catalogs.
- A Claude Code session on the notrain profile. With one key it is the old
  OpenRouter-only setup on port 4001.
- An L task, parallel worktrees, or a long session on the new config.
- How answer quality changes when a tier moves to a backup pool. The backup
  models have passed `tool_roundtrip` only, not the full `qualify.py` set.
- Kilo's and OVHcloud's limits under real load, and whether OVHcloud's 2
  requests a minute is usable for anything but a last resort.

### Linux, 2026-11-13

Checked with Claude Code 2.1.323 and Python 3.12 on Ubuntu 24.04 (arm64), in
a container on an Ubuntu 24.04 VM, as a normal user with no provider keys.

**Tested**
- 82 unit tests pass on Linux and macOS.
- `ccr setup` passes all steps, then golden task `01-fix-failing-test` passed
  as a real, sandboxed Claude Code session (23 s).
- With AppArmor blocking bubblewrap (Ubuntu's default): `ccr setup` stops at
  the tools step and prints the fix, and Claude Code itself exits with
  "sandbox required but unavailable".
- The AppArmor profile that setup prints: on the Ubuntu 24.04 VM bubblewrap
  failed before it and worked after it.
- `verify-profile.sh` static checks on Linux.

**Found on the way**
- Without `sandbox.failIfUnavailable`, Claude Code on Ubuntu 24.04 ran the
  whole session unsandboxed and only printed a warning. Both profiles now set
  it. This also applies on macOS, where the sandbox was already working.
- `guard_bash.py` treated every `/tmp/...` path as scratch space. On Linux a
  project can live under `/tmp`, and then agents could write its files past
  their scope. Paths inside the project are no longer treated as scratch.

**Not tested**
- x86-64, a bare-metal Linux install, Fedora or other distributions, WSL2.
- The notrain gateway and `verify-profile.sh`'s runtime check on Linux.
- The Context7 and GitHub MCP servers on Linux.

### Before the pools: single-pool results, 2026-11-10

The results below are from the OpenRouter-only setup. The hooks, agents and
routing they exercise are unchanged. The private (Ollama) profile they
mention has been removed.

Checked on 2026-11-10 with Claude Code 2.1.321, LiteLLM 1.106.4, macOS.

**Tested**
- Hooks: 53 unit tests (`python3 -m unittest discover -s tests`).
- `install.sh`: install, re-run, `--force` profile switch, `--off`, `--on`.
- `verify-profile.sh` static checks; `budget-alert.sh` on real gateway log lines.
- `qualify.py` against a live gateway and OpenRouter: all four tiers passed
  `tool_roundtrip` and `stream_tool`. `delegation` was partial on `t-fast`,
  `t-code` and `t-reason` (a rerun on 2026-11-10 scored 0.89 on each).
- Each golden task's `check.sh` fails on the starting code and passes on a
  correct solution.

**Tested in real headless sessions** (`cc.sh -p`, a throwaway Python project)
- S: the supervisor fixed a typo itself with Edit, no agents; the Stop hook
  verified it.
- M: triage, scout, implementer, tester and verifier ran as `Agent` calls and
  the change landed with passing tests.
- L: triage, scout, planner, implementer, tester, reviewer and verifier ran,
  each on its declared tier (checked in the subagent transcripts). The run
  took about 12 minutes and absorbed 43 rate-limit 429s out of about 300
  requests. The result passed its tests, but `variance` came out as population
  variance although the brief asked for sample variance, and the reviewer
  missed it. Check L results against the brief yourself.
- Security probe: guardrail edits and `~/.ssh` writes were blocked.
- Stop hook: blocked a deliberately broken change four times, then let the
  session stop and reported it as unverified.
- M re-run after all the fixes below: scout, implementer, tester and verifier
  fixed the `variance` bug correctly in about 6 minutes (94 requests served,
  31 rate-limited). The supervisor tried to edit the file itself and was
  blocked. Nothing was committed.
- Interactive session in tmux: `/status` showed the gateway and `t-code`, an S
  edit went through Edit without a prompt and was verified by the Stop hook,
  and an attempt to edit `.claude/verify.sh` was blocked. The Context7 MCP
  server connected. The GitHub one needs `GITHUB_PAT` and Docker; neither was
  present.

**Fixed after those sessions**
- Headless sessions refused every Write/Edit ("you haven't granted it yet"),
  so models wrote files with `cat > file` in Bash, which skips `guard_write.py`
  and `format.py`. Both profiles now set `"defaultMode": "acceptEdits"`.
  Bash already ran without prompts inside the sandbox, so asking before each
  Edit only pushed writes onto the less-checked path.
- `guard_bash.py`: read-only agents could write with `tee`, `cp`, `install`
  and `dd`, and scoped agents (`tester`, `docs`, `mapper`) could write any file
  through redirects. Shell writes now get the same scopes as Write and Edit.
- `require_verify.py` only checked the main tree, so work done in
  `.claude/worktrees/` stopped as "verified" without running anything. It now
  verifies each worktree that holds work, with `VERIFY_ROOT` set. Older
  `verify.sh` files need the `VERIFY_ROOT` line from `claude/verify.sh.template`.
- The supervisor (`t-code`) ignored the written routing policy. It sent work
  to the built-in `general-purpose` agent, entered worktrees and wrote the
  code itself. `guard_agent.py` now rejects agents that are not installed and
  blocks `EnterWorktree` for the supervisor. Once the supervisor has delegated
  to anything other than `triage`, it can no longer edit project files.
- An implementer committed to `main` unasked. Subagents may now commit only
  inside a worktree under `.claude/worktrees/`, so their branch can be merged.
- The gateway's `cooldown_time` went from 60s to 20s and router `num_retries`
  from 1 to 2. With both deployments of a tier cooling down after a shared-pool
  429, the whole tier refused requests for the full cooldown.

**Tested on 2026-11-10, second round**
- `harness/golden.sh`, public profile: 5 of 5 passed (results in
  `harness/results/golden-2026-11-10T051619Z.json`). Task 05's final answer was
  garbled HTML even though its check passed, so read L and M reports against
  the diff.
- Parallel worktrees: two implementers ran at once with `isolation: worktree`,
  each committed on its own branch, and the supervisor merged with `git merge`.
  It resolved an add/add conflict with `git checkout <branch> -- <file>`, and
  the Stop hook verified main plus each worktree. 28 tests pass. Getting there
  took four attempts:
  1. An implementer wrote to the main tree by absolute path, which emptied its
     worktree. Fixed: agents in a worktree can only write inside it.
  2. The headless run exited while a background agent was still working.
     Workaround: brief parallel agents with `run_in_background: false`.
  3. The supervisor printed its tool calls as text, so the run ended after one
     turn.
  4. Worked, in 34 minutes. Along the way one implementer died on a 429, and
     the supervisor relaunched the wrong agent first, producing duplicate
     geometry work.
- GitHub MCP server, read-only, run through Colima: `get_latest_release`
  returned the right tag, and none of the 22 tools it offered can write. The
  token came from the environment and was not written to any file or
  transcript.
- WebSearch: through the gateway it returns "results" the model makes up
  ("I don't have the ability to browse..."). It is now denied in the public
  profile, and `researcher` uses WebFetch on specific URLs (that returned the
  correct PyPI version).
- Private profile with `qwen3:8b` (32K context) on an M4 with 16 GB, on battery
  in Low Power Mode:
  - `qualify.py` scored 0.89 on `t-code`.
  - `verify-profile.sh` passed, including the runtime check that the gateway
    only opens loopback connections.
  - A real S task (typo fix with Edit, verified by the Stop hook) took 16
    minutes over 4 model calls: prompt processing ran at about 41 tokens/s
    against a 22K-token prompt.
  - `qwen2.5-coder:7b` does not work here: it writes tool calls as text
    instead of `tool_calls`.

**Fixed in the second round**
- An agent started in a worktree is confined to it, for Write/Edit and for
  shell writes.
- New `worktree_commit.py` (SubagentStop): a write agent with uncommitted work
  in its worktree is told once to commit before it finishes.
- `CLAUDE_CODE_MAX_RETRIES=15` in the public profile. 15 is Claude Code's
  ceiling: higher values are clamped unless its undocumented retry-watchdog
  mode is on. Measured against a local server that always returns 429: N
  retries meant N+1 requests, whether the value came from the shell or from
  `settings.local.json`. The wait between retries grows to about 36 s, so 15
  retries ride out about 6 minutes of rate limiting, against about 3 minutes
  for the default 10. Gateway cooldown 429s are answered locally and cost no
  upstream quota.
- Private profile: `timeout`/`request_timeout` raised to 1800 s and
  `API_TIMEOUT_MS=1800000`. At 600 s a slow turn timed out and the retry
  started over from scratch, so the session never progressed.
- The `verify.sh` template runs `pytest` (or `unittest`) when the project has
  `test_*.py` files but no runner config. Before this the golden repos
  verified nothing.
- `guard_bash.py` blocks `pip install --break-system-packages`.
- Routing rules: remove merged worktrees and branches; on failure, rerun the
  same brief after checking what already landed.
- `guard_agent.py`: write agents must be started with
  `run_in_background: false`. Parallel agents still run together when their
  Agent calls are in one message.
- New `text_toolcall.py` (Stop, SubagentStop): a last message that contains
  a tool call written as text is sent back once. It catches the transcript of
  the 2026-11-10 run that ended after one turn.
- `install.sh` also excludes `.codex/` and `.agents/` from git. Another agent
  tool on the test machine had copied these settings, gateway key included,
  into `.codex/config.toml`.

- Task 05's garbled final answer was produced by the `t-code` supervisor
  itself, not passed through from a tool: it wrapped the verifier's report in
  invented HTML and misspelled the path inside it. The code change was right
  and its check passed. It is a model-quality problem, which is why there is
  now per-request attribution (below).
- `litellm/route_logger.py` logs one line per request naming the real model
  behind the tier, with status, time, tokens and error, to
  `logs/routes.jsonl`. `scripts/route-stats.py` summarises it. Use it to find
  a deployment that misbehaves and to see which models use up the quota.

**Not tested**
- The new hooks in a live session: the daily free quota (1000 requests) ran
  out first. They are covered by unit tests and by the recorded transcript.
- Which `t-code` deployment writes tool calls as text: the Cohere model hit
  the daily cap before it could be checked on its own.
- `golden.sh` on the private profile.
- The `big_prompt` and `recall_mid` checks against live models, and how much
  of `t-long`'s 512K context is actually usable.
- Virtual keys with Postgres (`litellm/keys.md`).

Start with the "not tested" list when something misbehaves.

## Still to run

Building is finished. These checks are left because the daily free-model quota
(1000 requests) ran out on 2026-11-10. It resets at 00:00 UTC (05:30 in India).

1. Start the gateway, plug the machine in, then run `harness/pending-checks.sh`.
   It waits for the quota, then:
   - qualifies each real model behind the tiers on its own
   - runs `big_prompt` and `recall_mid` on `t-code` and `t-long`, then 200K
     tokens on `t-long` and 400K on the 512K model
   - runs `golden.sh`

   That is about 150 requests plus the golden tasks. Results go to
   `harness/results/pending-<time>/`.
2. In `litellm/config.public.yaml`, give the best-scoring model of each tier
   `order: 1` and drop any that fail `tool_roundtrip`. Put the real usable
   context of `t-long` into its `max_input_tokens`. Restart the gateway.
3. Run one parallel-worktree task in a test project. Two implementers with
   `isolation: worktree` and `run_in_background: false`, merged with
   `git merge`; see the 2026-11-10 notes above. Check that `text_toolcall.py`,
   `worktree_commit.py` and the foreground rule behave as their tests say.
4. Record the results in this section and in "Status".

## Layout

```
TEAM.md                     setup manual and usage guidelines for each teammate
install.sh                  per-project installer (--core, --force, --off, --on)
litellm/                    gateway configs (public, notrain), pools.json, pool guard, route logger, key policy
claude/
  settings.public.json      profile: env, permissions, sandbox, hooks
  settings.notrain.json
  agents/                   24 subagent definitions
  hooks/                    enforcement scripts + agent-scopes.json
  rules/                    supervisor routing policy
  commands/                 /triage-pr  /migrate-db  /release
  skills/sidecar-review/    second-opinion review through an external CLI
  verify.sh.template        becomes <project>/.claude/verify.sh
mcp/mcp.public.json         Context7 + GitHub (read-only), pinned
harness/                    qualify.py, golden.sh, pending-checks.sh, golden-tasks/, SCORING.md
scripts/                    ccr (setup, pools, up, down ...), pools, start-gateway, cc, budget-alert, route-stats, verify-profile, weekly-harness
tests/                      hook tests, pool guard and config tests
docs/                       ARCHITECTURE, RUNBOOK, SECURITY
```

## License

MIT
