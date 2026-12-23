# Team guide

How to set up claude-supervisor-router on your own machine, and how to use it
day to day. Everyone on the team runs their own copy: one gateway per laptop,
their own provider keys. Nothing is shared and nothing is installed globally.

The short version: clone, run `scripts/ccr setup` once, then type `ccr` in
any project folder.

For what it is and how it works, see `README.md` and `docs/ARCHITECTURE.md`.
When something breaks, see `docs/RUNBOOK.md`.

> **Unsupported configuration.** Anthropic does not support routing Claude
> Code to non-Claude models. A Claude Code update can break it at any time.
> `./install.sh <project> --off` always takes a project back to stock
> Claude Code.

## Platform

| | Status |
|---|---|
| macOS (Apple Silicon) | Tested end to end |
| Linux | Tested end to end on Ubuntu 24.04 (arm64, in a container on an Ubuntu 24.04 VM). Needs `bubblewrap` and `socat` for the sandbox, plus one AppArmor step on Ubuntu 23.10 and later (below). Other distributions: expected to work, not tested. |
| Windows | Not supported natively. WSL2 should behave like Linux (Claude Code's sandbox supports it); not tested. |

---

## Part 1: Setup (about 10 minutes, once per machine)

### 1. Install the prerequisites

macOS:
```bash
brew install uv jq git node
```

Linux (Debian/Ubuntu; on Fedora use `dnf` with the same package names):
```bash
sudo apt install jq git curl python3 nodejs lsof bubblewrap socat
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Ubuntu 23.10 and later: allow the sandbox once.** AppArmor stops
`bubblewrap` from creating the namespaces Claude Code's sandbox needs.
The router's settings make Claude Code refuse to start without a working
sandbox, so do this before `ccr setup` (it checks, and prints these same
commands if the sandbox is blocked):

```bash
sudo tee /etc/apparmor.d/bwrap > /dev/null <<'PROFILE'
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,
  include if exists <local/bwrap>
}
PROFILE
sudo systemctl reload apparmor
```

This is the profile from Claude Code's own sandboxing guide
(code.claude.com/docs/en/sandboxing). It needs `sudo`, so ask whoever
administers your machine if you do not have it.

You also need Claude Code 2.1.251 or later (`claude --version`) and
`python3` (tested with 3.14; the scripts use only the standard library).
`node` is only for the Context7 docs MCP server and Docker only for the
GitHub MCP server.

### 2. Clone and run setup

```bash
git clone https://github.com/energy-dust/claude-supervisor-router.git ~/claude-supervisor-router
~/claude-supervisor-router/scripts/ccr setup
```

The repository is private; ask for access if the clone fails.

`ccr setup` does the one-time work and tells you what it did:

1. checks that the tools above are installed and, on Linux, that the sandbox
   can start
2. creates `~/.config/claude-supervisor-router/gateway.env` (mode 600) with a
   gateway key, and offers to store an OpenRouter key (you can skip it)
3. links `ccr` into `~/.local/bin` (add that folder to your `PATH` if it says
   so)
4. runs the unit tests
5. starts the gateway on `127.0.0.1:4000` and sends a live tool call to each
   of the four tiers. Every line should say `pass`. The first start takes
   about 30 seconds while `uv` installs LiteLLM.

It is safe to run again at any time.

### 3. Add provider keys (optional, recommended)

The router works with **no keys at all**: two pools (Kilo and OVHcloud) are
anonymous. They are small and shared per IP address, so a team in one office
shares them. Each key you add is a separate allowance of your own:

```bash
ccr pools
```

lists every pool, whether its key is set, and where to get one. Put keys in
`~/.config/claude-supervisor-router/gateway.env`, one `NAME=value` per line,
then:

```bash
ccr down && ccr up      # the gateway reads keys at start
ccr pools --probe       # one tool call to every model you can now reach
```

- **OpenRouter** is the one to add first. Buy $10 of credit once: without it
  free models are capped at 50 requests a day instead of 1000. Under the
  account's privacy settings, leave "free endpoints that may train on
  prompts" off unless you only ever use public code.
- One account per provider per person. Do not create several accounts to
  multiply a free quota; that breaks the providers' terms.
- Use these keys **for the router only**, and do not `export` them in
  `.zshrc` or `.bashrc`. Everything on one key shares one cap.
- A model marked "unverified" in `litellm/config.public.yaml` has not been
  tested, because no key was available when it was written. If
  `ccr pools --probe` shows it failing, fix its ID there (see "Changing
  models" in `docs/RUNBOOK.md`) and tell the team.

### 4. Use it in a project

A *project* is any folder of your own code: usually a git repository, or a
subfolder of one. Never your home folder (`~/.claude` there is Claude Code's
global config; the installer refuses it).

```bash
cd ~/code/my-project
ccr
```

The first time in a project, `ccr` offers to install the router there. That
writes `.claude/` into that project only: 8 core agents, the hooks, the
routing policy and `settings.local.json` holding your gateway key. Git is
told to ignore the key file and local state. After that, `ccr` starts the
gateway if it is not running and launches Claude Code.

- The first launch asks whether you trust the folder. **"No, exit" is
  selected by default**; move to "Yes" before pressing Enter.
- `/status` should show `Anthropic base URL: http://127.0.0.1:4000` and
  `Model: t-code`.
- `/agents` should list triage, planner, scout, implementer, tester,
  debugger, reviewer and verifier.

### 5. Write the project's `verify.sh`

The Stop hook runs `~/code/my-project/.claude/verify.sh` after every session
that changed files, and will not let the session finish while it fails.
Claude Code is blocked from editing this file, so you edit it by hand. The
default runs `pytest` or `unittest` if it finds `test_*.py` files.

- Make it fast: under about 9 minutes, ideally under one.
- Run tests and lint, not long jobs.
- Use the project's virtualenv explicitly, for example
  `run .venv/bin/python -m pytest -q`.
- Install the project's dependencies **before** starting a session. Commands
  in the session run in a sandbox without network access, so `pip install`
  from inside a session fails.

### 6. Smoke test

1. Ask for a one-line change, such as fixing a typo. It should be done
   directly, with no agents, and the session should end without a
   `require-verify` error.
2. Ask for a small feature in 1 to 3 files. You should see scout,
   implementer, tester and verifier run. Check the result with `git diff`.

If both work, you are set up.

---

## Part 2: Usage guidelines

### What to use it for

| Good fit | Use with care | Do not use it for |
|---|---|---|
| Typos, renames, one-line fixes | Changes across several modules (L size): slow, and the result needs a careful review | Client, proprietary or unpublished code on the public profile |
| Features and bug fixes in 1 to 3 files (M size) | Algorithmic or numerical code (ML losses, RL advantage estimates, finance): write tests that check the math first | Long-running jobs (training, big builds) inside a session |
| Tests, refactors, plumbing, configs, docs | Parallel work in worktrees | Anything you will not review |

### Rules everyone follows

1. **Privacy.** The public profile sends code and prompts to free providers
   that may train on them. Use it only for open-source or throwaway code. For
   code that is merely not public, use the notrain profile (below). For
   client code or anything under a confidentiality agreement, run
   `ccr off .` and use stock Claude Code.
2. **Review the diff, not the summary.** Agent reports are often wrong about
   what they did. Read `git diff` (or `git log -p`) before keeping a change.
   The Stop hook re-runs `verify.sh`, but it only knows what your tests check.
3. **Give precise briefs.** "Edit `src/auth/session.py` only; done when
   `pytest tests/test_session.py` passes" works much better than "fix the
   login bug".
4. **Keep tasks small.** Split large work into M-size steps and run them one
   after another.
5. **Do not edit the guardrails from a session.** `.claude/hooks/`,
   `.claude/settings*.json` and `.claude/verify.sh` are edited by hand,
   outside Claude Code.
6. **Commit and push yourself.** Agents do not push, and may only commit
   inside their own worktrees. The supervisor commits only when you ask.
7. **Never commit secrets.** `gateway.env` lives outside every repository.
   Do not copy keys into project files, and do not paste them into prompts.

### Daily routine

```bash
cd ~/code/my-project
ccr                  # starts the gateway in the background if needed, then Claude Code
ccr status           # gateways, today's usage, whether this project has the router
ccr pools            # provider pools: keys, usage, what is blocked and until when
ccr off . / ccr on . # stock Claude Code here / router again
ccr stats            # requests and failures per pool and real model
ccr check            # quick live check of the four tiers (~8 requests)
ccr down             # stop the gateways
```

Without `ccr`: run `scripts/start-gateway.sh public` in one terminal, then
`scripts/cc.sh` from the project in another.

### Budget

- Capacity is the sum of the pools you have keys for. OpenRouter: 1000
  requests a day. Kilo: 200 an hour per IP address. OVHcloud: 2 a minute per
  model. The others publish little; `ccr pools` shows what each has served
  and what is blocked.
- Rough cost: S task 5 to 10 requests, M task 30 to 60, L task 100 to 300.
- When a pool's quota is spent the gateway moves that tier to the next pool
  by itself and stops asking the spent one until it resets (daily caps reset
  at 00:00 UTC, 05:30 in India). You will notice a different model answering,
  not an error. `ccr stats` shows which pool served what.
- The backup pools are not the same models. Quality can drop when a tier
  moves down its list, so read the diff more carefully late in a heavy day.
- Expect some rate-limited requests (429) on a busy day. Claude Code retries
  up to 15 times, covering about 6 minutes; you will see pauses, not failures.
- Do not paste long logs into a session. Every request resends the whole
  conversation, so summarise logs first.

### Parallel work

Only when two pieces of work touch different files. Ask the supervisor to
start the implementers **in one message**, each with
`isolation: "worktree"` and `run_in_background: false`, and to merge each
branch with `git merge`. The hooks enforce the details: agents stay in their
worktree, commit before they finish, and the Stop hook verifies every
worktree. Expect it to be slow (15 to 35 minutes for two small modules) and
check the merge with `git log --graph`.

### No-train profile (code that is not public)

The public profile uses pools that log prompts or train on them. The notrain
profile uses only pools that state they do not: OpenRouter (with its privacy
setting off for training endpoints), Cerebras and Cloudflare. It has no
keyless pool, so it needs at least an OpenRouter key.

```bash
ccr install ~/code/internal-project --profile notrain --core
~/claude-supervisor-router/scripts/verify-profile.sh ~/code/internal-project   # every line must say ok
cd ~/code/internal-project && ccr      # starts the notrain gateway on :4001
```

Be clear about what this is. Prompts still leave your machine. "No-train"
is each provider's published policy, not something the router can enforce,
and this profile has much less quota than the public one. There is no longer
a local-model profile. For client code or anything under a confidentiality
agreement, use stock Claude Code (`ccr off .`).

### Turning it off and on

```bash
./install.sh ~/code/my-project --off    # back to stock Claude Code in this project
./install.sh ~/code/my-project --on     # router again
```

Restart Claude Code after either.

### Updating

```bash
cd ~/claude-supervisor-router && git pull
python3 -m unittest discover -s tests
./install.sh ~/code/my-project --core --force   # refreshes hooks and settings; never replaces verify.sh
ccr down && ccr up                              # restart the gateway on the new config
```

### After every Claude Code update

One person checks before everyone upgrades:

```bash
python3 harness/qualify.py --models t-fast t-code t-reason t-long
harness/golden.sh 01-fix-failing-test
```

If either fails, hold the upgrade and use `--off` until it is fixed.

---

## Part 3: Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `cc: no .claude/settings.local.json here` | Not installed in this project | `install.sh <project> --core` |
| `cc: the gateway key is still a placeholder` | Installed before the gateway's first run | Run `start-gateway.sh` once, then `install.sh <project> --force` |
| `start-gateway: the notrain profile has no keyless pool` | No no-train key in `gateway.env` | Add `OPENROUTER_API_KEY=...` to it |
| A pool shows `key rejected` in `ccr pools` | Wrong or expired key | Fix it in `gateway.env`, then `ccr down && ccr up` |
| A pool shows `MISSING` | No key for it | Optional. `ccr pools` prints where to get one |
| `No deployments available` for a tier | Every pool for that tier is spent or resting | `ccr pools` shows until when. Add another pool's key, or wait |
| Long pauses, `429` in the gateway log | Rate limited, or the tier is cooling down | Wait; run fewer tasks at once. `route-stats.py` shows which model |
| `Rate limit exceeded: free-models-per-day` in the log | OpenRouter's daily cap reached | Nothing to do: the gateway uses the other pools until 00:00 UTC. Add the $10 credit if you have not |
| Session ends after one turn, the answer shows `<tool_call>` text | The model wrote its tool call as text | Usually caught by `text_toolcall.py`; otherwise ask again. If it keeps happening, check that model with `qualify.py` |
| `Error: sandbox required but unavailable` at launch (Linux) | AppArmor blocks bubblewrap, or `bubblewrap`/`socat` are missing | The AppArmor step in Part 1, then `ccr setup` again. This refusal is deliberate |
| `require-verify: .claude/verify.sh failed` | Your checks fail on the change | Let it fix the failure, or check `verify.sh` itself |
| `guard-write` / `guard-bash` / `guard-agent: blocked` | A rule stopped a risky action | Read the reason. It is usually right; change the brief, not the guard |
| `Claude requested permissions ... haven't granted it yet` in `-p` runs | Settings not installed, or an old install | `install.sh <project> --force` |

Something not listed: `docs/RUNBOOK.md`, then ask the team with the output
of `ccr pools`, `ccr stats` and the last lines of
`~/.config/claude-supervisor-router/logs/gateway-public.log`.
