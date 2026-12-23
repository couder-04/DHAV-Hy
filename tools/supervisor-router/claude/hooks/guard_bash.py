#!/usr/bin/env python3
"""PreToolUse hook for Bash.

Blocks (exit 2, reason on stderr) commands that are destructive, read
secrets, touch the guardrail files, or break a subagent's role limits.

Pattern matching on shell text can always be evaded. This catches honest
mistakes by weak models; the sandbox is the actual boundary.
"""
import os
import re
import sys

from _common import load_scopes, project_root, read_input, supervisor_delegated, worktree_of

FLAGS = re.I

# (pattern, reason) checked for every caller
ALWAYS = [
    (r"\b(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z|da|k)?sh\b", "piping a download into a shell"),
    (r"(^|[;&|]\s*)sudo\b", "sudo"),
    (r"--break-system-packages\b", "installing into the system Python (use a virtualenv)"),
    (r"\brm\s+(-[a-z]+\s+)*-[a-z]*[rf][a-z]*\s+(-[a-z]+\s+)*(--\s+)?(/|~|\$HOME|\$\{HOME\}|\.\.)(/?\*)?/?(\s|$)", "recursive delete of a root, home or parent directory"),
    (r"\bgit\s+push\b.*(\s--force\b|\s-f\b|\s--force-with-lease\b|\s\+\S)", "force push"),
    (r"\b(mkfs(\.\w+)?|shutdown|reboot|halt)\b", "system-level command"),
    (r"\bdd\b.*\bof=/dev/", "raw write to a device"),
    (r"\bchmod\s+(-[a-z]+\s+)*-?[a-z]*R[a-z]*\s+0?777\b", "chmod -R 777"),
    (r":\(\)\s*\{", "fork bomb"),
    (r"(^|[;&|]\s*)(printenv|env)\s*($|[|>;&])", "dumping the environment (it holds keys)"),
    (r"\$\{?(ANTHROPIC_AUTH_TOKEN|LITELLM_MASTER_KEY|OPENROUTER_API_KEY|GEMINI_API_KEY|GROQ_API_KEY|GITHUB_PAT|GITHUB_PERSONAL_ACCESS_TOKEN)\b", "reading a key from the environment"),
    (r"\.claude/(hooks|state)(/|\b)", "touching guardrail files"),
    (r"\.claude/settings(\.local)?\.json", "touching guardrail files"),
    (r"(\.ssh/|\.aws/credentials|\bid_(rsa|ed25519|ecdsa)\b|gateway\.env\b)", "reading credentials"),
]

SECRET_ENV = re.compile(r"(^|[\s/'\"=])\.env(\.[\w.-]+)?(?=$|[\s'\";|&)])")
ENV_TEMPLATES = (".env.example", ".env.sample", ".env.template", ".env.dist")

VERIFY_WRITE = re.compile(r"(>|\bsed\s+-i|\bperl\s+-[a-z]*i|\btee\b|\bmv\b|\bcp\b|\brm\b|\bchmod\b|\btruncate\b)", FLAGS)

# extra limits for any subagent
SUBAGENT = [
    (r"\bgit\s+push\b", "pushing (the supervisor or a human pushes)"),
    (r"\bgit\s+reset\s+--hard\b", "git reset --hard"),
    (r"\bgit\s+clean\s+-[a-z]*f", "git clean -f"),
    (r"\bgit\s+(checkout|restore)\s+(--\s+)?\.(\s|$)", "discarding all working-tree changes"),
]

# extra limits for agents listed as read_only in agent-scopes.json
READ_ONLY = [
    (r"\bgit\s+(commit|add|rm|mv|reset|checkout|switch|restore|clean|rebase|merge|stash|apply|am|cherry-pick|revert|tag\s+-[ad]|branch\s+-[dDmM])\b", "changing git state"),
    (r"\bsed\s+(-[a-z]+\s+)*-[a-z]*i", "editing files in place"),
    (r"\bperl\s+(-[a-z]+\s+)*-[a-z]*i", "editing files in place"),
    (r"(^|[;&|]\s*)(rm|mv|truncate)\s", "removing or moving files"),
    (r"(^|[;&|]\s*)(cp|install|dd)\s", "writing or copying files"),
    (r"\btee\b", "writing files with tee"),
]

QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
REDIRECT = re.compile(r"(?<![<>&])\d?>>?\s*(?!&)([^\s;|&)]+)")
SAFE_TARGET = re.compile(r"^(/dev/null|/dev/std(out|err)|/tmp/|/private/tmp/|\$TMPDIR|\$\{TMPDIR\})")
HEREDOC = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")
TEE_ARGS = re.compile(r"\btee\b([^;|&]*)")
COPY_ARGS = re.compile(r"(?:^|[;&|]\s*)(?:cp|mv|install)\s+([^;|&]*)")
WORKTREE_PREFIX = re.compile(r"^\.claude/worktrees/[^/]+/")


def safe_target(target, data):
    """A scratch destination (null device, temp folder) that is not inside the
    project. On Linux a project can itself live under /tmp; its files are
    project files, not scratch."""
    if not SAFE_TARGET.match(target):
        return False
    if target.startswith(("/dev/", "$")):
        return True
    root = os.path.realpath(project_root(data))
    path = os.path.realpath(target)
    return not (path == root or path.startswith(root + os.sep))


def strip_heredocs(command):
    """Drop heredoc bodies: their text is data, not shell."""
    kept, delimiter = [], None
    for line in command.split("\n"):
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        kept.append(line)
        match = HEREDOC.search(line)
        if match:
            delimiter = match.group(1)
    return "\n".join(kept)


def write_targets(command):
    """Files a command writes through redirects, tee, cp, mv or install."""
    shell = QUOTED.sub("''", strip_heredocs(command))
    targets = [m.group(1) for m in REDIRECT.finditer(shell)]
    for match in TEE_ARGS.finditer(shell):
        targets += [t for t in match.group(1).split() if not t.startswith("-")]
    for match in COPY_ARGS.finditer(shell):
        args = [t for t in match.group(1).split() if not t.startswith("-")]
        if len(args) >= 2:
            targets.append(args[-1])
    return targets


def scoped_path(target, data):
    """Target as a project-relative path, or None when it is outside the project."""
    cwd = os.path.realpath(data.get("cwd") or os.getcwd())
    root = project_root(data)
    path = os.path.realpath(os.path.join(cwd, os.path.expanduser(target)))
    if not (path == root or path.startswith(root + os.sep)):
        return None
    return WORKTREE_PREFIX.sub("", os.path.relpath(path, root).replace(os.sep, "/"))


def deny(reason):
    print("guard-bash: blocked (%s)." % reason, file=sys.stderr)
    sys.exit(2)


def main():
    data = read_input()
    command = (data.get("tool_input") or {}).get("command") or ""
    if not command.strip():
        return

    for pattern, reason in ALWAYS:
        if re.search(pattern, command, FLAGS):
            deny(reason)

    for match in SECRET_ENV.finditer(command):
        token = ".env" + (match.group(2) or "")
        if token not in ENV_TEMPLATES:
            deny("touching %s, which holds secrets" % token)

    if ".claude/verify.sh" in command and VERIFY_WRITE.search(command):
        deny("modifying .claude/verify.sh; a human edits it")

    agent = data.get("agent_type")
    if not agent:
        if supervisor_delegated(data):
            for target in write_targets(command):
                if not safe_target(target, data) and scoped_path(target, data) is not None:
                    deny("this task is delegated, so the supervisor does not write %s itself; "
                         "brief the implementer instead" % target)
        return

    for pattern, reason in SUBAGENT:
        if re.search(pattern, command, FLAGS):
            deny("%s is not allowed for subagents" % reason)

    # An agent in a worktree writes only inside that worktree.
    cwd = os.path.realpath(data.get("cwd") or os.getcwd())
    tree = worktree_of(cwd, project_root(data))
    if tree:
        for target in write_targets(command):
            if safe_target(target, data):
                continue
            path = os.path.realpath(os.path.join(cwd, os.path.expanduser(target)))
            if scoped_path(target, data) is not None and not (path == tree or path.startswith(tree + os.sep)):
                deny("you are working in the worktree %s; write inside it, not to %s" % (tree, target))

    # Commits in the main tree belong to the user (the supervisor commits
    # when asked). Agents in a worktree commit so their branch can be merged.
    if re.search(r"\bgit\s+commit\b", command, FLAGS):
        cwd = os.path.realpath(data.get("cwd") or os.getcwd())
        worktrees = os.path.join(project_root(data), ".claude", "worktrees") + os.sep
        if not cwd.startswith(worktrees):
            deny("subagents do not commit in the main tree. Leave the change "
                 "uncommitted and report it; the supervisor commits when the user asks")

    if agent in load_scopes().get("read_only", []):
        for pattern, reason in READ_ONLY:
            if re.search(pattern, command, FLAGS):
                deny("the %s agent is read-only: %s" % (agent, reason))
        unquoted = QUOTED.sub("''", strip_heredocs(command))
        for match in REDIRECT.finditer(unquoted):
            if not safe_target(match.group(1), data):
                deny("the %s agent is read-only: writing to %s" % (agent, match.group(1)))

    # Agents with a write scope get the same scope for shell writes as
    # guard_write.py gives them for Write and Edit.
    patterns = load_scopes().get("write_patterns", {}).get(agent)
    if patterns:
        for target in write_targets(command):
            if safe_target(target, data):
                continue
            rel = scoped_path(target, data)
            if rel is None or not any(re.search(p, rel) for p in patterns):
                deny("the %s agent may not write %s. It is outside this role's scope" % (agent, target))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # fail closed, and say why
        deny("hook error (%s: %s)" % (type(exc).__name__, exc))
