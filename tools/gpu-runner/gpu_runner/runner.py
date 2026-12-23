"""Turn a job into something that runs on a server, then watch it. Never touches anything but its own folder."""
import json
import shlex

from .twogpu import gpus_for
from .jobs import OOM_WORDS

CONFLICT = 75       # another job took the GPU between the check and the launch
RUN_SH = r"""#!/bin/bash
# Written by gpu-runner for {job_id}. Everything stays inside this folder.
WS="$HOME/{root}/{job_id}"
T="$HOME/{root}/tools/mamba/envs/tools/bin"
export PATH="$HOME/{root}/tools/envs/train/bin:$T:$PATH" TMPDIR="$WS/tmp" PYTHONUNBUFFERED=1 MUJOCO_GL=egl XTERRA_JOB={job_id} XTERRA_OUT="$WS/out"
export DHAV_ASSETS_DIR="$HOME/{root}/tools/src/dark/xterra_loco/mjlab/assets/dhav1w"
export XTERRA_BOTS={bots}
export UV_CACHE_DIR="$HOME/{root}/tools/uv-cache" PIP_CACHE_DIR="$HOME/{root}/tools/pip-cache"
{cuda}
{gpu_env}
cd "$WS/code" || exit 1
{monitor}
# Largest VRAM this job and all its child processes use, sampled every 20 s. A job's children may start their
# own sessions, so this follows the process tree. Where MIG hides processes, it reads the slice's own memory.
( peak=0; root=$$; while sleep "${{XTERRA_SAMPLE_EVERY:-20}}"; do
    kids=$(ps -e -o pid=,ppid= | awk -v r="$root" 'BEGIN {{ s[r]=1 }} {{ p[$1]=$2 }} END {{ do {{ c=0; for (k in p) if (!(k in s) && (p[k] in s)) {{ s[k]=1; c=1 }} }} while (c); for (k in s) print k }}')
    now=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F, -v list="$(echo $kids)" 'BEGIN {{ n=split(list,a," "); for (i=1;i<=n;i++) m[a[i]]=1 }} ($1+0) in m {{ t+=$2 }} END {{ print t+0 }}')
    if [ "${{now:-0}}" -gt "$peak" ]; then peak=$now; echo "$peak" > "$WS/peak_vram_mib"; fi
  done ) &
SAMPLER=$!
START=$(date +%s)
{launch}
kill "$SAMPLER" $MONITOR 2>/dev/null
REASON=ok; [ "$RC" -ne 0 ] && REASON=failed
tail -n 400 "$WS/train.log" | grep -qE '{oom}' && [ "$RC" -ne 0 ] && REASON=oom
PEAK=$(cat "$WS/peak_vram_mib" 2>/dev/null || echo 0)
GPUJSON=""
if [ -s "$WS/gpu_usage.csv" ]; then
  GPUJSON=", \"gpu_util\": {{$(awk -F, '{{ s[$2]+=$3; n[$2]++ }} END {{ c=0; for (g in s) {{ printf "%s\"%s\": %.1f", (c++ ? ", " : ""), g, s[g]/n[g] }} }}' "$WS/gpu_usage.csv")}}"
fi
printf '{{"exit": %s, "reason": "%s", "wall_s": %s, "peak_vram_gib": %s%s}}\n' "$RC" "$REASON" "$(( $(date +%s) - START ))" \
  "$(awk -v p="$PEAK" 'BEGIN {{ printf "%.1f", p/1024 }}')" "$GPUJSON" > "$WS/result.json.part"
mv -f "$WS/result.json.part" "$WS/result.json"
exit "$RC"
"""


def workspace(srv, job_id):
    return f"{srv['root']}/{job_id}"


LAUNCH_ONE = """trap 'kill -TERM "$CHILD" 2>/dev/null' TERM INT
( {setup}{command} ) >> "$WS/train.log" 2>&1 &
CHILD=$!
wait "$CHILD"; RC=$?"""

# Two pipelines on the node's two GPUs. Each has its own output folder and log; train.log gets both, tagged [a] and [b].
LAUNCH_PAIR = r"""IFS=, read -r -a GPUS <<< "${{CUDA_VISIBLE_DEVICES:-0,1}}"
mkdir -p "$XTERRA_OUT/pipe_a" "$XTERRA_OUT/pipe_b"; : > "$WS/train_a.log"; : > "$WS/train_b.log"
( for p in a b; do eval "off_$p=0"; done
  merge() {{ for p in a b; do f="$WS/train_$p.log"; eval "o=\$off_$p"; sz=$(wc -c < "$f")
      if [ "$sz" -gt "$o" ]; then tail -c +$((o+1)) "$f" | sed "s/^/[$p] /" >> "$WS/train.log"; eval "off_$p=$sz"; fi; done; }}
  while [ ! -f "$WS/.pipes_done" ]; do sleep "${{XTERRA_MERGE_EVERY:-5}}"; merge; done; merge ) &
MERGER=$!
trap 'kill -TERM "$CHILD" "$CHILD2" 2>/dev/null' TERM INT
( export CUDA_VISIBLE_DEVICES="${{GPUS[0]:-0}}" XTERRA_OUT="$XTERRA_OUT/pipe_a" XTERRA_PIPELINE=a; {setup}{command} ) >> "$WS/train_a.log" 2>&1 &
CHILD=$!
( export CUDA_VISIBLE_DEVICES="${{GPUS[1]:-1}}" XTERRA_OUT="$XTERRA_OUT/pipe_b" XTERRA_PIPELINE=b; {setup}{command2} ) >> "$WS/train_b.log" 2>&1 &
CHILD2=$!
wait "$CHILD"; RC=$?
wait "$CHILD2"; RC2=$?
[ "$RC" -eq 0 ] && RC=$RC2
touch "$WS/.pipes_done"; wait "$MERGER" """

# Samples both GPUs every 30 s. A GPU under 5 % busy for 10 samples in a row (after a 5 minute start-up) gets a warning in train.log.
MONITOR = r"""( rm -f "$WS/gpu_idle"; : > "$WS/gpu_usage.csv"; declare -a idle=(0 0); t0=$(date +%s)
  while sleep "${{XTERRA_GPU_EVERY:-30}}"; do
    while IFS=', ' read -r i u m; do
      echo "$(date +%s),$i,$u,$m" >> "$WS/gpu_usage.csv"
      if [ "${{u:-0}}" -lt 5 ] && [ $(( $(date +%s) - t0 )) -ge "${{XTERRA_GPU_GRACE:-300}}" ]; then idle[$i]=$(( ${{idle[$i]:-0}} + 1 )); else idle[$i]=0; fi
      if [ "${{idle[$i]}}" -eq "${{XTERRA_GPU_IDLE_SAMPLES:-10}}" ]; then
        echo "[xterra] GPU $i has been idle (under 5 % busy) for a while. This node was given to the job with both GPUs: use both." >> "$WS/train.log"; touch "$WS/gpu_idle"; fi
    done < <(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null)
  done ) &
MONITOR=$!"""


def render_run(job, srv, cuda=""):
    card = job["card"]
    setup = f"{card['setup']} && " if card.get("setup") else ""
    n = gpus_for(card, srv) if srv.get("kind") == "slurm" else int(card.get("gpus", 1) or 0)
    mode = card.get("gpu_mode") if n >= 2 else None
    gpu_env = (f"export XTERRA_NUM_GPUS={n} XTERRA_GPU_MODE={mode or 'single'}\n"
               f"export XTERRA_GPU_IDS=\"${{CUDA_VISIBLE_DEVICES:-0,1}}\"") if n >= 2 else f"export XTERRA_NUM_GPUS={n}"
    launch = LAUNCH_PAIR if mode == "pair" else LAUNCH_ONE
    # The monitor only runs where a job must keep two GPUs busy; MONITOR must exist for the final kill either way.
    monitor = MONITOR.format() if n >= 2 else "MONITOR="
    text = RUN_SH.format(job_id=job["id"], root=srv["root"], cuda=cuda, gpu_env=gpu_env, monitor=monitor, launch="{launch}",
                         setup=setup, command=card["command"], oom=OOM_WORDS,
                         bots=job.get("bots") or (card.get("bots") if isinstance(card.get("bots"), int) else ""))
    return text.replace("{launch}", launch.format(setup=setup, command=card["command"], command2=card.get("command2", "")))


def time_limit(card, srv):
    """Three times the estimate plus 15 minutes, within what the server allows."""
    minutes = int(float(card.get("est_hours") or 1) * 180) + 15
    if srv.get("max_hours"):
        minutes = min(minutes, int(float(srv["max_hours"]) * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def render_sbatch(job, srv, slot):
    card = job["card"]
    gpus = gpus_for(card, srv) if slot.slot != "cpu" else int(card.get("gpus", 1) or 1)
    ws = workspace(srv, job["id"])
    cpus = int(card.get("cpus") or srv.get("cpus_per_gpu") or 8) * gpus
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job['id']}", f"#SBATCH --partition={srv.get('partition', 'gpu')}",
             "#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpus}",
             f"#SBATCH --time={time_limit(card, srv)}", f"#SBATCH --output=%x.slurm.log", "#SBATCH --signal=B:TERM@120"]
    if slot.slot == "cpu":
        lines[2] = f"#SBATCH --partition={srv.get('cpu_partition') or srv.get('partition', 'gpu')}"
        lines[5] = f"#SBATCH --cpus-per-task={int(card.get('cpus') or 8)}"
    elif slot.slot.startswith("mig:"):
        lines.append(f"#SBATCH --gres={slot.slot}:{gpus}")
    else:
        lines += [f"#SBATCH --gres=gpu:{gpus}", f"#SBATCH --nodelist={slot.slot}"]
        if gpus >= 2:
            lines.append("#SBATCH --exclusive")       # both GPUs of the node, with all its CPUs and memory
        if srv.get("reservation") and slot.slot in (srv.get("reservation_nodes") or []):
            lines.append(f"#SBATCH --reservation={srv['reservation']}")      # only on the team's reserved nodes
    if srv.get("mem"):
        lines.append(f"#SBATCH --mem={srv['mem']}")
    if job.get("submit_token"):         # lets the bridge recognise this submission in SLURM after a lost connection
        lines.append(f"#SBATCH --comment={job['submit_token']}")
    lines.append(f'exec bash "$HOME/{ws}/run.sh"')
    return "\n".join(lines) + "\n"


def _cpu_launch(job, srv):
    ws = workspace(srv, job["id"])
    return f"""
cd "$HOME" || exit 1
( cd "{ws}" && exec setsid nohup bash run.sh ) > /dev/null 2>&1 < /dev/null &
echo $! > "$HOME/{ws}/pid"
cat "$HOME/{ws}/pid"
"""


def _direct_launch(job, srv, slot, need):
    """Re-check under a lock: the GPU may have filled up since the plan, and jobs started
    moments ago have not allocated their memory yet, so their reservations count too."""
    ws, g = workspace(srv, job["id"]), slot.slot
    margin = float(srv.get("margin_gib", 2))
    need_mib = int((need or 0) * 1024)
    r = srv["root"]
    return f"""
cd "$HOME" || exit 1
mkdir -p "{r}/.locks/gpu{g}"
exec 9>"{r}/.locks/gpu{g}.lock"; flock -w 30 9 || exit {CONFLICT}
find "{r}/.locks/gpu{g}" -type f -mmin +10 -delete
free=$(nvidia-smi -i {g} --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
held=$(cat "{r}"/.locks/gpu{g}/* 2>/dev/null | awk '{{s+=$1}} END {{print s+0}}')
if [ $(( free - held )) -lt $(( {need_mib} + {int(margin * 1024)} )) ]; then echo "free=$free held=$held"; exit {CONFLICT}; fi
echo {need_mib} > "{r}/.locks/gpu{g}/{job['id']}"
( cd "{ws}" && exec setsid nohup bash run.sh ) > /dev/null 2>&1 < /dev/null 9>&- &
echo $! > "$HOME/{ws}/pid"
cat "$HOME/{ws}/pid"
"""


def prepare(job, srv, transport, code_dir, cuda=""):
    ws = workspace(srv, job["id"])
    rc, _, err = transport.sh(f'cd "$HOME" && mkdir -p {shlex.quote(ws)}/code {shlex.quote(ws)}/out {shlex.quote(ws)}/tmp')
    if rc != 0:
        raise RuntimeError(f"could not create the job folder: {err.strip()}")
    transport.upload(code_dir, ws + "/code")
    transport.put(ws + "/run.sh", render_run(job, srv, cuda).encode())


def launch(job, srv, transport, slot, need):
    """Start the job. Returns {'state': ...}. A GPU that filled up meanwhile returns state 'conflict'."""
    ws = workspace(srv, job["id"])
    if srv["kind"] == "direct":
        script = _cpu_launch(job, srv) if slot.slot == "cpu" else _direct_launch(job, srv, slot, need)
        rc, out, err = transport.sh(script)
        if rc == CONFLICT:
            return {"state": "conflict", "note": f"GPU {slot.slot} filled up: {out.strip()}"}
        if rc != 0:
            raise RuntimeError(err.strip() or out.strip())
        return {"state": "running", "pid": out.strip().splitlines()[-1], "server": srv["name"], "slot": slot.slot}
    transport.put(ws + "/job.sbatch", render_sbatch(job, srv, slot).encode())
    token = job.get("submit_token")
    if token:
        # One round trip that can safely be repeated: if a job with this token already exists, report it and do not submit again.
        script = f'cd "$HOME/{ws}" || exit 1\n{_find_slurm_job(token, strict=False)}[ -n "$id" ] || id=$(sbatch --parsable job.sbatch | cut -d";" -f1)\n[ -n "$id" ] && echo "$id"'
    else:
        script = f'cd "$HOME/{ws}" && sbatch --parsable job.sbatch'
    rc, out, err = transport.sh(script, retry=bool(token))
    if rc != 0 or not out.strip():
        raise RuntimeError(err.strip() or out.strip() or "SLURM gave no job number")
    return {"state": "running", "slurm_id": out.strip().splitlines()[-1].split(";")[0], "server": srv["name"], "slot": slot.slot}


def _find_slurm_job(token, strict):
    """Shell that sets $id to the SLURM job carrying this submission token, if any. With strict, a failed squeue or sacct
    exits 7, because an empty answer from a broken query must never be read as 'no such job'."""
    fail = 'exit 7' if strict else 'true'
    return (f'out=$(squeue -u "$USER" -h -o "%i|%k") || {{ echo "squeue failed" >&2; exit 7; }}\n'
            f'id=$(printf "%s\\n" "$out" | awk -F"|" -v t="{token}" \'$2==t {{print $1; exit}}\')\n'
            f'if [ -z "$id" ]; then out=$(sacct -S now-3days -X -n -P -o JobID,Comment) || {{ echo "sacct failed" >&2; {fail}; }}\n'
            f'id=$(printf "%s\\n" "$out" | awk -F"|" -v t="{token}" \'$2==t {{print $1; exit}}\'); fi\n')


def reconcile(job, srv, transport):
    """After an unconfirmed submission: did it reach the server? Returns the fields to record if it did (a SLURM id or a pid),
    None if it is certain it did not. Raises when it cannot find out, and then the job must not be submitted again."""
    if srv["kind"] == "direct":
        pid = started_anyway(job, srv, transport)
        return {"pid": pid, "server": srv["name"], "slot": job.get("slot")} if pid else None
    token = job.get("submit_token")
    if not token:
        return None
    rc, out, err = transport.sh(f'{_find_slurm_job(token, strict=True)}echo "FOUND:$id"')
    if rc != 0 or "FOUND:" not in out:
        raise RuntimeError(err.strip() or "could not ask SLURM whether the job was submitted")
    found = out.rsplit("FOUND:", 1)[-1].strip()
    return {"slurm_id": found, "server": srv["name"], "slot": job.get("slot")} if found else None


def started_anyway(job, srv, transport):
    """After a launch error: is the job running regardless? Returns its pid, so it is followed and not started twice."""
    if srv["kind"] != "direct":
        return None
    rc, out, _ = transport.sh(f'p=$(cat "$HOME/{workspace(srv, job["id"])}/pid" 2>/dev/null) && kill -0 "$p" 2>/dev/null && echo "$p"')
    return out.strip() if rc == 0 and out.strip().isdigit() else None


def _result(srv, transport, job):
    rc, out, _ = transport.sh(f'cat "$HOME/{workspace(srv, job["id"])}/result.json" 2>/dev/null')
    try:
        return json.loads(out) if rc == 0 and out.strip() else None
    except ValueError:
        return None


def poll(job, srv, transport):
    """Current state of a running job: {'state': ..., 'note': ..., 'result': ...}."""
    result = _result(srv, transport, job)
    if result:
        state = {"ok": "done", "oom": "oom"}.get(result.get("reason"), "failed")
        note = ""
        if state == "oom":
            note = "ran out of GPU memory; the card needs fewer bots or a bigger GPU"
        elif state == "failed":
            note = f"exit {result.get('exit')}; see train.log"
        return {"state": state, "note": note, "result": result}
    if job.get("slurm_id"):
        rc, out, _ = transport.sh(f"sacct -j {job['slurm_id']} -n -X -P -o State,ExitCode,Reason")
        fields = (out.strip().splitlines() or [""])[0].split("|")
        st = fields[0].split(" ")[0]
        if st in ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "COMPLETING", "CONFIGURING", ""):
            reason = fields[2] if len(fields) > 2 and st == "PENDING" else ""
            return {"state": "pending" if st == "PENDING" else "running", "note": reason}
        if st == "COMPLETED":   # a shared disk can show result.json a moment after SLURM has finished
            return {"state": "done", "note": ""}
        return {"state": "cancelled" if st.startswith("CANCELLED") else "failed", "note": f"SLURM says {st}"}
    if job.get("pid"):
        rc, _, _ = transport.sh(f"kill -0 {int(job['pid'])} 2>/dev/null")
        if rc == 0:
            return {"state": "running", "note": ""}
        return {"state": "failed", "note": "the process ended without writing a result"}
    return {"state": job["state"], "note": job.get("note", "")}


def cancel(job, srv, transport):
    if job.get("slurm_id"):
        return transport.sh(f"scancel {job['slurm_id']}")[0] == 0
    if job.get("pid"):
        return transport.sh(f"kill -TERM -{int(job['pid'])} 2>/dev/null || kill -TERM {int(job['pid'])} 2>/dev/null")[0] == 0
    return True


def release_gpu_hold(job, srv, transport):
    if job.get("pid") and job.get("slot") not in (None, "cpu"):
        transport.sh(f'rm -f "$HOME/{srv["root"]}/.locks/gpu{job["slot"]}/{job["id"]}"')


def tail_command(job, srv, lines=40, follow=False):
    path = f'"$HOME/{workspace(srv, job["id"])}/train.log"'
    return f"tail -n {int(lines)} {'-F' if follow else ''} {path}".replace("  ", " ")
