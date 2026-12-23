"""Single-network training: smoke test, three PPO stages (driver, distillation, stops and turns), then the finishing script that judges every
candidate as the plain network it is and writes final/final.pt with an honest report. Default is inspection; --go starts work.

No dependency installation, deletion, Slurm bypass, gearbox, clock or hold at deploy.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
SPRINT = HERE.parent
ROOT = SPRINT.parent


def run(cmd, env, log=None, timeout=None):
    print('+', ' '.join(map(str, cmd)), flush=True)
    if log is None:
        subprocess.run(list(map(str, cmd)), cwd=SPRINT, env=env, check=True, timeout=timeout)
    else:
        with open(log, 'x') as f:
            subprocess.run(list(map(str, cmd)), cwd=SPRINT, env=env, stdout=f, stderr=subprocess.STDOUT,
                           check=True, timeout=timeout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--go', action='store_true')
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--iterations', type=int, default=7000)
    p.add_argument('--envs', type=int, default=8192)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--smoke-iterations', type=int, default=20)
    p.add_argument('--max-smoke-fall', type=float, default=0.5)
    p.add_argument('--min-smoke-speed', type=float, default=3.5)
    p.add_argument('--checkpoint', type=Path, default=HERE/'recovery_assets'/'d2m_model_1500.pt')
    p.add_argument('--teacher', type=Path, default=SPRINT/'h100'/'g3_low.pt', help='stateless low-speed network copied below 4.02 m/s')
    p.add_argument('--out', type=Path, required=True, help='New output folder inside this bundle')
    p.add_argument('--hours', type=float, default=36., help='Total training wall budget, excluding evaluation')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--episodes', type=int, default=12)
    p.add_argument('--save-interval', type=int, default=125)
    p.add_argument('--auto-iterations', action='store_true', help='size --iterations from the measured smoke speed so all three stages fit in --hours')
    p.add_argument('--distill-samples', type=int, default=0, help='teacher labels per rollout (0: 32768 scaled by envs/8192)')
    p.add_argument('--train-threads', type=int, default=1, help='CPU threads for the training process (the CPU teacher)')
    a = p.parse_args()
    out = a.out.resolve()
    out.relative_to(ROOT)
    if out.exists():
        raise FileExistsError('Use a new output folder; existing runs are never overwritten')
    if a.iterations < 3 or a.envs < 1 or a.smoke_iterations < 1 or a.hours <= 0:
        raise ValueError('Positive budgets required (iterations at least 3)')
    if not (math.isfinite(a.max_smoke_fall) and 0 <= a.max_smoke_fall <= 1 and
            math.isfinite(a.min_smoke_speed) and a.min_smoke_speed > 0):
        raise ValueError('Finite, valid motion-smoke thresholds are required')
    checkpoint = a.checkpoint.resolve(strict=True)
    print(f'Plan: {a.envs} robots; {a.iterations} additional PPO iterations; seed {a.seed}; checkpoint {checkpoint.name}')
    teacher = a.teacher.resolve(strict=True)
    print(f'Single trained policy export; the low-speed network {teacher.name} is only a distillation teacher. No outcome guarantee.')
    if not a.go:
        print('Check only. Add --go to run the preflight, short GPU smoke and training.')
        return 0
    out.mkdir(parents=True, exist_ok=False)
    cache = out/'cache'
    for d in ('tmp','cuda','jax','mpl'):
        (cache/d).mkdir(parents=True)
    e = dict(os.environ, ROBOT_ROOT=str(ROOT), TMPDIR=str(cache/'tmp'), CUDA_CACHE_PATH=str(cache/'cuda'),
             JAX_COMPILATION_CACHE_DIR=str(cache/'jax'), MPLCONFIGDIR=str(cache/'mpl'),
             PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
             XLA_PYTHON_CLIENT_PREALLOCATE='false', TORCH_MEM_FRACTION=os.environ.get('TORCH_MEM_FRACTION','0.22'),
             PYTHONPATH=str(SPRINT/'h100'/'envsuite_pkg'), MUJOCO_GL='egl')
    e.pop('SPRINT_CFG', None)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('No visible CUDA device. Training has not started.')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Choose exactly one permitted GPU/slice with CUDA_VISIBLE_DEVICES')
    free,total = torch.cuda.mem_get_info()
    if free < max(9.0, 17.0*a.envs/8192)*2**30:
        raise RuntimeError(f'Not enough free VRAM ({free/2**30:.1f} GiB). Nothing else will be stopped.')
    print(f'Visible GPU: {torch.cuda.get_device_name(0)}, {free/2**30:.1f}/{total/2**30:.1f} GiB free')
    from final_plan import config
    plan = dict(vars(a), checkpoint=str(checkpoint), out=str(out),
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (out/'plan.json').write_text(json.dumps(plan, default=str, indent=2))
    cfg = out/'smoke_cfg.json'
    # Test deployment's phase path in the initial flat recovery curriculum;
    # don't confuse an untrained final-terrain challenge with software validity.
    smoke_config=config(checkpoint,0)
    smoke_config['CLOSED_FRAC']=1.0
    distill_samples=a.distill_samples or int(32768*max(1,a.envs)/8192)
    smoke_config['DISTILL_MAX_SAMPLES']=distill_samples
    cfg.write_text(json.dumps(smoke_config,indent=2))
    e['SPRINT_CFG'] = str(cfg)
    cpu = dict(e, JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
    clean = {k: v for k, v in cpu.items() if k != 'SPRINT_CFG'}    # the self-test checks the code with default settings, not the training config
    run([sys.executable,SPRINT/'selftest.py'],clean)      # gait, export, environment, PPO, the driver and the distillation layout
    run([sys.executable,SPRINT/'test_recovery.py'],cpu)
    run([sys.executable,HERE/'preflight_recovery.py','--checkpoint',checkpoint,'--out',out/'preflight'],cpu)
    smoke = dict(e)
    smoke.pop('JAX_PLATFORMS',None)
    t=str(max(1,a.train_threads))
    smoke.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t)
    run([sys.executable,'-c',"import jax; print('JAX devices:',jax.devices()); assert jax.default_backend()=='gpu', 'JAX is not using the selected GPU'"],smoke)
    start = time.monotonic()
    run([sys.executable,SPRINT/'train.py','--run_name','smoke','--logdir',out,
         '--num_envs',a.envs,'--max_iterations',a.smoke_iterations,'--seed',a.seed,
         '--warm_start',checkpoint,'--anchor_path',ROOT/'submission'/'final_weights.pt','--teacher_path',teacher,
         '--level_start','1.0','--save_interval',a.smoke_iterations,'--screen','0'],smoke,out/'smoke.log',1800)
    # Reject corrupt metrics/artifacts before launching thousands of iterations.
    import csv
    rows = list(csv.DictReader((out/'smoke'/'metrics.csv').open()))
    for row in rows:
        for k,v in row.items():
            if k != 'top_vx' and not math.isfinite(float(v)):
                raise RuntimeError(f'Nonfinite smoke metric {k}: {v}')
    tail=rows[-min(5,len(rows)):]
    fall=sum(float(r['fall_sprint']) for r in tail)/len(tail)
    speeds=[float(r['top_vx']) for r in tail if math.isfinite(float(r['top_vx']))]
    cruise=sum(speeds)/len(speeds) if speeds else 0.0
    if fall>a.max_smoke_fall or cruise<a.min_smoke_speed:
        raise RuntimeError(f'Motion smoke deteriorated: tail fall={fall:.3f}, cruise={cruise:.2f}; long run blocked')
    pol = torch.jit.load(str(out/'smoke'/f'policy_{a.smoke_iterations}.pt'),map_location='cpu')
    with torch.no_grad():
        value = pol(torch.zeros(1,600))
        if value.shape != (1,16) or not torch.isfinite(value).all():
            raise RuntimeError('GPU smoke export failed')
    (out/'SMOKE_PASSED.json').write_text(json.dumps(dict(iterations=len(rows),envs=a.envs,
                      elapsed_s=time.monotonic()-start,tail_fall=fall,tail_cruise_mps=cruise,
                      note='Software and coarse motion-health checks; not benchmark acceptance'),indent=2))
    if a.smoke_only:
        print(f'Software/GPU smoke passed. Results: {out}. No long training started.')
        return 0
    if a.auto_iterations:
        # Seconds per iteration after JIT warm-up, from the smoke metrics; stages 1 and 2 are taken as twice as slow as stage 0 (START_HERE.md).
        ts=[float(r['time_s']) for r in rows]
        warm=min(5,len(ts)-2)
        s_it=(ts[-1]-ts[warm])/max(1,len(ts)-1-warm)
        startup=max(0.0,(time.monotonic()-start)-len(ts)*s_it)    # process start, environment build and compile, paid again by every stage
        left=a.hours*3600-(time.monotonic()-start)-3*startup
        n=int(0.9*left*7/(13*s_it))
        print(f'Auto iterations: smoke {s_it:.1f} s/iteration, {startup:.0f} s start-up per stage, {left/3600:.2f} h left -> {n} iterations', flush=True)
        if n < 14:
            raise RuntimeError('Not enough time budget left for three stages')
        a.iterations=n
        (out/'AUTO_ITERATIONS.json').write_text(json.dumps(dict(s_per_iteration=s_it,startup_s=startup,iterations=n),indent=2))
    # Keep all requested iterations; smoke is a separate discarded experiment.
    counts = [max(1,a.iterations//7), max(1,4*a.iterations//7)]
    counts.append(a.iterations-sum(counts))
    endpoints=[]
    for i,n in enumerate(counts):
        cfg=out/f'cfg_stage{i}.json'
        stage_cfg=config(checkpoint,i)
        stage_cfg['DISTILL_MAX_SAMPLES']=distill_samples
        stage_cfg['DISTILL_ANNEAL_ITERS']=n     # the teachers' pull fades over the stage (kickstarting), to a floor
        cfg.write_text(json.dumps(stage_cfg,indent=2))
        stage_env=dict(smoke,SPRINT_CFG=str(cfg))
        name=f'stage{i}'
        remaining=a.hours*3600-(time.monotonic()-start)
        if remaining <= 0:
            print('Time budget used up before',name,'- judging the checkpoints saved so far',flush=True)
            break
        try:
          run([sys.executable,SPRINT/'train.py','--run_name',name,'--logdir',out,
             '--num_envs',a.envs,'--max_iterations',n,'--seed',a.seed+i,
             '--warm_start',checkpoint,'--anchor_path',ROOT/'submission'/'final_weights.pt','--teacher_path',teacher,
             '--level_start','1.0','--closed_ramp',str(min(250,max(1,n//2))),'--save_interval',str(a.save_interval),'--screen','0'],stage_env,out/f'{name}.log',remaining)
        except subprocess.TimeoutExpired:
            print('Time budget reached inside',name,'- judging the checkpoints saved so far',flush=True)
            break
        checkpoint=out/name/f'model_{n}.pt'
        endpoints.append(out/name/f'policy_{n}.pt')
    evaluation=dict(e,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
    evaluation.pop('SPRINT_CFG',None)
    # Retain and screen intermediate saves too: more iterations need not improve
    # the policy, and the last checkpoint is not automatically the winner.
    import pipeline as P
    P.OUT=out/'screens'
    P.OUT.mkdir()
    saved=sorted(out.glob('stage*/policy_*.pt'))
    def screen(candidate):
        name=candidate.parent.name+'_'+candidate.stem
        try:
            g=P.gauntlet_dash(candidate,name)
            fields=[g.get(k) for k in ('mean_speed','y_end','self_contact_s')]
            valid=all(type(v) in (int,float) and math.isfinite(v) for v in fields)
            eligible=(valid and g.get('finished') is True and not g.get('fell') and g['self_contact_s']==0 and abs(g['y_end'])<=2.5)
            score=float(g['mean_speed']) if valid else -1e6
            return dict(policy=str(candidate),eligible=eligible,score=score,metrics=g)
        except Exception as ex:
            return dict(policy=str(candidate),eligible=False,score=-1e6,error=str(ex))
    with ThreadPoolExecutor(max(1,a.workers)) as pool:
        screens=list(pool.map(screen,saved))
    (out/'screen_index.json').write_text(json.dumps(screens,indent=2))
    ranked=sorted(screens,key=lambda r:(r['eligible'],r['score']),reverse=True)
    candidates=list(dict.fromkeys([Path(r['policy']) for r in ranked[:4]]+endpoints))
    fs = ROOT/'farm_suite'/'environments_latest'
    cmd=[sys.executable,str(HERE/'finalize.py'),'--raw','--candidates',*map(str,candidates),'--out',str(out/'final_eval'),
         '--workers',str(a.workers),'--episodes',str(a.episodes)]
    if fs.is_dir():
        cmd+=['--farm_suite',str(fs)]
    code=subprocess.run(cmd,cwd=HERE,env=evaluation).returncode
    print(f'Training finished. Read {out}/final_eval/final/report.txt for what the best single network passes and fails.')
    return 0 if code==0 else 3


if __name__=='__main__':
    raise SystemExit(main())
