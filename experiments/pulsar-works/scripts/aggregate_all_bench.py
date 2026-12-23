#!/usr/bin/env python3
"""Aggregate ALL exported TorchScript policies on a Vast host (params, conv1d, inference_mode, latency, smoke, calf shock, OB-86, 65-scen)."""
import json, re, sys, time, warnings
from pathlib import Path
import numpy as np
import torch

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

M_CC = 0.05766
CALF_IDX = [2, 6, 10, 14]


def check_pt(pt_path: Path):
    try:
        m = torch.jit.load(str(pt_path), map_location="cpu").eval()
        p = sum(x.numel() for x in m.parameters())
        code = ""
        try:
            code = str(m.inlined_graph).lower()
        except Exception:
            try:
                code = str(m.code).lower()
            except Exception:
                code = ""
        conv = ("conv1d" in code) or ("convolution" in code)
        x = torch.zeros(1, 360)
        inf_ok = True
        try:
            with torch.inference_mode():
                if hasattr(m, "reset"):
                    m.reset()
                y = m(x)
                if hasattr(m, "reset"):
                    m.reset()
                if not torch.isfinite(y).all():
                    inf_ok = False
        except Exception:
            inf_ok = False
        with torch.no_grad():
            if hasattr(m, "reset"):
                m.reset()
            for _ in range(5):
                m(x)
            ts = []
            for _ in range(50):
                t0 = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t0) * 1e3)
        return p, conv, inf_ok, float(np.median(ts))
    except Exception:
        return -1, True, False, -1.0


def parse_smoke(log_path: Path):
    if not log_path.exists():
        return None
    txt = log_path.read_text(errors="ignore")
    tot = re.search(r"TOTAL:\s*(.*)", txt)
    if not tot:
        return None
    speeds = {}
    for m in re.finditer(r"^\s*(std_\w+)\s+.*?v_pk=([0-9.]+)", txt, re.M):
        speeds[m.group(1)] = float(m.group(2))
    return {"total": tot.group(1).strip(), "speeds": speeds}


def parse_shock(trace_dir: Path):
    if not trace_dir.exists():
        return None
    files = sorted(trace_dir.glob("*.npz"))
    if not files:
        return None
    slams = 0
    max_dq = 0.0
    for f in files:
        tr = np.load(f)
        q = tr["q"][:, CALF_IDX]
        dq = tr["dq"][:, CALF_IDX]
        hit = (q >= -0.88) & (dq > 0.0)
        if hit.any():
            dqs = dq[hit]
            slams += int((dqs >= 4.0).sum())
            max_dq = max(max_dq, float(dqs.max()))
    return {"slams": slams, "max_ek": round(0.5 * M_CC * max_dq * max_dq, 2)}


def parse_ob(rep: Path):
    if not rep.exists():
        return None
    txt = rep.read_text(errors="ignore")
    m = re.search(
        r"Overall:\*\*\s*\*\*(\d+)\s*/\s*(\d+).*?Hard safety:\*\*\s*\*\*(\d+)\s*/\s*(\d+).*?Falls:\*\*\s*`(\d+)`.*?Self-contact runs:\*\*\s*`(\d+)`",
        txt,
    )
    if not m:
        return None
    return f"{m.group(1)}/{m.group(2)} pass, {m.group(3)}/{m.group(4)} safe, {m.group(5)}f, {m.group(6)}SC"


def parse_65(res: Path):
    if not res.exists():
        return None
    d = json.load(open(res))
    runs = d.get("runs", [])
    if not runs:
        return None
    core = [r for r in runs if r.get("group") != "b1_b9"]
    b19 = [r for r in runs if r.get("group") == "b1_b9"]
    cp = sum(1 for r in core if r.get("passed_bench"))
    cf = sum(1 for r in core if r.get("fell"))
    cs = sum(1 for r in core if (r.get("sc") or 0) > 0)
    bp = sum(1 for r in b19 if r.get("passed_bench"))
    bf = sum(1 for r in b19 if r.get("fell"))
    bs = sum(1 for r in b19 if (r.get("sc") or 0) > 0)
    vpk = max([float(r.get("peak_1s_m_s") or 0.0) for r in runs] + [0.0])
    return f"N={len(runs)} C={cp}/{len(core)}({cf}f/{cs}SC) B={bp}/{len(b19)}({bf}f/{bs}SC) vpk={vpk:.2f}"


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/xterra_s4/results")
    out_json = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/all_bench.json")
    rows = []
    for pt in sorted(root.glob("*/*/final.pt")):
        exp_dir = pt.parent
        run_dir = exp_dir.parent
        key = f"{run_dir.name}/{exp_dir.name}"
        p, conv, inf_ok, med = check_pt(pt)
        suf = exp_dir.name.replace("exported_", "")
        smoke = parse_smoke(run_dir / f"smoke_{suf}.log")
        shock = parse_shock(exp_dir / "smoke_traces")
        ob = parse_ob(run_dir / f"ob_realistic_{suf}/REPORT.md")
        if not ob and run_dir.name == "dark_compare":
            if "KXB" in exp_dir.name and "primary" in exp_dir.name:
                ob = parse_ob(run_dir / "ob_realistic_KXB/REPORT.md")
            elif "KEXT5" in exp_dir.name:
                ob = parse_ob(run_dir / "ob_realistic_KEXT5/REPORT.md")
        e65 = None
        for cand in [f"eval_{suf}_full", f"eval_{suf}_65", f"eval_{suf}_triage", f"eval_{exp_dir.name}", "eval_triage"]:
            r = parse_65(run_dir / cand / "results.json")
            if r:
                e65 = f"{cand}:{r}"
                break
        rows.append({
            "key": key, "params": p, "conv1d": conv, "inf": inf_ok,
            "med_ms": round(med, 3), "smoke": smoke, "shock": shock, "ob": ob, "e65": e65,
        })
    json.dump(rows, open(out_json, "w"), indent=2)
    for row in rows:
        sp = row["smoke"]["speeds"] if row["smoke"] else {}
        sm_tot = row["smoke"]["total"] if row["smoke"] else "-"
        sp_s = f"h5={sp.get('std_hold_5',0):.2f}/r6={sp.get('std_rough_6',0):.2f}/d100={sp.get('std_dash100',0):.2f}" if sp else "-"
        sh = f"{row['shock']['slams']}sl/{row['shock']['max_ek']:.1f}J" if row["shock"] else "-"
        print(f"{row['key']:54s} | p={row['params']:>7d} c1d={int(row['conv1d'])} inf={int(row['inf'])} {row['med_ms']:5.2f}ms | {sp_s:24s} | {sh:11s} | SM={sm_tot:48s} | OB={row['ob'] or '-':32s} | {row['e65'] or '-'}")


if __name__ == "__main__":
    main()
