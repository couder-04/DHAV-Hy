"""Gate-course type run on DEV layouts (seeds 300+), never the gate seeds. usage: dev_gate.py <policy> <out> [n] [workers]"""
import sys
import copykit.gate_course as G
G.GATE_SEED0 = 300
pol, out = sys.argv[1], sys.argv[2]; n = sys.argv[3] if len(sys.argv) > 3 else "40"; w = sys.argv[4] if len(sys.argv) > 4 else "12"
sys.argv = ["gate_course", "--policy", pol, "--n", n, "--workers", w, "--out", out]
G.main()
