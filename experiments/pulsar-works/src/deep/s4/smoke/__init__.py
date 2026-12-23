"""S4 smoke throughput check: mjlab scene -> reader -> state builder -> terms (M1, D109 item 4).

`python -m deep.s4.smoke` (see `deep.s4.smoke.cli`) times K policy ticks for N robots on
one GPU and prints steps/s and peak VRAM as JSON. Only the CLI imports mjlab, so the
timing loop (`deep.s4.smoke.loop`) is tested on the CPU with stand-ins.
"""
