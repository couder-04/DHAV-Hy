"""S2 job 1: rules.json and the cluster CLI entries; the job code lives in deep.jobs.

rules.json    graph v2 defaults (read by deep.jobs.graph.rules_loader; FRZ hashes this file)
run.py        python -m deep.training.job.run --rules deep/training/job/rules.json
              --data <dirs or pack> --out <job dir>   (param/s2_node.sbatch)
screen.py     python -m deep.training.job.screen --pack DIR --split split.json --out DIR
              (param/s2_screen.sbatch)
dry.py        the dry run's names, from deep.jobs.dry
"""
