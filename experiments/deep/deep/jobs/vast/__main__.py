"""vast.ai job plan (dry run unless ``--execute``).

``python -m deep.jobs.vast <job.json> --staging <new dir> --offer-id N --instance-id M
--ssh-target "PORT HOST" [--execute]``

The job JSON holds ``VastJob`` fields (no secrets). Secret files are named by
the environment variables PULSAR_DEPLOY_KEY_PATH and
PULSAR_KAGGLE_CREDENTIALS_PATH and are never printed.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

from deep.jobs.vast.plan import VastJob, plan_steps, run_plan, stage


def main() -> None:
    """Stage the setup files and print (or run) the plan."""
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--offer-id", type=int, required=True)
    parser.add_argument("--instance-id", type=int, required=True)
    parser.add_argument("--ssh-target", required=True, help='"PORT HOST" from vastai ssh-url')
    parser.add_argument("--execute", action="store_true", help="run the commands")
    args = parser.parse_args()
    with args.job.open(encoding="utf-8") as stream:
        job = VastJob(**json.load(stream))
    stage(job, args.staging)
    steps = plan_steps(job, args.staging, (args.offer_id, args.instance_id), args.ssh_target)
    run_plan(steps, is_executed=args.execute)


if __name__ == "__main__":
    main()
