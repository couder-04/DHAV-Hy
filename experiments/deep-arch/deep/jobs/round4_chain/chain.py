"""The round 4 node chain (user, 30 Nov - 1 Dec).

Stage 1, at once: the old-data split + pack (second held-out driver by Q9, grip-change labels
rebuilt offline) and then the old-data round 4 training on both GPUs (measured admission);
the new-data collection on its cores. Once the first S2 runs are admitted: the round-3
re-scoring on GPU0 (nice 19) and, when given, the S4 smoke script on GPU1 (nice 10).
Stage 2, when the collection reached its targets: split + clean + pack of the new data.
Stage 3, when the old-data training ended and the new pack exists: the new-data round 4 runs.
Each stage is skipped when its output is complete, so a resubmission resumes.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from deep.jobs.round4_chain import data_steps
from deep.jobs.round4_chain.processes import Children, Placement
from deep.jobs.round4_chain.settings import ChainSettings

POLL_S = 2.0
SIDE_DEADLINE_MARGIN_S = 1800  # collection stops 30 min before the walltime, as SIDE_WORK
DRY_ROUND3_ARGUMENTS = ("--dry",)


class ChainJob:
    """Run the three stages with their side work; ``stop()`` ends every child."""

    def __init__(self, settings: ChainSettings) -> None:
        self.settings = settings
        self.out = settings.out
        self.children = Children()
        self.python = sys.executable
        self.record_path = self.out / "chain.jsonl"
        self.collection_done = threading.Event()
        self.side_processes: dict[str, subprocess.Popen] = {}
        # The split and clean commands read the family map from the environment (s2_pack).
        os.environ["GAIT_FAMILY"] = str(settings.gait_family)

    def log(self, stage: str, event: str, **details: Any) -> None:  # noqa: ANN401
        """Append one chain event to chain.jsonl."""
        record = {"time_s": round(time.time(), 1), "stage": stage, "event": event, **details}
        with self.record_path.open("a", encoding="utf-8") as record_file:
            record_file.write(json.dumps(record, default=str) + "\n")

    def stop(self) -> None:
        """Stop every child (SIGTERM forwarded by the entry point)."""
        self.children.stop()

    def _placement(self, name: str, cores: str = "", **options: Any) -> Placement:  # noqa: ANN401
        return Placement(self.out / "logs" / (name.replace("/", "_") + ".log"), cores, **options)

    def build_pack(self, stage: str, inputs: data_steps.PackInputs, out: Path) -> bool:
        """Run split, clean and pack into ``out``; steps with a complete output are skipped."""
        outputs = data_steps.pack_outputs(out)
        out.mkdir(parents=True, exist_ok=True)
        commands = data_steps.pack_commands(self.python, inputs, out)
        for (step, output), command in zip(outputs.items(), commands, strict=True):
            if data_steps.is_step_complete(step, output, out):
                continue
            if output.is_file():
                raise ValueError(f"{stage}: invalid existing {step} receipt at {output}")
            placement = self._placement(f"{stage}_{step}", self.settings.job_cores)
            code = self.children.run(command, placement)
            if (
                code != 0
                or self.children.is_stopping.is_set()
                or not data_steps.is_step_complete(step, output, out)
            ):
                self.log(stage, "failed", step=step, exit_code=code)
                return False
        self.log(stage, "done", heldout=data_steps.heldout_choice(out))
        return True

    def _training_command(self, data_dir: Path, job_out: Path, arguments: tuple) -> list[str]:
        choice = data_steps.heldout_choice(data_dir)
        values = data_steps.values_with_heldout(self.settings.round4_values, choice["second"])
        command = [self.python, "-m", "deep.jobs.round3", "--plan", "round4"]
        command += ["--pack", str(data_dir / "pack"), "--split", str(data_dir / "split.json")]
        command += ["--out", str(job_out), "--round4-values", json.dumps(values)]
        command += ["--walltime-end-s", str(self.settings.walltime_end_s)]
        if self.settings.is_dry:
            command += list(DRY_ROUND3_ARGUMENTS)
        else:
            counts = data_steps.expected_counts(data_dir / "pack")
            command += ["--expected-counts", json.dumps(counts)]
        return command + list(arguments)

    def _admitted_runs(self, job_out: Path) -> int:
        path = job_out / "stages.jsonl"
        if not path.is_file():
            return 0
        with path.open(encoding="utf-8") as stages:
            records = [json.loads(line) for line in stages if line.strip()]
        return sum(
            record["event"] == "start" and record["stage"] in ("gate", "main") for record in records
        )

    def _start_side_gpu_work(self) -> None:
        side = self.settings.side_gpu
        if side.rescore_runs:
            command = [self.python, "-m", "deep.jobs.round4_chain.rescore", "--runs"]
            command += [str(run) for run in side.rescore_runs]
            command += ["--pack", str(side.rescore_pack), "--split", str(side.rescore_split)]
            command += ["--out", str(self.out / "rescore_round3")]
            command += ["--device", "cpu" if self.settings.is_dry else "cuda"]
            if side.rescore_prior is not None:
                command += ["--prior", str(side.rescore_prior)]
            placement = self._placement(
                "rescore_round3", side.rescore_cores, niceness=19, visible_gpu=side.rescore_device
            )
            self.side_processes["rescore_round3"] = self.children.start(command, placement)
            self.log("side_gpu", "start", work="rescore_round3", runs=len(side.rescore_runs))
        if side.s4_smoke_script is not None and not side.s4_smoke_script.is_file():
            self.log("side_gpu", "skipped", work="s4_smoke", reason="script absent")
        elif side.s4_smoke_script is not None:
            command = ["bash", str(side.s4_smoke_script), str(self.out / "s4_smoke")]
            placement = self._placement(
                "s4_smoke", side.s4_smoke_cores, niceness=10, visible_gpu=side.s4_smoke_device
            )
            self.side_processes["s4_smoke"] = self.children.start(command, placement)
            self.log("side_gpu", "start", work="s4_smoke")

    def _finish_side_work(self) -> int:
        result = 0
        for name, process in self.side_processes.items():
            try:
                code = process.wait(timeout=max(0, self.settings.walltime_end_s - time.time()))
            except subprocess.TimeoutExpired:
                self.stop()
                self.log("side_gpu", "timeout", work=name)
                return 1
            self.log("side_gpu", "end", work=name, exit_code=code)
            result = result or code
        return result

    def _train(self, stage: str, data_dir: Path, arguments: tuple, *, has_side_work: bool) -> int:
        job_out = self.out / stage / "job"
        job_out.mkdir(parents=True, exist_ok=True)
        command = self._training_command(data_dir, job_out, arguments)
        process = self.children.start(command, self._placement(stage, self.settings.job_cores))
        self.log(stage, "start", out=str(job_out))
        is_side_started = not has_side_work
        while process.poll() is None:
            admitted = self._admitted_runs(job_out)
            if not is_side_started and admitted >= self.settings.admitted_runs_for_side_work:
                self._start_side_gpu_work()
                is_side_started = True
            time.sleep(POLL_S)
        if not is_side_started and not self.children.is_stopping.is_set():
            self._start_side_gpu_work()  # the training ended before enough runs were admitted
        self.log(stage, "end", exit_code=process.returncode)
        return process.returncode

    def _collect_and_pack(self) -> None:
        """Stages 1 (collection) and 2 (new pack) in a background thread."""
        part = self.settings.collection
        assert part.plan is not None
        try:
            lines = data_steps.read_collection_plan(part.plan)
            if self.settings.is_controlled_collection:
                data_steps.check_collection_plan(lines)
        except (OSError, ValueError, argparse.ArgumentError) as error:
            self.log("collect", "failed", reason=str(error))
            return
        root = self.out / "collection"
        deadline_s = self.settings.walltime_end_s - SIDE_DEADLINE_MARGIN_S
        for line in lines:
            counts = data_steps.collection_counts(root, [line])
            if data_steps.is_collection_complete(counts) or self.children.is_stopping.is_set():
                continue
            command = [self.python, "-m", "deep.jobs.round3.side_collection"]
            command += ["--out", str(root / line.name), "--workers", str(part.workers)]
            command += ["--batch-prefix", line.batch_prefix]
            command += ["--deadline-s", str(deadline_s), "--target-episodes"]
            command += [str(line.target_episodes), "--first-seed", str(line.first_seed)]
            if part.collector_script is not None:
                command += ["--collector-script", str(part.collector_script)]
            command += ["--", *line.collector_arguments]
            self.children.run(
                command, self._placement(f"collect_{line.name}", part.cores, niceness=19)
            )
        counts = data_steps.collection_counts(root, lines)
        self.log("collect", "end", counts=counts)
        if not data_steps.is_collection_complete(counts):
            return
        if self.settings.is_controlled_collection:
            self.collection_done.set()
            return
        inputs = data_steps.PackInputs(
            tuple(data_steps.collected_folders(root, lines)),
            self.settings.gait_family,
            self.settings.never_heldout,
        )
        if self.build_pack("new_data", inputs, self.out / "new_data" / "data"):
            self.collection_done.set()

    def _cohort_packs(self, old_data: Path) -> list[tuple[str, Path]] | None:
        """Split + clean + pack each cohort (C4, S2-1, S2-6); None when a pack failed."""
        part = self.settings.collection
        assert part.plan is not None
        root = self.out / "collection"
        folders = {
            line.name: tuple(data_steps.collected_folders(root, [line]))
            for line in data_steps.read_collection_plan(part.plan)
        }
        data_steps.check_cohort_drivers(folders)
        choice = data_steps.heldout_choice(old_data)
        holdouts = (choice["first"], choice["second"])
        validation = folders["C4"]
        packs = []
        for source, train in (
            ("C4", ()),
            ("S2-1", folders["S2-1"]),
            ("S2-6", folders["S2-1"] + folders["S2-6"]),
        ):
            stage = f"new_data/{source}"
            data_dir = self.out / stage / "data"
            inputs = data_steps.PackInputs(
                self.settings.old_dirs + validation + train,
                self.settings.gait_family,
                offline_labels=("grip_change",),
                source_split=old_data / "split.json",
                label_fix=self.settings.old_label_fix,
                cohorts=data_steps.CohortPlacement(holdouts, train, validation),
            )
            if not self.build_pack(stage, inputs, data_dir):
                return None
            packs.append((source, data_dir))
        return packs

    def _train_cohorts(self, old_data: Path) -> int:
        packs = self._cohort_packs(old_data)
        if packs is None:
            return 1
        results = []
        for source, data_dir in packs:
            arguments = (
                *self.settings.new_job_arguments,
                "--part",
                "data",
                "--data-source",
                source,
                "--data-generation",
                "old",
            )
            if "--old-data-c3" in self.settings.old_job_arguments:
                arguments += ("--old-data-c3",)
            stage = f"new_data/{source}"
            results.append(self._train(stage, data_dir, arguments, has_side_work=False))
            if self.children.is_stopping.is_set():
                return 1
        return max(results, default=0)

    def _old_pack_inputs(self) -> data_steps.PackInputs:
        return data_steps.PackInputs(
            self.settings.old_dirs,
            self.settings.gait_family,
            self.settings.never_heldout,
            offline_labels=("grip_change",),
            source_split=self.settings.source_split,
            label_fix=self.settings.old_label_fix,
        )

    def run_data_only(self) -> int:
        """CPU box / garuda: old-data pack, collection, then the new packs; no training."""
        self.out.mkdir(parents=True, exist_ok=True)
        old_data = self.out / "old_data" / "data"
        if not self.build_pack("old_data", self._old_pack_inputs(), old_data):
            return 1
        if self.settings.collection.plan is None:
            return 0
        self._collect_and_pack()
        if not self.collection_done.is_set():
            self.log("new_data", "not packed", reason="collection or new pack incomplete")
            return 1
        if self.settings.is_controlled_collection and self._cohort_packs(old_data) is None:
            return 1
        return 0

    def run(self) -> int:
        """Run the chain; 0 when every configured stage completed."""
        if self.settings.is_data_only:
            return self.run_data_only()
        self.out.mkdir(parents=True, exist_ok=True)
        collector = None
        if self.settings.collection.plan is not None:
            collector = threading.Thread(target=self._collect_and_pack, daemon=True)
            collector.start()
        old_data = self.out / "old_data" / "data"
        if not self.build_pack("old_data", self._old_pack_inputs(), old_data):
            self.stop()
            return 1
        old_code = self._train(
            "old_data", old_data, self.settings.old_job_arguments, has_side_work=True
        )
        if collector is None:
            side_code = self._finish_side_work()
            return old_code or side_code
        collector.join()
        if not self.collection_done.is_set() or self.children.is_stopping.is_set():
            self.log("new_data", "not started", reason="collection or new pack incomplete")
            self._finish_side_work()
            return 1
        if self.settings.is_controlled_collection:
            new_code = self._train_cohorts(old_data)
        else:
            new_code = self._train(
                "new_data",
                self.out / "new_data" / "data",
                self.settings.new_job_arguments,
                has_side_work=False,
            )
        side_code = self._finish_side_work()
        return old_code or new_code or side_code
