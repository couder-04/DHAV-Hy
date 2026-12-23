# Train DHAV-1W on Kaggle

This guide runs the high speed DHAV-1W task for 2,000 training iterations with
4,096 parallel environments on a Kaggle GPU.

## 1. Prepare the source ZIP

Create a ZIP of the updated `himloco-train` project folder. It must contain at
least these paths:

```text
scripts/mjlab/train.py
requirements.txt
pyproject.toml
xterra_loco/
```

The ZIP may contain one enclosing folder, such as
`himloco-train/scripts/mjlab/train.py`; the notebook locates the training
script inside either layout. Include the NaN fixes and other source changes you
want to train. You can leave out `.git/`, `.venv/`, `logs/`, `analysis/`, and
other generated files to make the upload smaller.

Upload the ZIP as a Kaggle Dataset, then open the notebook and attach that
dataset with **Add Input**.

## 2. Configure Kaggle

Open [kaggle_hs_dhav1w_4096_2000.ipynb](kaggle_hs_dhav1w_4096_2000.ipynb) in
Kaggle. In notebook settings, select a GPU accelerator and turn on Internet so
the notebook can install Python dependencies. The notebook reads the attached
ZIP from `/kaggle/input`, extracts it into `/kaggle/working/himloco-train`, and
trains from that extracted copy; it does not clone the source from GitHub.

Run the notebook cells from top to bottom. The setup cell checks that the
archive contains `scripts/mjlab/train.py`. If it reports that no source ZIP was
found, make sure the dataset is attached in the notebook's **Input** panel.

## 3. Training settings

The notebook runs this task and configuration:

```text
Task:        xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1
Environments: 4096
Iterations:   2000
Device:       cuda:0
```

The task collects 24 steps per environment per iteration: 98,304 transitions
per iteration, or 196,608,000 transitions over 2,000 iterations. The notebook
uses the full 4,096 environment setting; it can run out of GPU memory on an
accelerator with insufficient VRAM.

## 4. Checkpoints and logs

The trainer writes a checkpoint every 25 iterations. While training runs, a
notebook monitor copies the newest stable checkpoint to
`/kaggle/working/dhav1w_training_artifacts/model_latest.pt` every 10 minutes and
again when training ends. It also copies `deploy.yaml` and `agent.yaml` and
writes `checkpoint_manifest.txt` with the source checkpoint and snapshot time.

Training logs and all iteration checkpoints are under the extracted project's
`logs/` directory. The final artifacts are under
`/kaggle/working/dhav1w_training_artifacts/`. Save a Kaggle notebook version
after training to retain its output files, or download the artifacts from the
notebook's Output panel.
