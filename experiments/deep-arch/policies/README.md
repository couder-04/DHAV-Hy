# Policies

Exported TorchScript policies (`final.pt`, ~2.8 MB each) with their `deploy.yaml` and `export_report.json`.
Checksums of `final.pt` and `deploy.yaml`: `SHA256SUMS` (check with `sha256sum -c SHA256SUMS`).

| Folder | What it is |
|---|---|
| `stage1E_best_2026-12-06/` | Stage 1E best candidate (stateless gallop, DAgger student), with its DAgger config, actor input scale, setup and teacher list. Same `final.pt` as `s3off_stateless_gallop_dagger/`. Its own `SHA256SUMS` also lists intermediate checkpoints that are not included here. |
| `s3off_stateless_gallop_dagger/` | Stateless gallop DAgger student (S3 off). |
| `s3off_9ms_dagger/` | DAgger student, 9 m/s command range (S3 off). |
| `s3off_v4_8ms_dagger/` | DAgger student from the v4 teacher, 8 m/s (S3 off). |
| `s3off_v4_gallop_dagger/` | DAgger student from the v4 gallop teacher (S3 off). |
| `s3off_v4_nomirror_dagger/` | As v4 gallop, without mirror augmentation (S3 off). |

Only our own exported policies are here: no teammates' policies, organiser files or intermediate checkpoints.
