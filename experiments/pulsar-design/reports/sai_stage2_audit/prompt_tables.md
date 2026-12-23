Mechanical consistency check, no opinions. Open README.md, evaluation_report.md, evaluation_summary.json and
checkpoints/*.json in the current folder. For EVERY target (18) and EVERY model (multiscale_50, singlescale 6/25/50)
build one table: target | R2 and coverage in README | evaluation_report.md main table | ablation table (6/25/50) |
checkpoints/*_metrics.json | evaluation_summary.json. Then list every mismatch, and every row where "Best layer"
does not name the column with the highest R2. Is "overall mean R2 0.5484" the plain mean of the 18 per-target R2 in
guesser_multiscale_50_metrics.json? Show the arithmetic. Markdown only.
