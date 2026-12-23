#!/usr/bin/env bash
# Check every data file on param against the garuda SHA-256 list; print the files that differ. Reads only.
#SBATCH --job-name=pulsar_s2_datacheck
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --reservation=iitp
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
set -uo pipefail
X=${PULSAR_SCRATCH}/pulsar_data
cd "$X/s2_32k" || exit 1
echo "$(date +%T) checking $(wc -l < "$X/s2_32k.sha256") files on $(hostname)"
# hash every listed file, 48 processes at a time, then show lines that differ from the garuda list
# (< = garuda hash, > = param hash; a missing file shows only a < line)
xargs -a <(cut -c67- "$X/s2_32k.sha256") -d '\n' -P 48 -n 40 sha256sum \
    | sort -k2 | diff <(sort -k2 "$X/s2_32k.sha256") - | grep '^[<>]' | sed 's/^/DIFF /'
echo "$(date +%T) DATA_CHECK_DONE"
