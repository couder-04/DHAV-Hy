#!/bin/bash
#SBATCH --job-name=xterra_1152
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:27:00
#SBATCH --output=%x.slurm.log
#SBATCH --signal=B:TERM@120
#SBATCH --gres=gpu:2
#SBATCH --nodelist=rpgpu009
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --comment=xt-xterra_1152-1794761446
exec bash "$HOME/IITM15/xterra/xterra_1152/run.sh"
