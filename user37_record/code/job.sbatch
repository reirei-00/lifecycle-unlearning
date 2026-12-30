#!/bin/bash
#SBATCH --job-name=unlearning-record
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=../runs/job_run%a.log
# One run per job. Usage: sbatch --array=1-10 job.sbatch
export HF_HUB_OFFLINE=1
PY=../venv/bin/python ./run_all.sh "$SLURM_ARRAY_TASK_ID"
