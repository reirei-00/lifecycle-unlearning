#!/bin/bash
#SBATCH --job-name=relearn
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --output=../runs/job_relearn%a.log
# Both relearning tests for one run. Usage: sbatch --array=1-10 relearn.sbatch
export HF_HUB_OFFLINE=1
r=$SLURM_ARRAY_TASK_ID
for k in others city; do
  ../venv/bin/python relearn.py $k --run "$r" > "../runs/run$r/relearn_$k.log" 2>&1 || { echo "FAILED: run $r, $k"; tail -5 "../runs/run$r/relearn_$k.log"; exit 1; }
done
echo "$(date +%H:%M) all done"
