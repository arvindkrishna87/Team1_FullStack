#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-4
#SBATCH --job-name=TRAIN_FIXED
#SBATCH --output=/home/chj4322/Presentation4/Presentation4_base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/chj4322/Presentation4/Presentation4_base_code/logs/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=nolanwhite2027@u.northwestern.edu

# Presentation 4, Analysts choice 3: one model per outer fold with Team 3's
# selected hyperparameters (slide 45). Array task 0-4 -> outer fold A-E.

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"

cd /home/chj4322/Presentation4/Presentation4_base_code || exit 1

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

python3 -u train_fixed.py \
    --folds "$OUTER" \
    --out_dir results_fixed

echo "End time: $(date)"