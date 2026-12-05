#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=EXTRACT_ATTN
#SBATCH --output=/home/chj4322/Presentation4/Presentation4_base_code/logs/%x_%j.out
#SBATCH --error=/home/chj4322/Presentation4/Presentation4_base_code/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=nolanwhite2027@u.northwestern.edu

# Presentation 4, Analysts choice 3: attention + per-patch push (E_i) for every
# test case, from the five fold models in results_fixed/.

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

echo "Job ID: ${SLURM_JOB_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"

cd /home/chj4322/Presentation4/Presentation4_base_code || exit 1

python3 -u extract_attention.py \
    --ckpt_dir results_fixed \
    --out_dir results_fixed

echo "End time: $(date)"