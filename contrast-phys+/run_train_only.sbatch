#!/bin/bash
#SBATCH -A mobility_arfs
#SBATCH -p ihub
#SBATCH --nodelist=gnode107
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=96:00:00
#SBATCH --output=train_cphys_%j.out
#SBATCH --error=train_cphys_%j.err

source /home2/umang.tiwari/rppg_env/bin/activate
cd /home2/umang.tiwari/repos/contrast-phys/contrast-phys+

# ============================================================
# Step 1: Train contrast-phys+
# ============================================================
echo "========================================="
echo "Step 1: Training"
echo "========================================="
python3 train.py

# Find the latest experiment number
TRAIN_EXP=$(ls -1d results/default/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1 | xargs -I{} basename {})
echo "Training experiment number: $TRAIN_EXP"

# ============================================================
# Step 2: Test
# ============================================================
echo "========================================="
echo "Step 2: Testing"
echo "========================================="
python3 test.py with train_exp_num=$TRAIN_EXP

# Find latest test experiment
TEST_EXP=$(ls -1d results/default/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1 | xargs -I{} basename {})
echo "Test experiment number: $TEST_EXP"

# ============================================================
# Step 3: Evaluate
# ============================================================
echo "========================================="
echo "Step 3: Evaluation"
echo "========================================="
# test.py saves predictions inside the train experiment dir as a Sacred sub-run
# The sub-run ID is typically 1 (first run inside that dir)
PRED_DIR="results/default/${TRAIN_EXP}/1"

python3 -c "
import os, glob
import numpy as np
from utils_sig import *

pred_dir = '${PRED_DIR}'
npy_files = sorted(glob.glob(os.path.join(pred_dir, '*.npy')))

print(f'Found {len(npy_files)} prediction files')

hr_preds = []
hr_gts   = []

for f in npy_files:
    data = np.load(f, allow_pickle=True).item()
    rppg_list = data['rppg_list']
    bvp_list  = data['bvp_list']
    for i in range(len(rppg_list)):
        hr_pred, _, _ = hr_fft(rppg_list[i], fs=30)
        hr_gt,   _, _ = hr_fft(bvp_list[i],  fs=30)
        hr_preds.append(hr_pred)
        hr_gts.append(hr_gt)

hr_preds = np.array(hr_preds)
hr_gts   = np.array(hr_gts)

mae  = np.mean(np.abs(hr_preds - hr_gts))
rmse = np.sqrt(np.mean((hr_preds - hr_gts)**2))
corr = np.corrcoef(hr_preds, hr_gts)[0, 1]

print(f'Total clips: {len(hr_preds)}')
print(f'MAE:     {mae:.2f}')
print(f'RMSE:    {rmse:.2f}')
print(f'Pearson: {corr:.4f}')
print(f'HR pred  mean={hr_preds.mean():.1f} std={hr_preds.std():.1f}')
print(f'HR gt    mean={hr_gts.mean():.1f}   std={hr_gts.std():.1f}')
"

echo "========================================="
echo "Pipeline complete!"
echo "========================================="

sleep infinity
