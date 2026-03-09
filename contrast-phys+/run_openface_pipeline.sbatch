#!/bin/bash
#SBATCH -A mobility_arfs
#SBATCH -p ihub
#SBATCH --nodelist=gnode102
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=96:00:00
#SBATCH --output=openface_pipeline_%j.out
#SBATCH --error=openface_pipeline_%j.err

source /home2/umang.tiwari/rppg_env/bin/activate
cd /home2/umang.tiwari/repos/contrast-phys/contrast-phys+

# ============================================================
# Step 1: Run OpenFace on all PhysDrive IR.mp4 videos
# ============================================================
echo "========================================="
echo "Step 1: OpenFace landmark extraction"
echo "========================================="
bash run_openface_all.sh

# ============================================================
# Step 2: Convert OpenFace CSV + IR.mp4 → uint8 H5 files
# ============================================================
echo "========================================="
echo "Step 2: H5 conversion"
echo "========================================="
python3 physdrive_openface_to_h5.py

# ============================================================
# Step 3: Train contrast-phys+
# ============================================================
echo "========================================="
echo "Step 3: Training"
echo "========================================="
python3 train.py

# Find the latest experiment number
TRAIN_EXP=$(ls -1d results/default/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1 | xargs -I{} basename {})
echo "Training experiment number: $TRAIN_EXP"

# ============================================================
# Step 4: Test
# ============================================================
echo "========================================="
echo "Step 4: Testing"
echo "========================================="
python3 test.py with train_exp_num=$TRAIN_EXP

# Find latest test experiment
TEST_EXP=$(ls -1d results/default/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1 | xargs -I{} basename {})
echo "Test experiment number: $TEST_EXP"

# ============================================================
# Step 5: Evaluate
# ============================================================
echo "========================================="
echo "Step 5: Evaluation"
echo "========================================="
PRED_DIR="results/default/${TEST_EXP}/2"

python3 -c "
import os, glob
import numpy as np
from utils_sig import *

pred_dir = '${PRED_DIR}'
pred_files = sorted(glob.glob(os.path.join(pred_dir, 'pred_*.npy')))
gt_files   = sorted(glob.glob(os.path.join(pred_dir, 'gt_*.npy')))

print(f'Found {len(pred_files)} prediction files')

hr_preds = []
hr_gts   = []

for pf, gf in zip(pred_files, gt_files):
    pred = np.load(pf)
    gt   = np.load(gf)
    hr_pred = hr_fft(pred, fs=30)
    hr_gt   = hr_fft(gt,   fs=30)
    hr_preds.append(hr_pred)
    hr_gts.append(hr_gt)

hr_preds = np.array(hr_preds)
hr_gts   = np.array(hr_gts)

mae  = np.mean(np.abs(hr_preds - hr_gts))
rmse = np.sqrt(np.mean((hr_preds - hr_gts)**2))
corr = np.corrcoef(hr_preds, hr_gts)[0, 1]

print(f'MAE:     {mae:.2f}')
print(f'RMSE:    {rmse:.2f}')
print(f'Pearson: {corr:.4f}')
print(f'HR pred  mean={hr_preds.mean():.1f} std={hr_preds.std():.1f}')
print(f'HR gt    mean={hr_gts.mean():.1f}   std={hr_gts.std():.1f}')
"

echo "========================================="
echo "Pipeline complete!"
echo "========================================="

# Keep the node alive for inspection
sleep infinity
