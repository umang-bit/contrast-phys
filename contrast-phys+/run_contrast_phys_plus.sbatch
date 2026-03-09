#!/bin/bash
#SBATCH --job-name=cphys_plus
#SBATCH --output=cphys_plus_%j.out
#SBATCH --error=cphys_plus_%j.err
#SBATCH --partition=ihub
#SBATCH -A mobility_arfs
#SBATCH --nodelist=gnode102
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=2G
#SBATCH --time=96:00:00

echo "========================================"
echo "Contrast-Phys+ | PhysDrive NIR"
echo "Node: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo "========================================"

# =========================================================
# ENV
# =========================================================
source /home2/umang.tiwari/rppg_env/bin/activate
cd /home2/umang.tiwari/repos/contrast-phys/contrast-phys+ || exit 1

nvidia-smi
python -c "import torch; print('CUDA devices:', torch.cuda.device_count())"

# =========================================================
# 1. TRAIN
# =========================================================
echo ""
echo "======== TRAINING ========"
echo "Start: $(date)"

python train.py
TRAIN_STATUS=$?

if [ $TRAIN_STATUS -ne 0 ]; then
    echo "Training FAILED with status $TRAIN_STATUS"
    exit $TRAIN_STATUS
fi

echo "Training finished: $(date)"

# =========================================================
# Detect the experiment number that was just created
# =========================================================
TRAIN_EXP_NUM=$(ls -1d results/default/[0-9]* 2>/dev/null | sort -t/ -k3 -n | tail -1 | xargs basename)

echo "Detected train experiment number: $TRAIN_EXP_NUM"

if [ -z "$TRAIN_EXP_NUM" ]; then
    echo "ERROR: Could not detect training experiment number"
    exit 1
fi

# =========================================================
# 2. TEST
# =========================================================
echo ""
echo "======== TESTING ========"
echo "Start: $(date)"

python test.py with train_exp_num=$TRAIN_EXP_NUM
TEST_STATUS=$?

if [ $TEST_STATUS -ne 0 ]; then
    echo "Testing FAILED with status $TEST_STATUS"
    exit $TEST_STATUS
fi

echo "Testing finished: $(date)"

# =========================================================
# Detect the prediction sub-experiment number
# =========================================================
PRED_EXP_NUM=$(ls -1d results/default/${TRAIN_EXP_NUM}/[0-9]* 2>/dev/null | sort -t/ -k4 -n | tail -1 | xargs basename)

echo "Detected prediction experiment number: $PRED_EXP_NUM"

if [ -z "$PRED_EXP_NUM" ]; then
    echo "ERROR: Could not detect prediction experiment number"
    exit 1
fi

PRED_DIR="results/default/${TRAIN_EXP_NUM}/${PRED_EXP_NUM}"
echo "Prediction directory: $PRED_DIR"

# =========================================================
# 3. EVALUATE
# =========================================================
echo ""
echo "======== EVALUATION ========"
echo "Start: $(date)"

python -c "
import numpy as np
import os
from utils_sig import butter_bandpass, hr_fft

pred_dir = '${PRED_DIR}'
fs = 30

all_gt = []
all_pred = []

for f in os.listdir(pred_dir):
    if not f.endswith('.npy'):
        continue
    data = np.load(os.path.join(pred_dir, f), allow_pickle=True).item()
    rppg_list = data['rppg_list']
    bvp_list = data['bvp_list']
    for i in range(len(rppg_list)):
        try:
            pred = butter_bandpass(rppg_list[i], 0.6, 4, fs)
            gt = butter_bandpass(bvp_list[i], 0.6, 4, fs)
            hr_pred, _, _ = hr_fft(pred, fs)
            hr_gt, _, _ = hr_fft(gt, fs)
            if np.isnan(hr_pred) or np.isnan(hr_gt):
                continue
            all_pred.append(hr_pred)
            all_gt.append(hr_gt)
        except Exception:
            continue

all_pred = np.array(all_pred)
all_gt = np.array(all_gt)

print(f'Valid clips: {len(all_pred)}')
mae = np.mean(np.abs(all_pred - all_gt))
rmse = np.sqrt(np.mean((all_pred - all_gt) ** 2))
corr = np.corrcoef(all_pred, all_gt)[0, 1] if len(all_pred) > 1 else 0

print()
print('---- PhysDrive Contrast-Phys+ Results ----')
print(f'MAE:     {mae:.2f}')
print(f'RMSE:    {rmse:.2f}')
print(f'Pearson: {corr:.4f}')
print()
print('Paper reports: MAE=13.65, RMSE=16.08, P=0.05')
"

echo ""
echo "========================================"
echo "All done: $(date)"
echo "========================================"

# Keep the node allocated
echo "Sleeping to hold gnode102..."
sleep infinity
