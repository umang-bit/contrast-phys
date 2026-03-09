"""
Evaluate Contrast-Phys+ predictions on PhysDrive.

Usage:
    python evaluate.py <pred_dir>

Example:
    python evaluate.py results/default/15/1
"""

import os
import sys
import glob
import numpy as np
from utils_sig import hr_fft

def evaluate(pred_dir):
    npy_files = sorted(glob.glob(os.path.join(pred_dir, '*.npy')))
    # exclude Sacred metadata and previous eval results
    npy_files = [f for f in npy_files if os.path.basename(f) not in
                 ('train_list.npy', 'test_list.npy', 'eval_results.npy')]

    print(f"Prediction directory: {pred_dir}")
    print(f"Found {len(npy_files)} prediction files")

    hr_preds = []
    hr_gts = []
    clip_details = []

    for f in npy_files:
        name = os.path.basename(f)[:-4]
        data = np.load(f, allow_pickle=True).item()
        rppg_list = data['rppg_list']
        bvp_list = data['bvp_list']

        for i in range(len(rppg_list)):
            hr_pred, _, _ = hr_fft(rppg_list[i], fs=30)
            hr_gt, _, _ = hr_fft(bvp_list[i], fs=30)
            hr_preds.append(hr_pred)
            hr_gts.append(hr_gt)
            clip_details.append((name, i, hr_pred, hr_gt))

    hr_preds = np.array(hr_preds)
    hr_gts = np.array(hr_gts)
    errors = hr_preds - hr_gts

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    corr = np.corrcoef(hr_preds, hr_gts)[0, 1]
    me = np.mean(errors)
    std_e = np.std(errors)

    print(f"\n{'='*50}")
    print(f"Total clips:  {len(hr_preds)}")
    print(f"MAE:          {mae:.2f} BPM")
    print(f"RMSE:         {rmse:.2f} BPM")
    print(f"Pearson:      {corr:.4f}")
    print(f"Mean Error:   {me:.2f} BPM")
    print(f"Std Error:    {std_e:.2f} BPM")
    print(f"HR pred:      mean={hr_preds.mean():.1f}  std={hr_preds.std():.1f}")
    print(f"HR gt:        mean={hr_gts.mean():.1f}  std={hr_gts.std():.1f}")
    print(f"{'='*50}")

    # Save results
    results = {
        'mae': mae,
        'rmse': rmse,
        'pearson': corr,
        'mean_error': me,
        'std_error': std_e,
        'hr_preds': hr_preds,
        'hr_gts': hr_gts,
        'clip_details': clip_details,
    }

    out_path = os.path.join(pred_dir, 'eval_results.npy')
    np.save(out_path, results)
    print(f"\nResults saved to {out_path}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py <pred_dir>")
        sys.exit(1)
    evaluate(sys.argv[1])
