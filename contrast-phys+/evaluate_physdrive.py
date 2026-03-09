import numpy as np
import os
from utils_sig import butter_bandpass, hr_fft

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

pred_dir = "results/default/12/2"
fs = 30  # PhysDrive frame rate

all_gt = []
all_pred = []

# --------------------------------------------------
# LOOP THROUGH PREDICTION FILES
# --------------------------------------------------

for f in os.listdir(pred_dir):

    # skip non prediction files
    if not f.endswith(".npy"):
        continue

    file_path = os.path.join(pred_dir, f)

    data = np.load(file_path, allow_pickle=True).item()

    rppg_list = data["rppg_list"]
    bvp_list = data["bvp_list"]

    # -----------------------------------------------
    # LOOP THROUGH CLIPS
    # -----------------------------------------------

    for i in range(len(rppg_list)):

        pred = butter_bandpass(rppg_list[i], 0.6, 4, fs)
        gt = butter_bandpass(bvp_list[i], 0.6, 4, fs)

        try:

            hr_pred, _, _ = hr_fft(pred, fs)
            hr_gt, _, _ = hr_fft(gt, fs)

            # skip invalid predictions
            if np.isnan(hr_pred) or np.isnan(hr_gt):
                continue

            all_pred.append(hr_pred)
            all_gt.append(hr_gt)

        except Exception:
            # skip clips where HR cannot be estimated (e.g. <2 peaks)
            continue

# --------------------------------------------------
# CONVERT TO NUMPY
# --------------------------------------------------

all_pred = np.array(all_pred)
all_gt = np.array(all_gt)

print("Valid clips used:", len(all_pred))

# --------------------------------------------------
# METRICS
# --------------------------------------------------

mae = np.mean(np.abs(all_pred - all_gt))
rmse = np.sqrt(np.mean((all_pred - all_gt) ** 2))

if len(all_pred) > 1:
    corr = np.corrcoef(all_pred, all_gt)[0, 1]
else:
    corr = 0

print("\n---- PhysDrive Results ----")
print("MAE:", mae)
print("RMSE:", rmse)
print("Pearson:", corr)