"""
Convert PhysDrive IR.mp4 videos to H5 files using OpenFace landmarks.
Follows the exact same preprocessing as contrast-phys/preprocessing.py:
  - Temporal landmark smoothing (0.9 old + 0.1 new)
  - Bounding box = 1.5 * vertical landmark range
  - Resize to 128x128
  - Store as uint8 (matching original contrast-phys code exactly)
  - 1 channel (NIR grayscale) instead of 3 (RGB)

Inputs:
  - IR.mp4 video files from PhysDrive
  - OpenFace CSV landmark files (from run_openface_all.sh)
  - BVP_Filt.mat ground truth labels

Output:
  - H5 files with 'imgs' (N, 128, 128, 1) uint8 and 'bvp' (N,) float32
"""

import os
import cv2
import h5py
import numpy as np
import scipy.io as sio
import pandas as pd
from tqdm import tqdm

DATASET_ROOT = "/scratch/umang.tiwari/datasets/PhysDrive(Publication)"
OPENFACE_ROOT = "/scratch/umang.tiwari/datasets/PhysDrive_openface"
OUTPUT_DIR = "/scratch/umang.tiwari/datasets/PhysDrive_h5_openface"
STORE_SIZE = 128

os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_session(subject, session):
    sess_path = os.path.join(DATASET_ROOT, subject, session)
    video_path = os.path.join(sess_path, "Video", "IR.mp4")
    landmark_path = os.path.join(OPENFACE_ROOT, f"{subject}_{session}", "IR.csv")

    # BVP label
    label_filt_path = os.path.join(sess_path, "Label", "BVP_Filt.mat")
    label_raw_path = os.path.join(sess_path, "Label", "BVP.mat")

    if not os.path.exists(video_path):
        return
    if not os.path.exists(landmark_path):
        print(f"  SKIP {subject}/{session}: no OpenFace CSV")
        return

    if os.path.exists(label_filt_path):
        label_path = label_filt_path
    elif os.path.exists(label_raw_path):
        print(f"  WARNING: using raw BVP.mat for {subject}/{session}")
        label_path = label_raw_path
    else:
        print(f"  SKIP {subject}/{session}: no BVP label")
        return

    output_file = os.path.join(OUTPUT_DIR, f"{subject}_{session}.h5")
    if os.path.exists(output_file):
        return

    # Load BVP
    bvp = sio.loadmat(label_path)["BVP"].squeeze().astype(np.float32)
    if np.isnan(bvp).any() or len(bvp) == 0:
        print(f"  SKIP {subject}/{session}: BVP contains NaN or is empty")
        return

    # Load OpenFace landmarks
    landmark = pd.read_csv(landmark_path)
    landmark.columns = landmark.columns.str.strip()
    total_num_frame = len(landmark)

    if total_num_frame == 0:
        print(f"  SKIP {subject}/{session}: empty landmark file")
        return

    # ----- First pass: find initial bbox from first successful frame -----
    cap = cv2.VideoCapture(video_path)

    lm_x = None
    lm_y = None
    bbox_size = None

    for frame_num in range(total_num_frame):
        if landmark['success'][frame_num]:
            lm_x = np.array([landmark['x_%d' % i][frame_num] for i in range(68)])
            lm_y = np.array([landmark['y_%d' % i][frame_num] for i in range(68)])

            miny = np.min(lm_y)
            maxy = np.max(lm_y)
            y_range_ext = (maxy - miny) * 0.2
            miny = miny - y_range_ext

            cnt_x = np.round((np.min(lm_x) + np.max(lm_x)) / 2).astype('int')
            cnt_y = np.round((maxy + miny) / 2).astype('int')

            bbox_size = np.round(1.5 * (maxy - miny)).astype('int')
            break

    if bbox_size is None:
        print(f"  SKIP {subject}/{session}: no successful landmark detection")
        cap.release()
        return

    # ----- Second pass: extract face crops with temporal smoothing -----
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Align lengths: min of video frames, landmark frames, BVP length
    L = min(total_num_frame, len(bvp))

    with h5py.File(output_file, 'w') as f:
        imgs = f.create_dataset('imgs', shape=(L, STORE_SIZE, STORE_SIZE, 1),
                                dtype='uint8', chunks=(1, STORE_SIZE, STORE_SIZE, 1),
                                compression="gzip", compression_opts=4)

        bbox_half_size = int(bbox_size / 2)

        for frame_num in range(L):
            if landmark['success'][frame_num] if frame_num < total_num_frame else False:
                lm_x_ = np.array([landmark['x_%d' % i][frame_num] for i in range(68)])
                lm_y_ = np.array([landmark['y_%d' % i][frame_num] for i in range(68)])

                # Temporal smoothing (exactly as original preprocessing.py)
                lm_x = 0.9 * lm_x + 0.1 * lm_x_
                lm_y = 0.9 * lm_y + 0.1 * lm_y_

                miny = np.min(lm_y)
                maxy = np.max(lm_y)
                y_range_ext = (maxy - miny) * 0.2
                miny = miny - y_range_ext

                cnt_x = np.round((np.min(lm_x) + np.max(lm_x)) / 2).astype('int')
                cnt_y = np.round((maxy + miny) / 2).astype('int')

            ret, frame = cap.read()
            if not ret:
                print(f"  WARNING {subject}/{session}: video ended at frame {frame_num}/{L}")
                # Truncate
                L = frame_num
                break

            # Convert to grayscale for NIR
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Crop face using bbox (clip at edges, same as original)
            face = np.take(gray, range(cnt_y - bbox_half_size, cnt_y - bbox_half_size + bbox_size), 0, mode='clip')
            face = np.take(face, range(cnt_x - bbox_half_size, cnt_x - bbox_half_size + bbox_size), 1, mode='clip')

            # Resize and store as uint8
            face = cv2.resize(face, (STORE_SIZE, STORE_SIZE))
            imgs[frame_num, :, :, 0] = face  # already uint8

        # Store BVP (truncated to match)
        f.create_dataset('bvp', data=bvp[:L], dtype='float32')

    cap.release()
    print(f"  OK {subject}/{session}: {L} frames")


# =====================================================
# Main loop
# =====================================================
subjects = sorted([d for d in os.listdir(DATASET_ROOT)
                   if not d.startswith('.') and os.path.isdir(os.path.join(DATASET_ROOT, d))])

for subj in tqdm(subjects, desc="Subjects"):
    subj_path = os.path.join(DATASET_ROOT, subj)
    sessions = sorted([s for s in os.listdir(subj_path)
                       if not s.startswith('.') and os.path.isdir(os.path.join(subj_path, s))])

    for sess in sessions:
        process_session(subj, sess)

print(f"\nDone. H5 files saved to {OUTPUT_DIR}")
print(f"Total files: {len(os.listdir(OUTPUT_DIR))}")
