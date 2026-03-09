import os
import cv2
import h5py
import numpy as np
import scipy.io as sio
from tqdm import tqdm

DATASET_ROOT = "/scratch/umang.tiwari/datasets/PhysDrive(Publication)"
OUTPUT_DIR = "/scratch/umang.tiwari/datasets/PhysDrive_h5_filt"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def process_session(subject, session):

    sess_path = os.path.join(DATASET_ROOT, subject, session)

    align_dir = os.path.join(sess_path, "Align_Face")

    # Use filtered BVP (bandpass-filtered + detrended by PhysDrive authors)
    label_filt_path = os.path.join(sess_path, "Label", "BVP_Filt.mat")
    label_raw_path = os.path.join(sess_path, "Label", "BVP.mat")

    if not os.path.exists(align_dir):
        return

    # Prefer BVP_Filt.mat; fall back to BVP.mat only if filtered is unavailable
    if os.path.exists(label_filt_path):
        label_path = label_filt_path
    elif os.path.exists(label_raw_path):
        print(f"  WARNING: using raw BVP.mat for {subject}/{session}")
        label_path = label_raw_path
    else:
        return

    output_file = os.path.join(OUTPUT_DIR, f"{subject}_{session}.h5")

    if os.path.exists(output_file):
        return

    # --------------------------------------------------
    # Load BVP first to check for NaN
    # --------------------------------------------------

    bvp = sio.loadmat(label_path)["BVP"].squeeze().astype(np.float32)

    if np.isnan(bvp).any() or len(bvp) == 0:
        print(f"  SKIP {subject}/{session}: BVP contains NaN or is empty")
        return

    # --------------------------------------------------
    # Load frames
    # --------------------------------------------------

    frame_files = sorted(os.listdir(align_dir))
    N = len(frame_files)

    if N == 0:
        return

    imgs = np.zeros((N, 128, 128, 1), dtype=np.float32)

    for i, f in enumerate(frame_files):
        img_path = os.path.join(align_dir, f)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0

        imgs[i, :, :, 0] = img

    # Align lengths
    L = min(len(bvp), N)

    imgs = imgs[:L]
    bvp = bvp[:L]

    # --------------------------------------------------
    # Save H5
    # --------------------------------------------------

    with h5py.File(output_file, "w") as f:

        f.create_dataset(
            "imgs",
            data=imgs,
            dtype="float32",
            compression="gzip"
        )

        f.create_dataset(
            "bvp",
            data=bvp,
            dtype="float32"
        )


# =====================================================
# Main loop
# =====================================================
subjects = sorted(os.listdir(DATASET_ROOT))

for subj in tqdm(subjects):

    if subj.startswith('.'):
        continue

    subj_path = os.path.join(DATASET_ROOT, subj)

    if not os.path.isdir(subj_path):
        continue

    sessions = sorted(os.listdir(subj_path))

    for sess in sessions:

        if sess.startswith('.'):
            continue

        process_session(subj, sess)

print("Conversion finished.")