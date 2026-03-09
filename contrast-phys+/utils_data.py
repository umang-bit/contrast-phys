import numpy as np
import os
import h5py
from torch.utils.data import Dataset
import glob


# --------------------------------------------------------
# DATASET SPLITS
# --------------------------------------------------------

def PhysDrive_split():

    h5_dir = "/scratch/umang.tiwari/datasets/PhysDrive_h5_openface"

    all_files = sorted(glob.glob(h5_dir + "/*.h5"))

    subjects = sorted(list(set([os.path.basename(f).split("_")[0] for f in all_files])))

    n = len(subjects)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)

    train_subjects = subjects[:n_train]
    val_subjects = subjects[n_train:n_train + n_val]
    test_subjects = subjects[n_train + n_val:]

    train_list = []
    test_list = []

    for f in all_files:

        sub = os.path.basename(f).split("_")[0]

        if sub in train_subjects:
            train_list.append(f)
        elif sub in test_subjects:
            test_list.append(f)
        # val_subjects are excluded (not used by contrast-phys+)

    return train_list, test_list


# --------------------------------------------------------
# DATASET LOADER
# --------------------------------------------------------

class H5Dataset(Dataset):

    def __init__(self, train_list, T, label_ratio):

        self.train_list = np.random.permutation(train_list)

        self.T = T

        self.label_sample_number = int(len(self.train_list) * label_ratio)


    def __len__(self):

        return len(self.train_list)


    def __getitem__(self, idx):

        while True:

            if idx < self.label_sample_number:
                label_flag = np.float32(1)
            else:
                label_flag = np.float32(0)

            try:

                with h5py.File(self.train_list[idx], 'r') as f:

                    imgs = f['imgs']
                    bvp_signal = f['bvp']

                    img_length = min(imgs.shape[0], bvp_signal.shape[0])

                    if img_length < 2:
                        idx = np.random.randint(len(self.train_list))
                        continue

                    if img_length <= self.T:
                        idx_start = 0
                    else:
                        idx_start = np.random.randint(0, img_length - self.T)

                    idx_end = idx_start + self.T

                    img_seq = imgs[idx_start:idx_end]
                    bvp = bvp_signal[idx_start:idx_end]

                    if img_seq.shape[0] == 0:
                        idx = np.random.randint(len(self.train_list))
                        continue

                    img_seq = img_seq.astype("float32")
                    bvp = bvp.astype("float32")

                    # skip clips where the BVP signal is constant (sensor plateau)
                    if bvp.std() < 1e-6:
                        idx = np.random.randint(len(self.train_list))
                        continue

                    if img_seq.shape[0] < self.T:

                        pad_len = self.T - img_seq.shape[0]

                        img_pad = np.repeat(img_seq[-1:], pad_len, axis=0)
                        bvp_pad = np.repeat(bvp[-1:], pad_len, axis=0)

                        img_seq = np.concatenate([img_seq, img_pad], axis=0)
                        bvp = np.concatenate([bvp, bvp_pad], axis=0)

                    img_seq = img_seq[:self.T]
                    bvp = bvp[:self.T]

                    img_seq = np.transpose(img_seq, (3,0,1,2))

                    return img_seq, bvp, label_flag

            except:
                idx = np.random.randint(len(self.train_list))


# --------------------------------------------------------
# TEST
# --------------------------------------------------------

if __name__ == "__main__":

    train_list, val_list = PhysDrive_split()

    dataset = H5Dataset(train_list, 300, 1.0)

    img, bvp, label = dataset[0]

    print(img.shape)
    print(bvp.shape)