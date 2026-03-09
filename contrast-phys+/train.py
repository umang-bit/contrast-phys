import numpy as np
import os
import torch
from PhysNetModel import PhysNet
from loss import ContrastLoss
from IrrelevantPowerRatio import IrrelevantPowerRatio

from utils_data import *
from utils_sig import *
from torch import optim
from torch.utils.data import DataLoader
from sacred import Experiment
from sacred.observers import FileStorageObserver

ex = Experiment('model_train', save_git_info=False)


# =========================================================
# DEVICE
# =========================================================

if torch.cuda.is_available():
    device = torch.device('cuda')
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
else:
    device = torch.device('cpu')


# =========================================================
# CONFIG
# =========================================================

@ex.config
def my_config():

    # training hyperparameters
    total_epoch = 30
    lr = 1e-5

    # NIR video → single channel
    in_ch = 1

    # video properties
    fs = 30
    T = fs * 10

    # ST-rPPG block spatial size
    S = 2

    # spatiotemporal sampling
    delta_t = int(T / 2)
    K = 4

    # unsupervised: paper trains Contrast-Phys+ without labels on PhysDrive
    label_ratio = 0.0

    train_exp_name = 'default'
    result_dir = './results/%s' % train_exp_name

    os.makedirs(result_dir, exist_ok=True)
    ex.observers.append(FileStorageObserver(result_dir))


# =========================================================
# TRAINING
# =========================================================

@ex.automain
def my_main(_run, total_epoch, T, S, lr, result_dir, fs, delta_t, K, in_ch, label_ratio):

    exp_dir = result_dir + '/%d' % int(_run._id)
    os.makedirs(exp_dir, exist_ok=True)

    # -----------------------------------------------------
    # DATASET SPLIT
    # -----------------------------------------------------

    train_list, test_list = PhysDrive_split()

    np.save(exp_dir + '/train_list.npy', train_list)
    np.save(exp_dir + '/test_list.npy', test_list)

    print("Training samples:", len(train_list))
    print("Testing samples:", len(test_list))

    # -----------------------------------------------------
    # DATALOADER
    # -----------------------------------------------------

    dataset = H5Dataset(train_list, T, label_ratio)

    dataloader = DataLoader(
        dataset,
        batch_size=2,        # two videos for contrastive learning
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = PhysNet(S, in_ch=in_ch).to(device).train()

    loss_func = ContrastLoss(
        delta_t,
        K,
        fs,
        high_pass=40,
        low_pass=250
    )

    IPR = IrrelevantPowerRatio(
        Fs=fs,
        high_pass=40,
        low_pass=250
    )

    opt = optim.AdamW(model.parameters(), lr=lr)

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    for e in range(total_epoch):

        print("\nEpoch:", e)

        for it in range(np.round(300 / (T / fs)).astype('int')):  # PhysDrive sessions ~300s, each clip T/fs=10s
            for imgs, GT_sig, label_flag in dataloader:

                imgs = imgs.to(device)
                GT_sig = GT_sig.to(device)
                label_flag = label_flag.to(device)

                # forward
                model_output = model(imgs)

                rppg = model_output[:, -1]

                # loss
                loss, p_loss, n_loss, p_loss_gt, n_loss_gt = loss_func(
                    model_output,
                    GT_sig,
                    label_flag
                )

                # optimization
                opt.zero_grad()
                loss.backward()
                opt.step()

                # irrelevant power ratio
                ipr = torch.mean(IPR(rppg.clone().detach()))

                # logging
                ex.log_scalar("loss", loss.item())
                ex.log_scalar("p_loss", p_loss.item())
                ex.log_scalar("n_loss", n_loss.item())
                ex.log_scalar("p_loss_gt", p_loss_gt.item())
                ex.log_scalar("n_loss_gt", n_loss_gt.item())
                ex.log_scalar("ipr", ipr.item())

        # save checkpoint
        torch.save(model.state_dict(), exp_dir + '/epoch%d.pt' % e)