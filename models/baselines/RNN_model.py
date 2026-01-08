import os
import numpy as np
from dataclasses import dataclass
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm


# =========================
# RNN model: Predicting 1 TTI (W=32) using 8 TTIs (W=256)
# =========================
class RNNRecon(nn.Module):
    """
    Input: (B, 2, 64, 256)
    Output: (B, 2, 64, 32)
    Method: Treat the width W as the sequence length; bidirectional RNN encoding → Conv1d (stride=8, kernel=8) to convert 256→32 → linear mapping → rearrangement
    """
    def __init__(self,
                 in_ch=2, H=64, W_in=256, W_out=32,
                 hidden_size=256, num_layers=4,
                 bidirectional=True, dropout=0.1, rnn_nonlinearity="tanh"):
        super().__init__()
        self.in_ch = in_ch
        self.H = H
        self.W_in = W_in
        self.W_out = W_out
        self.in_feat = in_ch * H  # 2*64=128

        self.rnn = nn.RNN(
            input_size=self.in_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=rnn_nonlinearity,  # "tanh" 或 "relu"
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,  # (B, T, F)
        )
        feat_out = hidden_size * (2 if bidirectional else 1)

        # Reduce sequence length from 256 → 32; step size = 8, kernel = 8 (divided into 8 equal TTIs)
        self.reduce_len = nn.Conv1d(
            in_channels=feat_out,
            out_channels=feat_out,
            kernel_size=8,
            stride=8,
            padding=0
        )

        # 2*64
        self.head = nn.Sequential(
            nn.LayerNorm(feat_out),
            nn.Linear(feat_out, in_ch * H)  # 128
        )

    def forward(self, x):
        # x: (B,2,64,256)
        B, C, H, W = x.shape
        assert C == self.in_ch and H == self.H and W == self.W_in, \
            f"expect (B,{self.in_ch},{self.H},{self.W_in}), got {tuple(x.shape)}"

        # C*H
        seq = x.permute(0, 3, 1, 2).contiguous().view(B, self.W_in, C * H)  # (B,256,128)

        # RNN encodder
        seq_out, _ = self.rnn(seq)  # (B,256,feat_out)

        # (B, feat_out, 256) -> (B, feat_out, 32)
        seq_out = seq_out.transpose(1, 2)              # (B,F,256)
        seq_out = self.reduce_len(seq_out)             # (B,F,32)
        seq_out = seq_out.transpose(1, 2).contiguous() # (B,32,F)

        # (B,2,64,32)
        step_feat = self.head(seq_out)                             # (B,32,128)
        step_feat = step_feat.view(B, self.W_out, self.in_ch, self.H)  # (B,32,2,64)
        step_feat = step_feat.permute(0, 2, 3, 1).contiguous()         # (B,2,64,32)
        return step_feat


# =========================
# Define NMSE Loss
# =========================
class NMSELoss(nn.Module):
    """
    NMSE = ||y_hat - y||^2 / (||y||^2 + eps)
    """
    def __init__(self, eps: float = 1e-12, reduction: str = "mean"):
        super().__init__()
        assert reduction in ("none", "mean", "sum")
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff2 = (pred - target) ** 2
        num = diff2.reshape(diff2.size(0), -1).sum(dim=1)               # (B,)
        den = (target ** 2).reshape(target.size(0), -1).sum(dim=1) + self.eps
        nmse = num / den
        if self.reduction == "mean":
            return nmse.mean()
        elif self.reduction == "sum":
            return nmse.sum()
        else:
            return nmse


# =========================
# 训练配置
# =========================
@dataclass
class Config:
    data_dir: str = r"XXXX"  # 你的数据目录
    out_root: str = "XXXXX"
    batch_size: int = 128
    num_workers: int = 1
    epochs: int = 300
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    amp: bool = True
    seed: int = 42
    save_every: int = 10

    # Warmup + Cosine
    warmup_epochs: int = 10
    eta_min: float = 1e-6

cfg = Config()


# =========================
# Utility function
# =========================
def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def to_db(x: float, eps: float = 1e-12) -> float:
    import math
    return 10.0 * math.log10(max(x, eps))


# =========================
# Data Loading
# =========================
def load_data(data_dir):
    """
      train_inputs.npy : (N, 2, 64, 256)
      train_labels.npy : (N, 2, 64, 32)
      test_inputs.npy  : (M, 2, 64, 256)
      test_labels.npy  : (M, 2, 64, 32)
    """
    Xtr = np.load(os.path.join(data_dir, "train_inputs.npy"))
    Ytr = np.load(os.path.join(data_dir, "train_labels.npy"))
    Xte = np.load(os.path.join(data_dir, "test_inputs.npy"))
    Yte = np.load(os.path.join(data_dir, "test_labels.npy"))

    Xtr = torch.from_numpy(Xtr).float()
    Ytr = torch.from_numpy(Ytr).float()
    Xte = torch.from_numpy(Xte).float()
    Yte = torch.from_numpy(Yte).float()

    assert Xtr.shape[1:] == (2, 64, 256) and Ytr.shape[1:] == (2, 64, 32)
    assert Xte.shape[1:] == (2, 64, 256) and Yte.shape[1:] == (2, 64, 32)
    return (Xtr, Ytr), (Xte, Yte)

def make_loaders(train_pair, test_pair, use_cuda):
    Xtr, Ytr = train_pair
    Xte, Yte = test_pair
    train_ds = TensorDataset(Xtr, Ytr)
    test_ds  = TensorDataset(Xte, Yte)
    train_loader = DataLoader(Xtr.shape[0] and train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=use_cuda, drop_last=False)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=use_cuda, drop_last=False)
    return train_loader, test_loader


# =========================
# AMP
# =========================
def make_amp_things(amp_enabled: bool):
    # GradScaler
    try:
        from torch.cuda.amp import GradScaler as _GradScaler  # torch<2
    except Exception:
        from torch.amp import GradScaler as _GradScaler       # torch>=2
    scaler = _GradScaler(enabled=amp_enabled)

    # autocast
    try:
        from torch.cuda.amp import autocast as _autocast_old  # torch<2
        def autocast_ctx(enabled=True):
            return _autocast_old(enabled=enabled)
    except Exception:
        from torch.amp import autocast as _autocast_new       # torch>=2
        def autocast_ctx(enabled=True):
            return _autocast_new(enabled=enabled)
    return scaler, autocast_ctx


# =========================
# Assessment
# =========================
@torch.no_grad()
def evaluate(model, loader, device, criterion, amp_enabled=True):
    model.eval()
    loss_sum, n = 0.0, 0
    _, autocast_ctx = make_amp_things(amp_enabled)
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with autocast_ctx(enabled=amp_enabled):
            pred = model(xb)
            loss = criterion(pred, yb)
        loss_sum += loss.item() * xb.size(0)
        n += xb.size(0)
    return loss_sum / max(1, n)