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
# Positional Encoding (Sine and Cosine)
# =========================
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe, persistent=False)

    def forward(self, x: torch.Tensor):
        """
        x: (B, T, d_model)
        """
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)


# =========================
# Transformer：用 8 个 TTI (W=256) 预测 1 个 TTI (W=32)
# =========================
class TransformerRecon(nn.Module):
    """
    Input: (B, 2, 64, 256)
    Output: (B, 2, 64, 32)
    """
    def __init__(self,
                 in_ch=2, H=64, W_in=256, W_out=32,
                 d_model=32, nhead=4, num_layers=4,
                 dim_feedforward=128, dropout=0.1, norm_first=True):
        super().__init__()
        self.in_ch = in_ch
        self.H = H
        self.W_in = W_in
        self.W_out = W_out
        self.in_feat = in_ch * H  # 128

        self.input_proj = nn.Linear(self.in_feat, d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=W_in)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # (B, T, d_model)
            norm_first=norm_first
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.reduce_len = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=8,
            stride=8,
            padding=0
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.in_feat)  # 128
        )

    def forward(self, x):
        # x: (B,2,64,256)
        B, C, H, W = x.shape
        assert C == self.in_ch and H == self.H and W == self.W_in, \
            f"expect (B,{self.in_ch},{self.H},{self.W_in}), got {tuple(x.shape)}"

        # (B,256,128)
        seq = x.permute(0, 3, 1, 2).contiguous().view(B, self.W_in, C * H)

        seq = self.input_proj(seq)           # (B,256,d_model)
        seq = self.pos_encoding(seq)         # (B,256,d_model)
        seq_out = self.encoder(seq)          # (B,256,d_model)

        # (B,d_model,256) -> (B,d_model,32) -> (B,32,d_model)
        seq_out = seq_out.transpose(1, 2)
        seq_out = self.reduce_len(seq_out)
        seq_out = seq_out.transpose(1, 2).contiguous()

        # (B,32,128) -> (B,2,64,32)
        step_feat = self.head(seq_out)
        step_feat = step_feat.view(B, self.W_out, self.in_ch, self.H)
        step_feat = step_feat.permute(0, 2, 3, 1).contiguous()
        return step_feat


# =========================
# Define NMSE Loss
# =========================
class NMSELoss(nn.Module):
    """
    NMSE = ||y_hat - y||^2 / (||y||^2 + eps)。
    """
    def __init__(self, eps: float = 1e-12, reduction: str = "mean"):
        super().__init__()
        assert reduction in ("none", "mean", "sum")
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff2 = (pred - target) ** 2
        num = diff2.reshape(diff2.size(0), -1).sum(dim=1)  # (B,)
        den = (target ** 2).reshape(target.size(0), -1).sum(dim=1) + self.eps
        nmse = num / den
        if self.reduction == "mean":
            return nmse.mean()
        elif self.reduction == "sum":
            return nmse.sum()
        else:
            return nmse


# =========================
# Training Configuration
# =========================
@dataclass
class Config:
    data_dir: str = r"XXXX"
    out_root: str = "XXXX"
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
# Tool function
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
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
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