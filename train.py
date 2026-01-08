import os
import numpy as np
from dataclasses import dataclass
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from models_mae_8TTi_NMSE_multi import build_mae_channel_target_hop3


@dataclass
class Config:
    data_dir: str = r"XXXX"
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
    # LR 调度（Warmup + Cosine）
    warmup_epochs: int = 10
    eta_min: float = 1e-6

cfg = Config()

def timestamp(): return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def set_seed(s=42):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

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
    return (torch.from_numpy(Xtr).float(),
            torch.from_numpy(Ytr).float(),
            torch.from_numpy(Xte).float(),
            torch.from_numpy(Yte).float())

class TTIDataset(torch.utils.data.Dataset):
    # Directly return (x_input, y_future), with concatenation handled internally by the model's forward pass.
    def __init__(self, X, Y):
        self.X, self.Y = X, Y
        assert self.X.shape[1:] == (2, 64, 256), f"X shape wrong: {self.X.shape}"
        assert self.Y.shape[1:] == (2, 64, 32),  f"Y shape wrong: {self.Y.shape}"
        assert len(self.X) == len(self.Y)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        return self.X[i], self.Y[i]  # (2,64,256), (2,64,32)

def make_loaders(Xtr, Ytr, Xte, Yte, use_cuda):
    train_ds = TTIDataset(Xtr, Ytr)
    test_ds  = TTIDataset(Xte, Yte)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=use_cuda, drop_last=False)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=use_cuda, drop_last=False)
    return train_loader, test_loader

def make_amp_things(amp_enabled: bool):
    try:
        from torch.cuda.amp import GradScaler as _GradScaler  # torch<2
    except Exception:
        from torch.amp import GradScaler as _GradScaler       # type: ignore
    scaler = _GradScaler(enabled=amp_enabled)

    try:
        from torch.cuda.amp import autocast as _autocast_old  # torch<2
        def autocast_ctx(enabled=True):
            return _autocast_old(enabled=enabled)
    except Exception:
        from torch.amp import autocast as _autocast_new       # torch>=2
        def autocast_ctx(enabled=True):
            return _autocast_new(enabled=enabled)
    return scaler, autocast_ctx

@torch.no_grad()
def evaluate(model, loader, device, amp_enabled=True):
    model.eval()
    loss_sum, nmse_db_sum, n = 0.0, 0.0, 0
    _, autocast_ctx = make_amp_things(amp_enabled)
    for x_input, y_future in loader:
        xb = x_input.to(device, non_blocking=True)
        yb = y_future.to(device, non_blocking=True)
        with autocast_ctx(enabled=amp_enabled):
            loss, pred, mask, loss_dict = model(xb, yb)
        bs = xb.size(0)
        loss_sum += loss.item() * bs
        nmse_db_sum += loss_dict["nmse_db"].item() * bs
        n += bs
    return loss_sum / max(n, 1), nmse_db_sum / max(n, 1)

def main():
    set_seed(cfg.seed)

    run_dir = os.path.join(cfg.out_root, timestamp()); ensure_dir(run_dir)
    ckpt_dir = os.path.join(run_dir, "checkpoints"); ensure_dir(ckpt_dir)
    log_path = os.path.join(run_dir, "training.log")
    with open(log_path, "w", encoding="utf-8") as f: f.write("")

    Xtr, Ytr, Xte, Yte = load_data(cfg.data_dir)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:3" if use_cuda else "cpu")
    train_loader, test_loader = make_loaders(Xtr, Ytr, Xte, Yte, use_cuda)

    model = build_mae_channel_target_hop3().to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: total={total:,}, trainable={trainable:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Warmup + Cosine
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    warmup = LinearLR(optimizer, start_factor=0.2, total_iters=cfg.warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.epochs - cfg.warmup_epochs, eta_min=cfg.eta_min)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[cfg.warmup_epochs])

    scaler, autocast_ctx = make_amp_things(cfg.amp)

    best = float('inf')
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_running, nmse_db_running, seen = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", ncols=110)

        for x_input, y_future in pbar:
            xb = x_input.to(device, non_blocking=True)
            yb = y_future.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(enabled=cfg.amp):
                # New Model
                loss, pred, mask, loss_dict = model(xb, yb)

            scaler.scale(loss).backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = xb.size(0)
            loss_running += loss.item() * bs
            nmse_db_running += loss_dict["nmse_db"].item() * bs
            seen += bs
            pbar.set_postfix(nmse=f"{loss.item():.4e}", nmse_db=f"{loss_dict['nmse_db'].item():.2f} dB")

        train_loss = loss_running / seen
        train_nmse_db = nmse_db_running / seen
        test_loss, test_nmse_db = evaluate(model, test_loader, device, amp_enabled=cfg.amp)

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        line = (
            f"epoch: {epoch}, "
            f"train_nmse: {train_loss:.6e} ({train_nmse_db:.2f} dB), "
            f"test_nmse: {test_loss:.6e} ({test_nmse_db:.2f} dB), "
            f"lr: {lr_now:.6g}"
        )
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        if epoch % cfg.save_every == 0:
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "test_nmse": test_loss, "lr": lr_now},
                os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt")
            )

        if test_loss < best - 1e-12:
            best = test_loss
            torch.save(
                {"model": model.state_dict(), "best_test_nmse": best, "epoch": epoch},
                os.path.join(run_dir, "best.pt")
            )

    torch.save(
        {"model": model.state_dict(), "final_test_nmse": test_loss, "epoch": cfg.epochs},
        os.path.join(run_dir, "last.pt")
    )

if __name__ == "__main__":
    main()