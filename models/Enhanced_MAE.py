import math
import torch
import torch.nn as nn
from functools import partial
from typing import Optional, Tuple, Dict

# ---------------- assistance ----------------
def build_2d_sincos_pos_embed(embed_dim: int, grid_hw: Tuple[int, int], cls_token: bool = False, device=None):
    H, W = grid_hw
    device = device or torch.device("cpu")
    gy = torch.arange(H, dtype=torch.float32, device=device)
    gx = torch.arange(W, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(gy, gx, indexing='ij')

    def pe1d(dim, pos):
        assert dim % 2 == 0
        omega = torch.arange(dim // 2, dtype=torch.float32, device=device)
        omega = 1.0 / (10000 ** (omega / (dim / 2)))
        out = torch.einsum('p,d->pd', pos.reshape(-1), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    emb_y = pe1d(embed_dim // 2, gy)
    emb_x = pe1d(embed_dim // 2, gx)
    emb = torch.cat([emb_y, emb_x], dim=1)  # (HW, dim)
    if cls_token:
        cls = torch.zeros(1, embed_dim, device=device)
        emb = torch.cat([cls, emb], dim=0)
    return emb.unsqueeze(0)  # (1, 1+HW or HW, dim)

def nmse_and_db(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12):
    diff = (pred - target).reshape(pred.size(0), -1)
    tgt  = target.reshape(target.size(0), -1)
    nmse = (diff.pow(2).sum(dim=1)) / (tgt.pow(2).sum(dim=1) + eps)  # (B,)
    nmse_mean = nmse.mean()
    nmse_db = 10.0 * torch.log10(torch.clamp(nmse_mean, min=eps))
    return nmse_mean, nmse_db

# Linear Indexing -> Gather by Index
def gather_tokens(x_tokens, keep_idx_sorted):
    return torch.gather(x_tokens, 1, keep_idx_sorted.unsqueeze(-1).expand(-1, -1, x_tokens.size(-1)))

# ---------------- model ----------------
class MAEChannelTargetHop3(nn.Module):
    """
    Multi-scale fusion with a shared starting point:
    - Coarse (8x32) grid = (8,9): Take 1 from each of the historical columns 0..7 (row r_c = (start hop * c) % 8)
    - Fine-W (8x16) grid = (8,18): For each c, take the same row r_c, fine columns {2c, 2c + 1} → 16 (avoiding 16,17)
    - Fine-H (4x32) grid = (16,9): For each c, take the same column c, fine rows {2r_c, 2r_c + 1} → 16 (columns do not reach 8)
    After encoder fusion, only the first 18 tokens are sent to the decoder to reconstruct the target columns of coarse (column 8).
    forward returns: loss, pred, mask_coarse, loss_dict
    """
    def __init__(self,
                 img_size: Tuple[int, int] = (64, 288),
                 in_chans: int = 2,
                 embed_dim: int = 128,
                 depth: int = 4,
                 num_heads: int = 8,
                 mlp_ratio: float = 4.,
                 decoder_embed_dim: int = 256,
                 decoder_depth: int = 3,
                 decoder_num_heads: int = 8,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 hop_step: int = 3,                   # It just needs to be coprime with 8: 1/3/5/7
                 target_col_coarse: int = 8):
        super().__init__()

        self.img_size = img_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.hop_step = hop_step
        self.target_col = target_col_coarse

        H, W = img_size

        # ---- Three-way Patch ----
        # Coarse
        self.ph_c, self.pw_c = 8, 32
        self.gh_c, self.gw_c = H // self.ph_c, W // self.pw_c  # 8,9
        assert (self.gh_c, self.gw_c) == (8, 9), "coarse 期望 grid=(8,9)"
        self.patch_c = nn.Conv2d(in_chans, embed_dim, (self.ph_c, self.pw_c), (self.ph_c, self.pw_c), bias=True)
        # Fine-W
        self.ph_w, self.pw_w = 8, 16
        self.gh_w, self.gw_w = H // self.ph_w, W // self.pw_w  # 8,18
        self.patch_w = nn.Conv2d(in_chans, embed_dim, (self.ph_w, self.pw_w), (self.ph_w, self.pw_w), bias=True)
        # Fine-H
        self.ph_h, self.pw_h = 4, 32
        self.gh_h, self.gw_h = H // self.ph_h, W // self.pw_h  # 16,9
        self.patch_h = nn.Conv2d(in_chans, embed_dim, (self.ph_h, self.pw_h), (self.ph_h, self.pw_h), bias=True)

        # ---- Positional Encoding ----
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.register_buffer("pos_c", build_2d_sincos_pos_embed(embed_dim, (self.gh_c, self.gw_c), True, 'cpu'),
                             persistent=False)  # (1,1+72,C)
        self.register_buffer("pos_w", build_2d_sincos_pos_embed(embed_dim, (self.gh_w, self.gw_w), False, 'cpu'),
                             persistent=False)  # (1,8*18,C)
        self.register_buffer("pos_h", build_2d_sincos_pos_embed(embed_dim, (self.gh_h, self.gw_h), False, 'cpu'),
                             persistent=False)  # (1,16*9,C)

        # ---- Encoder (MHA MLP) ----
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_dim, eps=1e-6),
                nn.MultiheadAttention(embed_dim, num_heads, batch_first=True),
                nn.LayerNorm(embed_dim, eps=1e-6),
                nn.Sequential(
                    nn.Linear(embed_dim, int(embed_dim*mlp_ratio)),
                    nn.GELU(),
                    nn.Linear(int(embed_dim*mlp_ratio), embed_dim),
                )
            ) for _ in range(depth)
        ])
        self.pre_norm = norm_layer(embed_dim)
        self.post_norm = norm_layer(embed_dim)

        # ---- Decoder (coarse) ----
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.register_buffer("pos_dec",
                             build_2d_sincos_pos_embed(decoder_embed_dim, (self.gh_c, self.gw_c), True, 'cpu'),
                             persistent=False)
        self.decoder_blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(decoder_embed_dim, eps=1e-6),
                nn.MultiheadAttention(decoder_embed_dim, decoder_num_heads, batch_first=True),
                nn.LayerNorm(decoder_embed_dim, eps=1e-6),
                nn.Sequential(
                    nn.Linear(decoder_embed_dim, int(decoder_embed_dim*mlp_ratio)),
                    nn.GELU(),
                    nn.Linear(int(decoder_embed_dim*mlp_ratio), decoder_embed_dim),
                )
            ) for _ in range(decoder_depth)
        ])
        self.decoder_norm = norm_layer(decoder_embed_dim)

        self.out_patch_dim = in_chans * self.ph_c * self.pw_c  # 2*8*32=512
        self.head = nn.Linear(decoder_embed_dim, self.out_patch_dim)

        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias, 0.)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0.)
            nn.init.constant_(m.weight, 1.)

    # ---------- Shared Starting Point: One Sampling, Three Branches Shared ----------
    def _sample_rows_coarse(self, B: int, device, generator=None):
        """
        Return:
        rows_c: (B,8) Row index for each column c=0..7, r_c = (start + hop*c) % 8
        cols_c: (8,) Base columns 0..7
        start: (B,1) Shared starting point (can be returned if logging is needed)
        """
        Gh = self.gh_c  # 8
        assert math.gcd(Gh, self.hop_step) == 1
        cols = torch.arange(0, self.gw_c-1, device=device)  # 0..7
        if generator is None:
            generator = torch.Generator(device=device)
        start = torch.randint(0, Gh, (B,1), device=device, generator=generator)
        rows = (start + self.hop_step * cols.view(1, -1)) % Gh  # (B,8)
        return rows, cols, start

    # ---------- Three-way token retrieval (aligned to the same track) ----------
    def _coarse_query_and_mask(self, x_concat: torch.Tensor, rows_c: torch.Tensor, cols_c: torch.Tensor):
        B = x_concat.size(0)
        device = x_concat.device

        x = self.patch_c(x_concat).flatten(2).transpose(1, 2)        # (B,72,C)
        x = x + self.pos_c[:, 1:, :].to(device)

        keep_idx = rows_c * self.gw_c + cols_c.view(1, -1)           # (B,8)

        L = self.gh_c * self.gw_c                                     # 72
        mask_full = torch.ones(B, L, dtype=torch.bool, device=device)
        mask_full.scatter_(1, keep_idx, False)

        keep_sorted, _ = torch.sort(keep_idx, dim=1)
        all_idx = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        keep_map = torch.zeros(B, L, dtype=torch.bool, device=device)
        keep_map.scatter_(1, keep_sorted, True)
        mask_idx_sorted = all_idx[~keep_map].view(B, -1)
        ids_cat = torch.cat([keep_sorted, mask_idx_sorted], dim=1)
        ids_restore = torch.argsort(ids_cat, dim=1)

        x_keep = gather_tokens(x, keep_sorted)                        # (B,8,C)
        cls = (self.cls_token + self.pos_c[:, :1, :]).to(device).expand(B, -1, -1)
        q_tokens = torch.cat([cls, x_keep], dim=1)                    # (B,9,C)
        return q_tokens, mask_full, ids_restore

    def _fineW_tokens(self, x_concat: torch.Tensor, rows_c: torch.Tensor, cols_c: torch.Tensor):
        B = x_concat.size(0); device = x_concat.device
        x = self.patch_w(x_concat).flatten(2).transpose(1, 2)        # (B,8*18,C)
        x = x + self.pos_w.to(device)

        # Detailed mapping: 0..15 corresponds to coarse 0..7 {2c, 2c 1}
        cols_pair = torch.stack([2*cols_c, 2*cols_c + 1], dim=0)      # (2,8)
        cols_pair = cols_pair.view(-1).to(device)                     # (16,)
        rows_rep = rows_c.repeat_interleave(2, dim=1)                 # (B,16)

        keep_idx = rows_rep * self.gw_w + cols_pair.view(1, -1)       # (B,16)
        keep_sorted, _ = torch.sort(keep_idx, dim=1)
        return gather_tokens(x, keep_sorted)                          # (B,16,C)

    def _fineH_tokens(self, x_concat: torch.Tensor, rows_c: torch.Tensor, cols_c: torch.Tensor):
        B = x_concat.size(0); device = x_concat.device
        x = self.patch_h(x_concat).flatten(2).transpose(1, 2)        # (B,16*9,C)
        x = x + self.pos_h.to(device)

        rows_pair = torch.stack([2*rows_c, 2*rows_c + 1], dim=2)      # (B,8,2)
        rows_pair = rows_pair.view(B, -1)                              # (B,16)
        cols_rep = cols_c.view(1, -1).repeat_interleave(2, dim=1)      # (1,16) in 0..7

        keep_idx = rows_pair * self.gw_h + cols_rep                    # (B,16)
        keep_sorted, _ = torch.sort(keep_idx, dim=1)
        return gather_tokens(x, keep_sorted)                           # (B,16,C)

    # ---------- Encoder Fusion ----------
    def forward_encoder_multi(self, x_concat: torch.Tensor, generator=None):
        B = x_concat.size(0); device = x_concat.device
        # # Shared starting point → 8 (row, col) of the main stem
        rows_c, cols_c, _ = self._sample_rows_coarse(B, device, generator)

        q_tokens, mask_coarse, ids_restore = self._coarse_query_and_mask(x_concat, rows_c, cols_c)
        t_w = self._fineW_tokens(x_concat, rows_c, cols_c)  # (B,16,C)
        t_h = self._fineH_tokens(x_concat, rows_c, cols_c)  # (B,16,C)

        x = torch.cat([q_tokens, t_w, t_h], dim=1)          # (B, 1+8+16+16 = 41, C)
        x = self.pre_norm(x)
        for seq in self.blocks:
            ln1, mha, ln2, mlp = seq
            x_res = x
            x = ln1(x)
            x, _ = mha(x, x, x, need_weights=False)
            x = x_res + x
            x_res = x
            x = ln2(x)
            x = x_res + mlp(x)
        x = self.post_norm(x)

        latent = x[:, :1+8, :]                              # 1+8
        return latent, mask_coarse, ids_restore

    # ---------- Decoder ----------
    def forward_decoder(self, latent: torch.Tensor, ids_restore: torch.Tensor):
        x = self.decoder_embed(latent)                      # (B,1+8,Cdec)
        B, Lk, Cdec = x.shape
        L = self.gh_c * self.gw_c                           # 72
        mask_len = L - (Lk - 1)                             # 64
        mask_tokens = self.mask_token.expand(B, mask_len, Cdec)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)   # (B,72,Cdec)
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).expand(-1, -1, Cdec))
        x = torch.cat([x[:, :1, :], x_], dim=1)             # (B,73,Cdec)
        x = x + self.pos_dec.to(x.device)

        for seq in self.decoder_blocks:
            ln1, mha, ln2, mlp = seq
            x_res = x
            x = ln1(x)
            x, _ = mha(x, x, x, need_weights=False)
            x = x_res + x
            x_res = x
            x = ln2(x)
            x = x_res + mlp(x)

        x = self.decoder_norm(x)
        x = x[:, 1:, :].view(B, self.gh_c, self.gw_c, Cdec)  # (B,8,9,Cdec)
        return x

    # ---------- Restore target column ----------
    def decode_target_column(self, x_grid: torch.Tensor):
        B, H, W, Cdec = x_grid.shape
        tgt = x_grid[:, :, self.target_col, :]     # (B,8,Cdec)
        tgt = self.head(tgt)                       # (B,8,512)
        C = self.in_chans
        tgt = tgt.view(B, H, C, self.ph_c, self.pw_c)        # (B,8,2,8,32)
        tgt = tgt.permute(0, 2, 1, 3, 4).contiguous()        # (B,2,8,8,32)
        tgt = tgt.view(B, C, H*self.ph_c, self.pw_c)         # (B,2,64,32)
        return tgt

    # ---------- Forward ----------
    def forward(self, x_input: torch.Tensor, y_label: torch.Tensor, generator: Optional[torch.Generator] = None):
        x_concat = torch.cat([x_input, y_label], dim=3)      # (B,2,64,288)
        latent, mask, ids_restore = self.forward_encoder_multi(x_concat, generator=generator)
        x_grid = self.forward_decoder(latent, ids_restore)
        pred = self.decode_target_column(x_grid)             # (B,2,64,32)
        nmse_mean, nmse_db = nmse_and_db(pred, y_label)
        loss = nmse_mean
        loss_dict: Dict[str, torch.Tensor] = {"nmse": nmse_mean, "nmse_db": nmse_db}
        return loss, pred, mask, loss_dict

def build_mae_channel_target_hop3(**kwargs) -> MAEChannelTargetHop3:
    return MAEChannelTargetHop3(
        img_size=(64, 288),
        in_chans=2,
        embed_dim=128, depth=4, num_heads=8, mlp_ratio=4.,
        decoder_embed_dim=256, decoder_depth=3, decoder_num_heads=8,
        hop_step=3, target_col_coarse=8,
        **kwargs
    )