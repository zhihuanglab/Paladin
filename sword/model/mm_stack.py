"""Sword (formerly MMPatchSTACK) — STACK-inspired multi-modal per-patch model.

Adapts Arc Institute's STACK (`stack.models.core.base.StateICLModelBase`) from single-cell RNA
to per-patch multi-modal tissue predictions with spatial cell-sets:

  - "cell"      = an H&E patch (256 px @ 20× on a 512-px level-0 grid)
  - "cell set"  = a spatial neighborhood: an anchor patch + its K-1 nearest neighbors
                  from the pre-computed per-slide cKDTree in `joint_input_whole.h5`
  - "gene modules" -> "multi-modal modules": per-modality tokenizer emits
                  n_hidden_v module tokens (Σ_v n_hidden_v = 72 by default).
                  Cross-modality integration happens via intra-patch attention
                  over the module axis.

Architecture:
  1. Per-modality tokenizer (5 Linear heads) + modality-identity emb + module-position emb
  2. 2-D Fourier spatial positional encoding added to every module token at layer 0
  3. L transformer layers (subclassed from STACK's TabularAttentionLayer) with
     a spatial-relative bias `Linear(2 → n_heads)` added to inter-patch attention
  4. Per-modality Gaussian NLL reconstruction heads on the K-factor bottleneck
  5. Sliced-Wasserstein regularizer on the per-patch embedding
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Inlined STACK primitives (from arc_stack 0.1.3 — small enough to embed;
# the rapids-24 env doesn't have the `stack` package installed).
# Sources verified against:
#   <PATH_TO_HOME_YANCUI>
#     modules/attention.py::MultiHeadAttention
#     modules/regularizers.py::SlicedWassersteinDistance
# ============================================================
class MultiHeadAttention(nn.Module):
    """Verbatim copy of stack.modules.attention.MultiHeadAttention."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model  = d_model
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.scale    = self.head_dim ** -0.5
        self.qkv      = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj     = nn.Linear(d_model, d_model)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None and attn_mask.dtype == torch.bool:
            m = attn_mask
            while m.ndim < 4: m = m.unsqueeze(0)
            scores = scores.masked_fill(m, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, T, self.d_model)
        return self.proj(out), None


class SlicedWassersteinDistance:
    """Verbatim copy of stack.modules.regularizers.SlicedWassersteinDistance."""
    def __init__(self, n_proj: int = 64):
        self.n_proj = n_proj

    def __call__(self, x, y, n_proj=None):
        if x.shape != y.shape:
            raise ValueError("Input tensors must have identical shapes")
        num_proj = n_proj or self.n_proj
        _, _, latent_dim = x.shape
        p = torch.randn(num_proj, latent_dim, device=x.device)
        p = p / p.norm(dim=1, keepdim=True)
        x_proj = x @ p.t()
        y_proj = y @ p.t()
        x_sorted, _ = torch.sort(x_proj, dim=1)
        y_sorted, _ = torch.sort(y_proj, dim=1)
        return ((x_sorted - y_sorted) ** 2).mean()


# ============================================================
# 2-D spatial positional encoding
# ============================================================
class FourierPos2D(nn.Module):
    """Fixed sin/cos Fourier features over (x, y), projected to `token_dim`.

    x/y are divided by `stride_px` to bring the base frequency near 1 rad/patch.
    """
    def __init__(self, n_freqs: int, token_dim: int, stride_px: float = 512.0):
        super().__init__()
        # Frequencies log-spaced from 2π/1 to 2π/64 patches
        freqs = 2 * math.pi * torch.logspace(0, -6, n_freqs, base=2.0)  # (n_freqs,)
        self.register_buffer("freqs", freqs)
        self.stride_px = stride_px
        self.proj = nn.Linear(4 * n_freqs, token_dim)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:  # (B, K, 2) -> (B, K, token_dim)
        c = coords.float() / self.stride_px                    # (B, K, 2)
        # (B, K, 2, n_freqs)
        phase = c.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1)
        feats = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)  # (B,K,2,2n_freqs)
        feats = feats.flatten(-2)                                          # (B,K, 4n_freqs)
        return self.proj(feats)                                            # (B,K, token_dim)


# ============================================================
# Attention layer with 2-D relative-position bias on inter-patch axis
# ============================================================
class SpatialTabularLayer(nn.Module):
    """STACK's dual-attention (intra-cell modules + inter-cell) with spatial bias.

    Reuses `MultiHeadAttention` from stack.modules.attention. Adds a per-head
    additive bias to the inter-cell (inter-patch) attention scores derived from
    pairwise (Δx, Δy) via a small MLP.

    Layout at forward time:
      x: (B, K, N_mod, token_dim)
    """
    def __init__(
        self,
        token_dim: int,
        n_mod: int,
        n_heads_intra: int = 8,
        n_heads_inter: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        # intra-patch attention: token_dim across modules
        heads_intra = n_heads_intra
        if token_dim % heads_intra != 0:
            for h in range(min(heads_intra, token_dim), 0, -1):
                if token_dim % h == 0:
                    heads_intra = h; break
        self.intra_attn = MultiHeadAttention(token_dim, heads_intra, dropout)
        self.intra_norm = nn.LayerNorm(token_dim)

        # inter-patch attention: n_mod*token_dim per patch
        inter_dim = n_mod * token_dim
        heads_inter = n_heads_inter
        while inter_dim % heads_inter != 0 and heads_inter > 1:
            heads_inter -= 1
        self.inter_attn = MultiHeadAttention(inter_dim, heads_inter, dropout)
        self.inter_norm = nn.LayerNorm(inter_dim)
        self.n_heads_inter = heads_inter

        hidden = token_dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(token_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, token_dim), nn.Dropout(dropout),
        )
        self.mlp_norm = nn.LayerNorm(token_dim)

    def _apply_inter_with_bias(self, x_gene: torch.Tensor, spatial_bias: Optional[torch.Tensor]):
        """Do inter-patch attention with an additive per-head bias.

        Because MultiHeadAttention doesn't expose additive-bias, we replicate its
        forward here for the inter axis. `x_gene`: (B, K, inter_dim).
        """
        B, K, D = x_gene.shape
        h = self.n_heads_inter
        d = D // h
        qkv = self.inter_attn.qkv(x_gene).reshape(B, K, 3, h, d)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                       # (B, h, K, d) each
        scores = (q @ k.transpose(-2, -1)) * (d ** -0.5)            # (B, h, K, K)
        if spatial_bias is not None:
            scores = scores + spatial_bias                          # broadcast (B, h, K, K)
        attn = self.inter_attn.dropout(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, K, D)
        return self.inter_attn.proj(out)

    def forward(
        self,
        x: torch.Tensor,                    # (B, K, N_mod, token_dim)
        module_pos: torch.Tensor,           # (N_mod, token_dim), added at every layer
        spatial_bias: Optional[torch.Tensor] = None,  # (B, n_heads_inter, K, K)
    ) -> torch.Tensor:
        B, K, N_mod, td = x.shape

        # ---- intra-patch attention (across module tokens)
        x_cell = x.reshape(B * K, N_mod, td) + module_pos.unsqueeze(0)
        out, _ = self.intra_attn(x_cell)
        x_cell = self.intra_norm(x_cell + out)
        x = x_cell.reshape(B, K, N_mod, td)

        # ---- inter-patch attention (across K patches)
        x_gene = x.reshape(B, K, N_mod * td)
        inter_out = self._apply_inter_with_bias(x_gene, spatial_bias)
        x_gene = self.inter_norm(x_gene + inter_out)
        x = x_gene.reshape(B, K, N_mod, td)

        # ---- MLP (token-wise)
        x_flat = x.reshape(-1, td)
        x_flat = self.mlp_norm(x_flat + self.mlp(x_flat))
        return x_flat.reshape(B, K, N_mod, td)


# ============================================================
# Multi-modal tokenizer
# ============================================================
class MMTokenizer(nn.Module):
    """One Linear head per modality producing (n_hidden_v, token_dim) module tokens."""
    def __init__(
        self,
        view_dims: Dict[str, int],
        n_hidden_per: Dict[str, int],
        token_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.views       = list(view_dims.keys())
        self.view_dims   = view_dims
        self.n_hidden    = n_hidden_per
        self.token_dim   = token_dim
        self.n_mod_total = sum(n_hidden_per[v] for v in self.views)

        self.heads = nn.ModuleDict({
            v: nn.Sequential(
                nn.Linear(view_dims[v], n_hidden_per[v] * token_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ) for v in self.views
        })
        # modality-identity emb (one vector per view, broadcast over modules & patches)
        self.modality_emb = nn.ParameterDict({
            v: nn.Parameter(torch.randn(1, 1, 1, token_dim) * 0.02) for v in self.views
        })
        # per-view module-position emb (STACK's gene_pos_embedding, per modality)
        self.module_pos = nn.ParameterDict({
            v: nn.Parameter(torch.randn(n_hidden_per[v], token_dim) * 0.02) for v in self.views
        })

        # cache the offset of each view's module block for later per-view slicing
        offsets = {}
        cur = 0
        for v in self.views:
            offsets[v] = (cur, cur + n_hidden_per[v])
            cur += n_hidden_per[v]
        self.offsets = offsets

    def forward(
        self,
        x: Dict[str, torch.Tensor],       # {v: (B, K, D_v)}
        present: Optional[torch.Tensor],  # (B, V) bool, or None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # returns (tokens (B, K, N_mod, td), module_pos_flat (N_mod, td))
        toks = []
        module_pos_parts = []
        first = x[self.views[0]]
        B, K = first.shape[0], first.shape[1]
        for i, v in enumerate(self.views):
            t = self.heads[v](x[v]).view(B, K, self.n_hidden[v], self.token_dim)
            t = t + self.modality_emb[v]  # (1, 1, 1, td) broadcasts
            if present is not None:
                pres = present[:, i].view(B, 1, 1, 1).float()
                t = t * pres
            toks.append(t)
            module_pos_parts.append(self.module_pos[v])
        tokens = torch.cat(toks, dim=2)                                 # (B, K, N_mod, td)
        module_pos = torch.cat(module_pos_parts, dim=0)                 # (N_mod, td)
        return tokens, module_pos


# ============================================================
# MMPatchSTACK — top-level model
# ============================================================
class MMPatchSTACK(nn.Module):
    def __init__(
        self,
        view_dims: Dict[str, int],
        n_hidden_per: Dict[str, int],
        token_dim: int = 16,
        n_layers: int = 4,
        n_heads_intra: int = 8,
        n_heads_inter: int = 4,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        n_factors: int = 15,
        n_fourier: int = 16,
        stride_px: float = 512.0,
        sw_weight: float = 0.1,
        n_proj: int = 64,
        mask_rate_min: float = 0.15,
        mask_rate_max: float = 0.50,
        p_whole_modality_drop: float = 0.5,
        w_view: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.views       = list(view_dims.keys())
        self.view_dims   = view_dims
        self.n_hidden    = n_hidden_per
        self.token_dim   = token_dim
        self.n_factors   = n_factors
        self.sw_weight   = sw_weight
        self.mask_rate_min = mask_rate_min
        self.mask_rate_max = mask_rate_max
        self.p_whole_modality_drop = p_whole_modality_drop

        self.tokenizer = MMTokenizer(view_dims, n_hidden_per, token_dim, dropout)
        self.fourier   = FourierPos2D(n_fourier, token_dim, stride_px)

        n_mod = self.tokenizer.n_mod_total
        self.n_mod = n_mod
        embed_dim = n_mod * token_dim
        self.embed_dim = embed_dim

        # inter-patch spatial relative bias
        self.spatial_bias_mlp = nn.Sequential(
            nn.Linear(2, 32), nn.GELU(),
            nn.Linear(32, n_heads_inter),
        )

        self.layers = nn.ModuleList([
            SpatialTabularLayer(
                token_dim=token_dim, n_mod=n_mod,
                n_heads_intra=n_heads_intra, n_heads_inter=n_heads_inter,
                mlp_ratio=mlp_ratio, dropout=dropout,
            ) for _ in range(n_layers)
        ])

        # K-factor bottleneck (embed -> Z)
        self.to_Z = nn.Linear(embed_dim, n_factors, bias=False)

        # per-modality reconstruction: Z -> (mu, log_sigma) per feature
        self.recon = nn.ModuleDict({
            v: nn.Sequential(
                nn.Linear(n_factors, embed_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(embed_dim, view_dims[v] * 2),
            ) for v in self.views
        })

        # per-view weight for loss aggregation.
        # NOTE: NLL is already mean-per-masked-entry, so uniform weight (1.0) is the
        # right choice — 1/D_v would give tiny views (codex D=73) 27× more weight
        # than big ones (methy D=2000) and cause loss-scale sawtooth.
        if w_view is None:
            w_view = {v: 1.0 for v in self.views}
        for v, w in w_view.items():
            self.register_buffer(f"_wview_{v}", torch.tensor(float(w)))

        self.sw = SlicedWassersteinDistance(n_proj=n_proj)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    # ---------- masking: EVERY modality RECT-masked every step ----------
    def sample_masks(
        self,
        x: Dict[str, torch.Tensor],
        present: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return per-view bool masks (B, K, D_v).  True = MASKED (target for recon).

        RECT-only: for EACH view on EACH step, apply a rectangular mask of rate ~
        U(mask_rate_min, mask_rate_max) — same feature indices masked across all K
        patches of each batch. No whole-modality drop, no clean. Every modality
        contributes a reconstruction target of comparable size on every step.
        """
        B, K, _ = x[self.views[0]].shape
        device  = x[self.views[0]].device
        masks: Dict[str, torch.Tensor] = {}
        modes: Dict[str, str] = {}

        for v in self.views:
            D = self.view_dims[v]
            m = torch.zeros(B, K, D, dtype=torch.bool, device=device)
            rate = float(torch.empty((), device=device).uniform_(
                self.mask_rate_min, self.mask_rate_max).item())
            n_mask = max(1, int(D * rate))
            for b in range(B):
                idx = torch.randperm(D, device=device)[:n_mask]
                m[b, :, idx] = True
            masks[v] = m
            modes[v] = "rect"

        self._last_mask_modes = modes
        return masks

    # ---------- forward ----------
    def forward(
        self,
        x: Dict[str, torch.Tensor],       # {v: (B, K, D_v) float32}
        coords: torch.Tensor,             # (B, K, 2) float
        present: Optional[torch.Tensor] = None,   # (B, V) bool; if None, all present
        do_mask: bool = True,
        return_recon: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B, K = coords.shape[0], coords.shape[1]
        device = coords.device
        if present is None:
            present = torch.ones(B, len(self.views), dtype=torch.bool, device=device)

        # 1. sample masks and zero the masked entries in the input (STACK-style: masked -> 0)
        if do_mask and self.training:
            masks = self.sample_masks(x, present)
            x_in  = {v: x[v].masked_fill(masks[v], 0.0) for v in self.views}
        else:
            masks = {v: torch.zeros_like(x[v], dtype=torch.bool) for v in self.views}
            x_in  = x

        # 2. tokenize
        tokens, module_pos = self.tokenizer(x_in, present)   # (B,K,N_mod,td), (N_mod,td)

        # 3. add absolute 2-D spatial pos to every module token at layer 0
        pos = self.fourier(coords)                            # (B, K, td)
        tokens = tokens + pos.unsqueeze(2)                    # broadcast over N_mod

        # 4. spatial relative bias for inter-patch attention (shared across layers)
        # Δ = coords[:, i] - coords[:, j] for all (i, j) pairs
        d = (coords.unsqueeze(2) - coords.unsqueeze(1)).float() / 512.0  # (B, K, K, 2)
        bias = self.spatial_bias_mlp(d).permute(0, 3, 1, 2)   # (B, n_heads_inter, K, K)

        # 5. attention stack
        for layer in self.layers:
            tokens = layer(tokens, module_pos, bias)

        # 6. patch embedding + K-factor bottleneck
        e = tokens.flatten(-2)                                # (B, K, embed_dim)
        Z = self.to_Z(e)                                      # (B, K, n_factors)

        out: Dict[str, torch.Tensor] = {"Z": Z, "embed": e}

        if not return_recon:
            return out

        # 7. reconstruction (per-view Gaussian NLL, averaged over masked entries)
        preds: Dict[str, torch.Tensor] = {}
        per_view_losses: Dict[str, torch.Tensor] = {}
        per_view_mae: Dict[str, torch.Tensor] = {}
        loss_recon = torch.zeros((), device=device)
        for i, v in enumerate(self.views):
            D = self.view_dims[v]
            head = self.recon[v](Z).reshape(B, K, D, 2)       # (B, K, D, 2)
            mu, log_sigma = head[..., 0], head[..., 1]
            log_sigma = log_sigma.clamp(min=-6.0, max=4.0)
            preds[v] = mu
            target = x[v]
            m = masks[v]
            active = m if do_mask and self.training else torch.ones_like(m)
            active_f = active.float()
            n_active = active_f.sum().clamp_min(1.0)
            sq = (target - mu) ** 2 * torch.exp(-2 * log_sigma)
            nll = 0.5 * (sq + 2 * log_sigma)
            per_view = (nll * active_f).sum() / n_active
            per_view_losses[v] = per_view.detach()
            per_view_mae[v]    = ((target - mu).abs() * active_f).sum() / n_active
            w = getattr(self, f"_wview_{v}")
            gate = present[:, i].float().mean()
            loss_recon = loss_recon + w * per_view * gate
        out["preds"] = preds
        out["masks"] = masks
        out["loss_recon"] = loss_recon
        out["per_view_loss"] = per_view_losses
        out["per_view_mae"]  = per_view_mae
        out["mask_modes"]    = getattr(self, "_last_mask_modes", {})

        # 8. Sliced-Wasserstein reg on embedding (STACK-style: center + N(0,I) reference)
        # SW expects 3-D (batch, seq, latent); e is (B, K, embed_dim) — already correct.
        prior = torch.randn_like(e)
        e_centered = e - e.mean(dim=1, keepdim=True)
        loss_sw = self.sw(e_centered, prior)
        out["loss_sw"] = loss_sw
        out["loss"] = loss_recon + self.sw_weight * loss_sw
        return out


__all__ = ["MMPatchSTACK", "MMTokenizer", "SpatialTabularLayer", "FourierPos2D"]
