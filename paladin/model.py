"""Standalone Paladin model definition for inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Central-dogma level of each head (upstream heads have a lower level).
TASK_LEVEL = {
    "vaf_bulk": 0,
    "methy_bulk": 1,
    "cnv_bulk": 2,
    "mirna_bulk": 3,
    "rnaseq_bulk": 4,
    "rnaseq_st": 4,
    "codex_protein": 5,
}


def _act(name: Optional[str], tensor: torch.Tensor) -> torch.Tensor:
    activation = str(name or "none").lower()
    if activation in ("none", "null", ""):
        return tensor
    if activation == "softplus":
        return F.softplus(tensor)
    if activation == "relu":
        return F.relu(tensor)
    if activation == "sigmoid":
        return torch.sigmoid(tensor)
    raise ValueError(f"unsupported activation: {name}")


class _Vec(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.v = nn.Parameter(torch.zeros(n))


class Paladin(nn.Module):
    """Paladin: per-omics wide MLP heads joined by a central-dogma omics-MoE link.

    For every patch feature x (3072 = H-optimus-0 centre | mean of 8 nearest neighbours):

        h_t = leaky_relu(W1_t x)                       hidden state of omics head t
        m_s = LayerNorm(D_s h_s)                       low-rank message written by omics s
        z_t = sum_s softmax(a_t)_s * m_s               mix of t's upstream (central-dogma) sources
        h_t <- h_t + g_t * sum_k softmax(R_t h_t)_k * E_k(z_t)
                                                       K shared expert up-projections, routed per patch
        y_t = act_t(W2_t h_t)

    Heads listed in ``no_read`` (rnaseq_st, vaf_bulk) only write messages and never read the link.
    """

    def __init__(
        self,
        tasks_config: List[Dict[str, Any]],
        network_config: Optional[Dict[str, Any]] = None,
        central_order: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        cfg = dict(network_config or {})
        fin = int(cfg.pop("grid_input_dim", 3072))
        hidden = int(cfg.pop("head_hidden", 4096))
        rank = int(cfg.pop("link_rank", 32))
        experts = int(cfg.pop("moe_experts", 4))
        link = str(cfg.pop("link", "moe")).lower()
        mask = str(cfg.pop("link_mask", "dag")).lower()
        no_read = set(cfg.pop("no_read", []) or [])
        self.chunk_rows = int(cfg.pop("chunk_rows", 16384))
        if cfg:
            raise ValueError(f"Paladin config contains unsupported keys: {sorted(cfg)}")
        if link != "moe" or mask != "dag":
            raise ValueError("this release supports link='moe' with link_mask='dag' only")

        self.names = [t["name"] for t in tasks_config]
        self.act = {t["name"]: t.get("final_activation") for t in tasks_config}
        self.src = {
            t: [s for s in self.names if s != t and TASK_LEVEL[s] <= TASK_LEVEL[t]]
            if t not in no_read else []
            for t in self.names
        }
        self.readers = [t for t in self.names if self.src[t]]
        self.writers = sorted(
            {s for t in self.readers for s in self.src[t]}, key=self.names.index
        )

        self.w1 = nn.ModuleDict({n: nn.Linear(fin, hidden) for n in self.names})
        self.w2 = nn.ModuleDict(
            {t["name"]: nn.Linear(hidden, int(t["out_dim"])) for t in tasks_config}
        )
        self.link_down = nn.ModuleDict({s: nn.Linear(hidden, rank) for s in self.writers})
        self.link_norm = nn.ModuleDict({s: nn.LayerNorm(rank) for s in self.writers})
        self.link_experts = nn.ModuleList([nn.Linear(rank, hidden) for _ in range(experts)])
        self.link_up = nn.ModuleDict(
            {
                t: nn.ModuleDict(
                    {
                        "router": nn.Linear(hidden, experts),
                        "src": _Vec(len(self.src[t])),
                        "gate": _Vec(1),
                    }
                )
                for t in self.readers
            }
        )

    def _rows(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = {n: F.leaky_relu(self.w1[n](x), 0.01) for n in self.names}
        msg = {s: self.link_norm[s](self.link_down[s](h[s])) for s in self.writers}
        linked = {}
        for t in self.readers:
            up = self.link_up[t]
            stacked = torch.stack([msg[s] for s in self.src[t]], 1)              # [M,S,R]
            weights = torch.softmax(up["src"].v, 0).to(stacked.dtype).view(1, -1, 1)
            z = (weights * stacked).sum(1)                                        # [M,R]
            route = torch.softmax(up["router"](h[t]), -1)                         # [M,K]
            expert_out = torch.stack([e(z) for e in self.link_experts], 1)        # [M,K,H]
            mixed = (route.unsqueeze(-1) * expert_out).sum(1)
            linked[t] = h[t] + (up["gate"].v.to(mixed.dtype) * mixed).to(h[t].dtype)
        h.update(linked)
        return {n: _act(self.act[n], self.w2[n](h[n])) for n in self.names}

    def forward(
        self, features: Dict[str, Any], output_patch: bool = True
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        x = next(
            (
                features[key]
                for key in ("patch_feature_paths", "feature_path", "expression_path")
                if key in features
            ),
            None,
        )
        if x is None:
            raise ValueError(
                "features has no patch_feature_paths / feature_path / expression_path"
            )
        batch = x.shape[0]
        rows = x.reshape(-1, x.shape[-1])
        parts: Dict[str, List[torch.Tensor]] = {n: [] for n in self.names}
        for start in range(0, rows.shape[0], self.chunk_rows):
            out = self._rows(rows[start:start + self.chunk_rows])
            for n in self.names:
                parts[n].append(out[n])
        bulk_out: Dict[str, torch.Tensor] = {}
        patch_out: Dict[str, torch.Tensor] = {}
        for n in self.names:
            y = torch.cat(parts[n], 0).view(batch, -1, parts[n][0].shape[-1])
            bulk_out[n] = y.mean(dim=1)
            if output_patch:
                patch_out[n] = y
        result: Dict[str, Dict[str, torch.Tensor]] = {"bulk": bulk_out}
        if output_patch:
            result["patch"] = patch_out
        return result


def load_paladin(
    config: Dict[str, Any], checkpoint: str | Path, device: str
) -> tuple[Paladin, List[Dict[str, Any]]]:
    """Construct Paladin and load every checkpoint tensor strictly."""
    if config.get("model_name") != "Paladin":
        raise ValueError("the bundled config must use model_name='Paladin'")
    tasks = [t for t in config["tasks_config"] if t.get("type") == "regression"]
    model = Paladin(
        tasks_config=tasks,
        network_config=config.get("network_config"),
        central_order=config.get("central_order"),
    )
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model, tasks
