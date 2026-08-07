"""Standalone Paladin model definition for inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Paladin(nn.Module):
    """Paladin central-dogma model."""

    def __init__(
        self,
        tasks_config: List[Dict[str, Any]],
        network_config: Optional[Dict[str, Any]] = None,
        central_order: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        cfg = dict(network_config or {})
        self.Fin = int(cfg.pop("grid_input_dim", cfg.pop("Fin", 3072)))
        self.head_hidden = cfg.pop("head_hidden", None)
        self.bulk_chunk_size = cfg.pop("bulk_chunk_size", None)
        self.bulk_enable_sampling = bool(cfg.pop("bulk_enable_sampling", True))
        self.num_experts = int(cfg.pop("num_experts", 16))
        self.gate_hidden = cfg.pop("gate_hidden", None)
        self.gate_temperature = float(cfg.pop("gate_temperature", 1.0))
        self.alpha_warmup_iters = max(1, int(cfg.pop("alpha_warmup_iters", 20000)))
        self.alpha_exp_k = float(cfg.pop("alpha_exp_k", 5.0))
        self.alpha_max = float(cfg.pop("alpha_max", 1.0))
        expert_rank = cfg.pop("expert_rank", None)
        self.expert_rank = None if expert_rank is None else int(expert_rank)
        self.source_gate_init = cfg.pop("source_gate_init", None)
        st_chain_rank = cfg.pop("st_chain_rank", None)
        self.st_chain_rank = None if st_chain_rank is None else int(st_chain_rank)
        self.st_chain_gate_init = cfg.pop("st_chain_gate_init", None)
        if cfg:
            raise ValueError(f"Paladin config contains unsupported keys: {sorted(cfg)}")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if self.gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive")
        if self.expert_rank is not None and self.expert_rank <= 0:
            raise ValueError("expert_rank must be positive")
        if self.st_chain_rank is not None and self.st_chain_rank <= 0:
            raise ValueError("st_chain_rank must be positive")

        self.tasks_config = list(tasks_config)
        self.cur_iter = 0
        self.central_order = list(
            central_order
            or [
                "vaf_shared",
                "methy_shared",
                "cnv_shared",
                "mirna_shared",
                "rna_shared",
                "protein_shared",
            ]
        )

        self.task_out_dim: Dict[str, int] = {}
        self.task_activation: Dict[str, Optional[str]] = {}
        self.extra_head: Dict[str, bool] = {}
        self.extra_head_activation: Dict[str, Optional[str]] = {}
        for group in self.central_order:
            task = next((t for t in self.tasks_config if t["head_group"] == group), None)
            if task is None:
                raise ValueError(f"missing tasks_config entry for head_group={group}")
            self.task_out_dim[group] = int(task["out_dim"])
            self.task_activation[group] = task.get("final_activation")
            self.extra_head[group] = bool(task.get("extra_head", False))
            self.extra_head_activation[group] = task.get("extra_head_activation")

        self.image_mlps = nn.ModuleDict()
        self.extra_image_mlps = nn.ModuleDict()
        self.extra_heads = nn.ModuleDict()
        self.st_chain_scales = nn.ParameterDict()
        self.pair_gates = nn.ModuleDict()
        self.pair_expert_weights = nn.ParameterDict()
        self.pair_expert_A = nn.ParameterDict()
        self.pair_expert_B = nn.ParameterDict()
        self.source_scales = nn.ParameterDict()

        for index, group in enumerate(self.central_order):
            out_dim = self.task_out_dim[group]
            self.image_mlps[group] = self._build_image_branch(self.Fin, out_dim)
            for previous in self.central_order[:index]:
                previous_dim = self.task_out_dim[previous]
                key = f"{group}__from__{previous}"
                self.pair_gates[key] = self._build_gate(self.Fin, self.num_experts)
                if self.expert_rank is None:
                    weight = torch.empty(self.num_experts, out_dim, previous_dim)
                    nn.init.kaiming_uniform_(weight, a=5**0.5)
                    self.pair_expert_weights[key] = nn.Parameter(weight)
                else:
                    a = torch.empty(self.num_experts, self.expert_rank, previous_dim)
                    b = torch.empty(self.num_experts, out_dim, self.expert_rank)
                    nn.init.kaiming_uniform_(a, a=5**0.5)
                    nn.init.kaiming_uniform_(b, a=5**0.5)
                    self.pair_expert_A[key] = nn.Parameter(a)
                    self.pair_expert_B[key] = nn.Parameter(b)
                if self.source_gate_init is not None:
                    self.source_scales[key] = nn.Parameter(
                        torch.tensor(float(self.source_gate_init))
                    )

            if self.extra_head[group]:
                hidden = out_dim if self.st_chain_rank is None else self.st_chain_rank
                self.extra_heads[group] = nn.Sequential(
                    nn.Linear(out_dim, hidden),
                    nn.LeakyReLU(inplace=True),
                    nn.Linear(hidden, out_dim),
                )
                if self.st_chain_gate_init is not None:
                    self.st_chain_scales[group] = nn.Parameter(
                        torch.tensor(float(self.st_chain_gate_init))
                    )
                self.extra_image_mlps[group] = self._build_image_branch(self.Fin, out_dim)

    def _build_image_branch(self, in_dim: int, out_dim: int) -> nn.Module:
        if self.head_hidden is None:
            return nn.Linear(in_dim, out_dim)
        return nn.Sequential(
            nn.Linear(in_dim, int(self.head_hidden)),
            nn.LeakyReLU(inplace=True),
            nn.Linear(int(self.head_hidden), out_dim),
        )

    def _build_gate(self, in_dim: int, experts: int) -> nn.Module:
        if self.gate_hidden is None:
            return nn.Linear(in_dim, experts, bias=True)
        return nn.Sequential(
            nn.Linear(in_dim, int(self.gate_hidden)),
            nn.LeakyReLU(inplace=True),
            nn.Linear(int(self.gate_hidden), experts, bias=True),
        )

    def set_iter(self, iteration: int) -> None:
        self.cur_iter = int(iteration)

    @property
    def rna_st_alpha(self) -> float:
        fraction = min(1.0, self.cur_iter / self.alpha_warmup_iters)
        return self.alpha_max * math.exp(self.alpha_exp_k * (fraction - 1.0))

    @staticmethod
    def _apply_act(activation: Optional[str], tensor: torch.Tensor) -> torch.Tensor:
        name = "" if activation is None else str(activation).lower()
        if name in ("", "none", "null"):
            return tensor
        if name == "softplus":
            return F.softplus(tensor)
        if name == "relu":
            return F.relu(tensor)
        if name == "sigmoid":
            return torch.sigmoid(tensor)
        return F.softplus(tensor)

    def _apply_activation(self, group: str, tensor: torch.Tensor) -> torch.Tensor:
        return self._apply_act(self.task_activation.get(group), tensor)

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
        x_flat = x.view(x.shape[0], -1, x.shape[-1])
        bulk_out: Dict[str, torch.Tensor] = {}
        patch_out: Dict[str, torch.Tensor] = {}
        previous_patches: Dict[str, torch.Tensor] = {}

        for group in self.central_order:
            image_prediction = self._apply_activation(group, self.image_mlps[group](x_flat))
            previous_total = torch.zeros_like(image_prediction)
            for previous in self.central_order:
                if previous == group:
                    break
                if previous not in previous_patches:
                    continue
                key = f"{group}__from__{previous}"
                if key not in self.pair_expert_weights and key not in self.pair_expert_A:
                    continue
                gate = F.softmax(
                    self.pair_gates[key](x_flat) / self.gate_temperature, dim=-1
                )
                if key in self.pair_expert_weights:
                    expert_values = torch.einsum(
                        "kop,bnp->bnko",
                        self.pair_expert_weights[key],
                        previous_patches[previous],
                    )
                else:
                    low_rank = torch.einsum(
                        "krp,bnp->bnkr",
                        self.pair_expert_A[key],
                        previous_patches[previous],
                    )
                    expert_values = torch.einsum(
                        "kor,bnkr->bnko", self.pair_expert_B[key], low_rank
                    )
                previous_prediction = self._apply_activation(
                    group, torch.einsum("bnk,bnko->bno", gate, expert_values)
                )
                if key in self.source_scales:
                    previous_prediction = (
                        torch.tanh(self.source_scales[key]) * previous_prediction
                    )
                previous_total = previous_total + previous_prediction

            raw_patch = image_prediction + previous_total
            previous_patches[group] = raw_patch
            for task in self.tasks_config:
                if task["head_group"] != group:
                    continue
                task_name = task["name"]
                if task_name == "rnaseq_st":
                    chain_term = self.extra_heads[group](raw_patch)
                    if group in self.st_chain_scales:
                        chain_term = torch.tanh(self.st_chain_scales[group]) * chain_term
                    st_patch = self._apply_act(
                        task.get("final_activation"),
                        self.rna_st_alpha * chain_term
                        + self.extra_image_mlps[group](x_flat),
                    )
                    bulk_out[task_name] = st_patch.mean(dim=1)
                    if output_patch:
                        patch_out[task_name] = st_patch
                    # CODEX consumes the ST-style RNA prediction.
                    previous_patches[group] = st_patch
                else:
                    bulk_out[task_name] = raw_patch.mean(dim=1)
                    if output_patch:
                        patch_out[task_name] = raw_patch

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
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(str(checkpoint), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.set_iter(10**9)
    model.eval()
    model.to(device)
    return model, tasks
