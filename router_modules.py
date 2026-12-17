"""Prompt-level routing of independent LoRA experts in recurrent Ouro.

The router runs once per forward, before any of the four loops. The base
projection and every backbone layer still execute exactly once per application.
Only the low-rank update is selected and multiplied by the optional loop gate.
"""
import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


class RoutedLinear(nn.Module):
    """One frozen linear projection with several independently initialized LoRAs."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float,
                 dropout: float, experts: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        device = base.weight.device
        self.down = nn.Parameter(torch.empty(experts, rank, base.in_features,
                                             device=device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(experts, base.out_features, rank,
                                           device=device, dtype=torch.float32))
        for matrix in self.down:
            nn.init.kaiming_uniform_(matrix, a=math.sqrt(5))
        self.route_weights = None
        self.selected = None
        self.forced = None
        self.gate = 1.0

    def set_route(self, weights: torch.Tensor, selected: torch.Tensor,
                  forced: int | None, gate: float | torch.Tensor):
        self.route_weights = weights
        self.selected = selected
        self.forced = forced
        self.gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        if isinstance(self.gate, (float, int)) and self.gate == 0:
            return base
        if self.selected is None or x.ndim != 3 or len(self.selected) != len(x):
            raise ValueError("RoutedLinear needs one expert decision per prompt")
        dropped = self.dropout(x)
        if self.forced is not None:
            # Matches the original LoRALinear kernels for a forced expert.
            update = F.linear(F.linear(dropped, self.down[self.forced].to(x.dtype)),
                              self.up[self.forced].to(x.dtype))
        elif self.training:
            # A hard forward with a straight-through gradient to the router.
            # Each expert contribution is needed for that gradient.
            update = torch.zeros_like(base)
            for i in range(len(self.down)):
                expert = F.linear(F.linear(dropped, self.down[i].to(x.dtype)),
                                  self.up[i].to(x.dtype))
                weight = self.route_weights[:, i, None, None].to(x.dtype)
                update = update + weight * expert
        else:
            # Gather only the matrices of the selected expert for each prompt.
            # No synchronization-heavy Python grouping and only one base matmul.
            down = self.down.index_select(0, self.selected).to(x.dtype)
            up = self.up.index_select(0, self.selected).to(x.dtype)
            hidden = torch.bmm(dropped, down.transpose(1, 2))
            update = torch.bmm(hidden, up.transpose(1, 2))
        gate = self.gate.to(x.dtype) if isinstance(self.gate, torch.Tensor) else self.gate
        return base + self.scale * update * gate


class RoutedOuro:
    """Attach a prompt router and expert projections to an already loaded Ouro.

    Call after moving the base model to its device. The router and expert
    weights are FP32, with low-rank matmuls in the backbone activation dtype.
    Mutable hooks deliberately disallow activation checkpointing. The router
    module is registered on ``model.router`` and follows ``model.train/eval``.
    """

    def __init__(self, model: nn.Module, cfg: dict,
                 domains: tuple[str, ...] = ("medqa", "aqua", "arc")):
        if model.config.total_ut_steps != 4 or len(model.model.layers) != 24:
            raise ValueError("Expected Ouro with four passes and 24 shared layers")
        if model.model.gradient_checkpointing:
            raise ValueError("Mutable router hooks require ordinary forward/backward")
        if len(domains) < 2 or len(set(domains)) != len(domains):
            raise ValueError("Expected distinct domains for the experts")
        if hasattr(model, "router"):
            raise ValueError("Router already attached")
        self.model = model
        self.domains = tuple(domains)
        model.requires_grad_(False)
        self.embedding = model.get_input_embeddings()
        device = self.embedding.weight.device
        size = self.embedding.weight.shape[1]
        self.router = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 128), nn.GELU(),
                                    nn.Linear(128, len(domains))).to(device=device, dtype=torch.float32)
        model.add_module("router", self.router)
        self.expert_modules = {}
        self.mask = [[1.0] * 24 for _ in range(4)]
        self.batch_gates = None
        self.forced = None
        self.last_logits = None
        self.last_probs = None
        self.last_selected = None
        self._route_weights = None
        self.handles = [model.model.register_forward_pre_hook(self._before_model, with_kwargs=True)]
        for i, layer in enumerate(model.model.layers):
            adapters = []
            for target in cfg["targets"]:
                prefix = f"model.layers.{i}.self_attn.{target}"
                original = getattr(layer.self_attn, target)
                if not isinstance(original, nn.Linear):
                    raise TypeError(f"Expected original linear projection at {prefix}")
                adapter = RoutedLinear(original, cfg["rank"], cfg["alpha"], cfg["dropout"], len(domains))
                setattr(layer.self_attn, target, adapter)
                adapters.append(adapter)
                self.expert_modules[prefix] = adapter
            hook = partial(self._before_attention, i, adapters)
            self.handles.append(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))
        # New modules otherwise default to training mode even when the caller
        # has already called model.eval() on the base.
        model.train(model.training)

    @torch.no_grad()
    def features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        """Mean-pool frozen initial token embeddings, ignoring right padding."""
        if input_ids.ndim != 2:
            raise ValueError("Router expects batched token IDs")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("Router expects a 2D attention mask matching input_ids")
        weights = attention_mask[..., None].float()
        embeddings = self.embedding(input_ids).float()
        return (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)

    def _before_model(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        if ids is None:
            raise ValueError("Prompt routing requires token IDs")
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is None and len(args) > 1:
            attention_mask = args[1]
        if self.forced is not None:
            self.last_logits = None
            self.last_selected = torch.full((len(ids),), self.forced, device=ids.device,
                                            dtype=torch.long)
            self.last_probs = F.one_hot(self.last_selected, len(self.domains)).float()
            self._route_weights = self.last_probs
            return
        self.last_logits = self.router(self.features(ids, attention_mask))
        self.last_probs = self.last_logits.softmax(dim=-1)
        self.last_selected = self.last_probs.argmax(dim=-1)
        hard = F.one_hot(self.last_selected, len(self.domains)).to(self.last_probs.dtype)
        self._route_weights = (hard + (self.last_probs - self.last_probs.detach())
                               if self.router.training else hard)

    def _before_attention(self, layer, adapters, module, args, kwargs):
        loop = kwargs.get("current_ut")
        if not isinstance(loop, int) or not 0 <= loop < 4:
            raise ValueError("Ouro attention omitted explicit loop index")
        gate = self.mask[loop][layer]
        if self.batch_gates is not None:
            if len(self.batch_gates) != len(self.last_selected):
                raise ValueError("Expected one loop gate per prompt")
            gate = gate * self.batch_gates[:, loop, None, None]
        for adapter in adapters:
            adapter.set_route(self._route_weights, self.last_selected, self.forced, gate)

    def set_mask(self, loop_mask: str, layer_mask: str, scale: float = 1.0):
        if len(loop_mask) != 4 or len(layer_mask) != 24 or set(loop_mask + layer_mask) - {"0", "1"}:
            raise ValueError("Expected binary masks of lengths 4 and 24")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Scale must be finite and positive")
        self.batch_gates = None
        self.mask = [[scale * int(loop) * int(layer) for layer in layer_mask] for loop in loop_mask]

    def set_batch_gates(self, gates: torch.Tensor | None):
        if gates is not None and (gates.ndim != 2 or gates.shape[1] != 4):
            raise ValueError("Expected per-example gates with shape [batch,4]")
        self.batch_gates = gates

    def force_expert(self, index: int | None):
        if index is not None and (not isinstance(index, int) or not 0 <= index < len(self.domains)):
            raise ValueError("Invalid expert index")
        self.forced = index

    def expert_parameters(self):
        """Iterator over the expert matrices, without backbone or router weights."""
        for adapter in self.expert_modules.values():
            yield adapter.down
            yield adapter.up

    def freeze_experts(self, freeze: bool = True):
        for param in self.expert_parameters():
            param.requires_grad_(not freeze)

    @torch.no_grad()
    def load_expert(self, index: int, tensors: dict[str, torch.Tensor]):
        """Fill one expert from the original standalone LoRA safetensors."""
        if not 0 <= index < len(self.domains):
            raise ValueError("Invalid expert index")
        targets = {f"{name}.{kind}": getattr(adapter, kind)[index]
                   for name, adapter in self.expert_modules.items() for kind in ("down", "up")}
        if set(tensors) != set(targets):
            raise ValueError("Checkpoint keys differ from the original LoRA projections")
        for key, target in targets.items():
            if tensors[key].shape != target.shape:
                raise ValueError(f"Mismatched expert checkpoint shape at {key}")
        for key, target in targets.items():
            target.copy_(tensors[key])

    def _trainable_tensors(self) -> dict[str, torch.Tensor]:
        return {**{f"{name}.{kind}": getattr(adapter, kind)
                   for name, adapter in self.expert_modules.items() for kind in ("down", "up")},
                **{f"router.{name}": param for name, param in self.router.named_parameters()}}

    def trainable_state(self) -> dict[str, torch.Tensor]:
        """Save both router and expert matrices, whether or not experts are frozen."""
        return {name: value.detach().cpu().contiguous().clone()
                for name, value in self._trainable_tensors().items()}

    @torch.no_grad()
    def load_trainable_state(self, state: dict[str, torch.Tensor]):
        targets = self._trainable_tensors()
        if set(state) != set(targets):
            raise ValueError("Mismatched routed LoRA checkpoint keys")
        for key, target in targets.items():
            if state[key].shape != target.shape:
                raise ValueError(f"Mismatched routed checkpoint shape at {key}")
        for key, target in targets.items():
            target.copy_(state[key])

    def close(self):
        """Release hooks when the routed model is no longer used."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
