"""Gate a single shared LoRA at specific recurrent passes and physical layers."""
from functools import partial

import torch

from train_lora import LoRALinear


class GateController:
    """Hooks at attention entry see Ouro's explicit `current_ut` argument.

    The same gate applies to q/v, all tokens, and both LoRA matrices. The base
    layer always executes. Activation checkpointing is intentionally unused.
    """
    def __init__(self, model):
        if model.config.total_ut_steps != 4 or len(model.model.layers) != 24:
            raise ValueError("Expected Ouro-1.4B with four passes and 24 shared layers")
        if model.model.gradient_checkpointing:
            raise ValueError("Mutable gate hooks require ordinary forward/backward")
        self.mask = [[1.0]*24 for _ in range(4)]
        self.batch = None
        self.handles = []
        self.trace = None
        for i, layer in enumerate(model.model.layers):
            adapters = [getattr(layer.self_attn, target) for target in ("q_proj","v_proj")]
            if not all(isinstance(m,LoRALinear) for m in adapters):
                raise ValueError("Attach LoRA before registering gate hooks")
            hook = partial(self._before_attention, i, adapters)
            self.handles.append(layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True))

    def _before_attention(self, layer, adapters, module, args, kwargs):
        loop = kwargs.get("current_ut")
        if not isinstance(loop,int) or not 0 <= loop < 4:
            raise ValueError("Ouro attention omitted explicit loop index")
        if self.trace is not None:
            self.trace.append((loop,layer))
        if self.batch is None:
            gate = self.mask[loop][layer]
        else:
            gate = (self.batch[:,loop,layer].reshape(-1,1,1)
                    if self.batch.ndim == 3 else self.batch[:,loop].reshape(-1,1,1))
        for adapter in adapters:
            adapter.gate = gate

    def set_mask(self, loop_mask, layer_mask, scale=1.0):
        if len(loop_mask)!=4 or len(layer_mask)!=24 or set(loop_mask+layer_mask)-{"0","1"}:
            raise ValueError("Expected binary masks of lengths 4 and 24")
        if not scale > 0:
            raise ValueError("Scale must be positive")
        self.batch = None
        self.mask = [[scale*int(loop)*int(layer) for layer in layer_mask] for loop in loop_mask]

    def set_batch(self, gates):
        if gates.ndim not in (2,3) or gates.shape[1]!=4 or (gates.ndim==3 and gates.shape[2]!=24):
            raise ValueError("Expected [batch,4] or [batch,4,24] gates")
        self.batch = gates

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def example_gates(mode, domain_ids, rng, pair_counts):
    """Return per-question gates with a persistent balanced pair schedule."""
    if mode == "all":
        return [[1.0]*4 for _ in domain_ids]
    if mode == "dropout":
        return [[2.0*float(rng.random()<0.5) for _ in range(4)] for _ in domain_ids]
    if mode == "pair":
        pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
        out = []
        for domain in domain_ids:
            if domain not in pair_counts or not pair_counts[domain]:
                order = pairs.copy()
                rng.shuffle(order)
                pair_counts[domain] = order
            pair = pair_counts[domain].pop()
            out.append([float(i in pair) for i in range(4)])
        return out
    raise ValueError(f"Unknown gate training mode: {mode}")
