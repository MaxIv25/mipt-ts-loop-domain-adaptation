"""Small CPU regression tests for prompt-level expert routing."""
import importlib.util
import unittest
from types import SimpleNamespace


HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    from torch.nn import functional as F

    from router_modules import RoutedLinear, RoutedOuro

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.v_proj = nn.Linear(4, 4)

        def forward(self, hidden, current_ut):
            return hidden + 0.01 * (self.q_proj(hidden) + self.v_proj(hidden))

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.gradient_checkpointing = False
            self.embed_tokens = nn.Embedding(12, 4)
            self.layers = nn.ModuleList([Block() for _ in range(24)])

        def forward(self, input_ids, attention_mask):
            hidden = self.embed_tokens(input_ids)
            for loop in range(4):
                for layer in self.layers:
                    hidden = layer.self_attn(hidden, current_ut=loop)
            return hidden

    class TinyOuro(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(total_ut_steps=4)
            self.model = Core()

        def get_input_embeddings(self):
            return self.model.embed_tokens


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for router tests")
class RoutedModuleTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_single_projection_hard_routing_and_zero_gate(self):
        layer = RoutedLinear(nn.Linear(4, 3), rank=2, alpha=4, dropout=0, experts=3).eval()
        with torch.no_grad():
            layer.up.normal_()
        x = torch.randn(3, 2, 4)
        selected = torch.tensor([2, 0, 1])
        weights = F.one_hot(selected, 3).float()
        layer.set_route(weights, selected, None, 1.0)
        expected = torch.stack([
            layer.base(x[i]) + layer.scale * F.linear(F.linear(x[i], layer.down[expert]), layer.up[expert])
            for i, expert in enumerate(selected)
        ])
        torch.testing.assert_close(layer(x), expected)
        layer.set_route(weights, selected, None, 0.0)
        torch.testing.assert_close(layer(x), layer.base(x), atol=0, rtol=0)

    def test_hooks_masked_features_checkpoint_and_gradients(self):
        model = TinyOuro().eval()
        ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        base = model.model(input_ids=ids, attention_mask=mask).detach()
        cfg = {"rank": 2, "alpha": 4, "dropout": 0, "targets": ["q_proj", "v_proj"]}
        ctrl = RoutedOuro(model, cfg)
        padded = model.model(input_ids=ids, attention_mask=mask)
        # Zero-initialized experts are exactly the base.
        torch.testing.assert_close(padded, base, atol=0, rtol=0)
        expected_features = torch.stack([model.model.embed_tokens(ids[0]).mean(dim=0),
                                         model.model.embed_tokens(ids[1, :2]).mean(dim=0)])
        torch.testing.assert_close(ctrl.features(ids, mask), expected_features)
        with torch.no_grad():
            for adapter in ctrl.expert_modules.values():
                adapter.up.normal_(std=0.25)
        state = ctrl.trainable_state()
        ctrl.force_expert(2)
        ctrl.set_mask("0000", "1" * 24)
        torch.testing.assert_close(model.model(input_ids=ids, attention_mask=mask), base, atol=0, rtol=0)
        ctrl.set_mask("1111", "1" * 24)
        forced = model.model(input_ids=ids, attention_mask=mask)
        self.assertFalse(torch.equal(forced, base))
        ctrl.force_expert(None)
        model.train()
        ctrl.set_batch_gates(torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]]))
        loss = model.model(input_ids=ids, attention_mask=mask).square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.model.embed_tokens.parameters()))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in ctrl.router.parameters()), 0)
        self.assertGreater(sum(p.grad.abs().sum().item() for p in ctrl.expert_parameters()), 0)
        ctrl.load_trainable_state(state)
        self.assertTrue(all(torch.equal(v, ctrl.trainable_state()[k]) for k, v in state.items()))


if __name__ == "__main__":
    unittest.main()
