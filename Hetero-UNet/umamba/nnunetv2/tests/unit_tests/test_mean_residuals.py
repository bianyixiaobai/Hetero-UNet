"""CPU tests for the F-Mean equal-weight control.

Covers the constant 1/N rule, gradient correctness, structural identity with F
(grouping, residual deltas, aggregation positions, original layers), parameter
accounting against the A baseline, and checkpoint save/restore. Reuses the same
explicit test doubles as test_attnres_network so F and F-Mean are compared under
identical conditions. Passing these tests does not establish GPU compatibility,
full-patch memory use or training quality; see scripts/check_fmean_framework.py
for the real nnU-Net trainer/predictor wiring check.
"""

import importlib.util
import io
from pathlib import Path
import unittest

import torch
from torch import nn

from nnunetv2.nets.MambaUNetAttnRes import AttnResMambaUNet, BlockAttnResMambaEncoder
from nnunetv2.nets.MambaUNetMeanRes import (
    BlockMeanResMambaEncoder,
    MeanResMambaUNet,
)
from nnunetv2.nets.block_mean_residuals import MeanHistoryAggregator

# Load the shared doubles from the sibling F/C test module by path, so this file
# runs both under unittest discovery and as a standalone script.
_doubles_path = Path(__file__).resolve().parent / "test_attnres_network.py"
_spec = importlib.util.spec_from_file_location("_attnres_doubles", _doubles_path)
_doubles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_doubles)
AddDeltaTestDouble = _doubles.AddDeltaTestDouble
TinyResidualTestDouble = _doubles.TinyResidualTestDouble
TinyBaseModelTestDouble = _doubles.TinyBaseModelTestDouble


def make_tiny_mean_model(spatial_dims=2, deep_supervision=False):
    base = TinyBaseModelTestDouble(spatial_dims, deep_supervision)
    return MeanResMambaUNet(base, hidden_size=4, spatial_dims=spatial_dims, block_size=2)


class TestMeanHistoryAggregator(unittest.TestCase):
    def test_output_is_exact_arithmetic_mean_for_one_to_five_sources(self):
        torch.manual_seed(90)
        for count in range(1, 6):
            with self.subTest(count=count):
                history = [torch.randn(2, 7, 4, dtype=torch.float64) for _ in range(count)]
                aggregator = MeanHistoryAggregator(4)
                expected = torch.stack(history, dim=0).mean(dim=0)
                torch.testing.assert_close(aggregator(history), expected, rtol=0, atol=1e-12)

    def test_return_weights_are_uniform_and_sum_to_one(self):
        history = [torch.randn(2, 5, 3) for _ in range(5)]
        output, weights = MeanHistoryAggregator(3)(history, return_weights=True)
        torch.testing.assert_close(weights, torch.full((2, 5, 5), 0.2))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 5))
        torch.testing.assert_close(output, torch.stack(history, 0).mean(0))

    def test_module_has_no_parameters_and_no_buffers(self):
        aggregator = MeanHistoryAggregator(8)
        self.assertEqual(list(aggregator.parameters()), [])
        self.assertEqual(list(aggregator.buffers()), [])
        self.assertEqual(dict(aggregator.state_dict()), {})

    def test_gradient_per_source_is_exactly_one_over_n(self):
        for count in (1, 2, 3, 5):
            with self.subTest(count=count):
                sources = [torch.randn(2, 6, 4, requires_grad=True) for _ in range(count)]
                MeanHistoryAggregator(4)(sources).sum().backward()
                for source in sources:
                    torch.testing.assert_close(
                        source.grad, torch.full_like(source, 1.0 / count), rtol=0, atol=0
                    )

    def test_gradcheck_float64(self):
        aggregator = MeanHistoryAggregator(3).double()
        sources = tuple(torch.randn(1, 4, 3, dtype=torch.float64, requires_grad=True)
                        for _ in range(4))
        self.assertTrue(torch.autograd.gradcheck(
            lambda *inputs: aggregator(list(inputs)), sources, eps=1e-6, atol=1e-8
        ))

    def test_boundary_injection_is_rejected(self):
        aggregator = MeanHistoryAggregator(4)
        history = [torch.randn(2, 5, 4)]
        with self.assertRaises(ValueError):
            aggregator(history, torch.rand(2, 5, 1))

    def test_half_and_bfloat16_keep_dtype_and_match_float32_reference(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(91)
                history = [torch.randn(2, 5, 4, dtype=dtype) for _ in range(3)]
                output = MeanHistoryAggregator(4)(history)
                self.assertEqual(output.dtype, dtype)
                reference = torch.stack([h.float() for h in history], 0).mean(0)
                torch.testing.assert_close(output.float(), reference, rtol=1e-2, atol=1e-2)

    def test_input_validation_mirrors_the_f_aggregator(self):
        aggregator = MeanHistoryAggregator(4)
        with self.assertRaises(ValueError):
            aggregator([])
        with self.assertRaises(ValueError):
            aggregator(torch.randn(2, 5, 4))
        with self.assertRaises(ValueError):
            aggregator([torch.randn(2, 5, 3)])
        with self.assertRaises(ValueError):
            aggregator([torch.randn(2, 5, 4), torch.randn(2, 6, 4)])
        with self.assertRaises(TypeError):
            aggregator([torch.randint(0, 5, (2, 5, 4))])


class TestBlockMeanResMambaEncoder(unittest.TestCase):
    def test_production_grouping_twelve_layers_four_groups_five_positions(self):
        layers = nn.ModuleList([TinyResidualTestDouble(4) for _ in range(12)])
        encoder = BlockMeanResMambaEncoder(layers, nn.LayerNorm(4), 4, block_size=3)
        self.assertEqual(len(encoder.aggregators), 5)
        self.assertIs(encoder.layers, layers)
        observed = []

        def record(module, inputs):
            observed.append(len(inputs[0]))

        handles = [a.register_forward_pre_hook(record) for a in encoder.aggregators]
        try:
            encoder(torch.randn(2, 6, 4))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(observed, [1, 2, 3, 4, 5])

    def test_history_semantics_and_output_match_zero_initialized_f(self):
        torch.manual_seed(92)
        for values in ((1, 2, 4, 8), (1, 2, 4)):
            with self.subTest(values=values):
                mean_layers = nn.ModuleList([AddDeltaTestDouble(v) for v in values])
                attn_layers = nn.ModuleList([AddDeltaTestDouble(v) for v in values])
                mean = BlockMeanResMambaEncoder(mean_layers, nn.Identity(), 3, block_size=2)
                attn = BlockAttnResMambaEncoder(attn_layers, nn.Identity(), 3, block_size=2)
                tokens = torch.randn(2, 5, 3)
                torch.testing.assert_close(mean(tokens), attn(tokens))

    def test_matches_zero_initialized_f_with_real_residual_layers(self):
        torch.manual_seed(93)
        mean_layers = nn.ModuleList([TinyResidualTestDouble(4) for _ in range(6)])
        attn_layers = nn.ModuleList([TinyResidualTestDouble(4) for _ in range(6)])
        for mean_layer, attn_layer in zip(mean_layers, attn_layers):
            attn_layer.load_state_dict(mean_layer.state_dict())
        mean = BlockMeanResMambaEncoder(mean_layers, nn.LayerNorm(4), 4, block_size=3)
        attn = BlockAttnResMambaEncoder(attn_layers, nn.LayerNorm(4), 4, block_size=3)
        tokens = torch.randn(2, 7, 4)
        torch.testing.assert_close(mean(tokens), attn(tokens))

    def test_gradients_reach_tokens_and_layers_without_any_query(self):
        torch.manual_seed(94)
        layers = nn.ModuleList([TinyResidualTestDouble(4) for _ in range(4)])
        encoder = BlockMeanResMambaEncoder(layers, nn.LayerNorm(4), 4, block_size=2)
        tokens = torch.randn(2, 7, 4, requires_grad=True)
        (encoder(tokens) * torch.randn_like(tokens)).sum().backward()
        for value in [tokens] + [layer.transform[-1].weight for layer in layers]:
            self.assertIsNotNone(value.grad)
            self.assertTrue(bool(torch.isfinite(value.grad).all()))
            self.assertGreater(value.grad.abs().sum().item(), 0.0)
        self.assertEqual(list(encoder.aggregators.parameters()), [])


class TestMeanResMambaUNet(unittest.TestCase):
    def test_parameter_count_equals_baseline_and_f_adds_only_queries(self):
        base = TinyBaseModelTestDouble(2, False)
        baseline_count = sum(p.numel() for p in base.parameters())
        mean_model = MeanResMambaUNet(base, 4, 2, block_size=2)
        self.assertEqual(sum(p.numel() for p in mean_model.parameters()), baseline_count)
        attn_model = AttnResMambaUNet(TinyBaseModelTestDouble(2, False), 4, 2, block_size=2)
        # 4 layers / block 2 -> 2 groups -> 3 aggregation positions, one query each.
        self.assertEqual(sum(p.numel() for p in attn_model.parameters()), baseline_count + 3 * 4)
        self.assertIsNone(mean_model.boundary_head)

    def test_original_layers_and_norm_are_reused(self):
        base = TinyBaseModelTestDouble(2, False)
        old_layers = list(base.mamba_mlp.layers)
        old_norm = base.mamba_mlp.last_norm
        model = MeanResMambaUNet(base, 4, 2, block_size=2)
        self.assertIs(model.encoder, base.encoder)
        self.assertIs(model.decoder, base.decoder)
        self.assertIs(model.mamba_mlp.last_norm, old_norm)
        for original, wrapped in zip(old_layers, model.mamba_mlp.layers):
            self.assertIs(original, wrapped)

    def test_matches_zero_initialized_f_wrapper_2d_and_3d(self):
        torch.manual_seed(95)
        for spatial_dims, spatial in ((2, (8, 10)), (3, (4, 6, 8))):
            for deep_supervision in (False, True):
                with self.subTest(spatial_dims=spatial_dims, deep_supervision=deep_supervision):
                    mean_base = TinyBaseModelTestDouble(spatial_dims, deep_supervision)
                    attn_base = TinyBaseModelTestDouble(spatial_dims, deep_supervision)
                    attn_base.load_state_dict(mean_base.state_dict())
                    mean_model = MeanResMambaUNet(mean_base, 4, spatial_dims, block_size=2).eval()
                    attn_model = AttnResMambaUNet(attn_base, 4, spatial_dims, block_size=2).eval()
                    image = torch.randn(2, 1, *spatial)
                    with torch.no_grad():
                        mean_out = mean_model(image)
                        attn_out = attn_model(image)
                    if deep_supervision:
                        for mean_tensor, attn_tensor in zip(mean_out, attn_out):
                            torch.testing.assert_close(mean_tensor, attn_tensor)
                    else:
                        torch.testing.assert_close(mean_out, attn_out)

    def test_forward_backward_and_deep_supervision_contract(self):
        for spatial_dims, spatial in ((2, (8, 10)), (3, (4, 6, 8))):
            with self.subTest(spatial_dims=spatial_dims):
                model = make_tiny_mean_model(spatial_dims, True)
                image = torch.randn(2, 1, *spatial, requires_grad=True)
                output = model(image)
                self.assertIsInstance(output, list)
                self.assertEqual(len(output), 2)
                output[0].square().mean().backward()
                self.assertIsNotNone(image.grad)
                self.assertTrue(bool(torch.isfinite(image.grad).all()))
                self.assertIsNone(model.boundary_logits)
                self.assertIsNone(model.consume_boundary_logits())

    def test_state_dict_round_trip_is_bitwise_and_contains_no_queries(self):
        torch.manual_seed(96)
        original = make_tiny_mean_model(3, True).eval()
        image = torch.randn(1, 1, 4, 6, 8)
        with torch.no_grad():
            expected = original(image)
        buffer = io.BytesIO()
        torch.save(original.state_dict(), buffer)
        buffer.seek(0)
        restored = make_tiny_mean_model(3, True).eval()
        keys = restored.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
        self.assertEqual(keys.missing_keys, [])
        self.assertEqual(keys.unexpected_keys, [])
        self.assertFalse(any("query" in name for name in restored.state_dict()))
        with torch.no_grad():
            actual = restored(image)
        for actual_tensor, expected_tensor in zip(actual, expected):
            self.assertTrue(torch.equal(actual_tensor, expected_tensor))

    def test_f_checkpoint_does_not_load_into_f_mean(self):
        torch.manual_seed(97)
        attn = AttnResMambaUNet(TinyBaseModelTestDouble(2, False), 4, 2, block_size=2)
        mean_model = make_tiny_mean_model(2, False)
        with self.assertRaises(RuntimeError):
            mean_model.load_state_dict(attn.state_dict())


if __name__ == "__main__":
    unittest.main()
