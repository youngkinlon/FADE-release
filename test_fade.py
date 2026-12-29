"""Offline CPU checks. No checkpoints or external services required."""

import math
import tempfile
import unittest
from pathlib import Path

import torch

from dit.diffusion import create_diffusion
from dit.model import DiT
from fade import Fade, extrapolate
from flux.model import Flux, FluxParams
from flux.sampling import get_noise, prepare, unpack


class TestFade(unittest.TestCase):
    def test_merge(self):
        from merge_luts import merge

        a = {"1": {"gamma": 0.5}}
        b = {"1": {"gamma": 1.5}}
        self.assertEqual(merge([a, b]), {"1": {"gamma": 1.0}})
        with self.assertRaises(ValueError):
            merge([a, {"2": {"gamma": 1.0}}])

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_prediction(self):
        values = [torch.tensor([v]) for v in (3.0, 2.0, 1.0)]
        result = extrapolate(values, -2, 0.5)
        self.assertAlmostEqual(result.item(), 3 - 4 / math.gamma(1.5) + 4, places=5)
        self.assertEqual(values[0].item(), 3.0)

    def test_dit_table(self):
        cache = Fade("dit")
        for step in range(50):
            cache.advance()
            for i in range(28):
                for m in ("attn", "mlp"):
                    out = cache.feature(
                        i, m, torch.tensor([float(step)]) if cache.compute else None
                    )
                    self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(cache.hits, 2240)

    def test_flux_without_table(self):
        self.assertEqual(Fade("flux").mode, "full")
        with self.assertRaises(ValueError):
            Fade("flux", "fade")
        cache = Fade("flux", gamma=1.0)
        for i in range(4):
            cache.advance()
            out = cache.feature(
                0, "total", torch.tensor([float(i)]) if cache.compute else None
            )
        self.assertAlmostEqual(out.item(), 2 + 1 / math.gamma(2.1), places=5)

    @torch.inference_mode()
    def test_dit_profile_matches_full_and_prediction_changes_output(self):
        model = DiT(input_size=4, hidden_size=32, depth=1, num_heads=2).eval()
        # DiT starts with zero gates and a zero output head.
        torch.nn.init.normal_(model.blocks[0].adaLN_modulation[-1].weight, std=0.15)
        torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
        full, profile, fade = (
            Fade("dit", mode) for mode in ("full", "profile", "fade")
        )
        for i in range(3):
            inputs = (
                torch.randn(2, 4, 4, 4),
                torch.full((2,), 999 - 20 * i),
                torch.tensor([1, 1000]),
            )
            expected = model(*inputs, full)
            self.assertGreater(expected.abs().max().item(), 0)
            torch.testing.assert_close(model(*inputs, profile), expected)
            predicted = model(*inputs, fade)
            if i < 2:
                torch.testing.assert_close(predicted, expected)
            else:
                self.assertTrue(torch.isfinite(predicted).all())
                self.assertFalse(torch.allclose(predicted, expected))

    @torch.inference_mode()
    def test_dit_ddim(self):
        model = DiT(input_size=4, hidden_size=32, depth=1, num_heads=2).eval()
        calls = []
        model.blocks[0].attn.register_forward_hook(lambda *_: calls.append(1))
        z = torch.randn(2, 4, 4, 4)
        cache = Fade("dit")
        result = create_diffusion("50").ddim_sample_loop(
            model.forward_with_cfg,
            z.shape,
            z,
            clip_denoised=False,
            model_kwargs={
                "y": torch.tensor([1, 1000]),
                "cfg_scale": 1.5,
                "cache": cache,
            },
            device="cpu",
        )
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(len(calls), 10)
        self.assertEqual(cache.hits, 80)

    @torch.inference_mode()
    def test_flux(self):
        model = Flux(
            FluxParams(64, 64, 8, 16, 32, 2, 2, 1, 1, [4, 6, 6], 10000, True, True)
        ).eval()
        calls = []
        for m in [
            model.double_blocks[0].img_attn.qkv,
            model.double_blocks[0].txt_mlp,
            model.single_blocks[0].linear1,
        ]:
            m.register_forward_hook(lambda *_: calls.append(1))
        noise = get_noise(1, 32, 32, "cpu", torch.float32, 0)
        inputs = prepare(
            lambda _: torch.randn(1, 3, 16), lambda _: torch.randn(1, 8), noise, "test"
        )
        torch.testing.assert_close(unpack(inputs["img"], 32, 32), noise)
        vec = inputs.pop("vec")
        cache = Fade("flux", gamma=1.0)
        for i in range(50):
            out = model(
                **inputs,
                y=vec,
                timesteps=torch.tensor([1 - i / 50]),
                guidance=torch.ones(1),
                cache=cache,
            )
            self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(len(calls), 30)
        self.assertEqual(cache.hits, 0)

    def test_profile_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            for model in ("dit", "flux"):
                module = "attn" if model == "dit" else "total"
                for mode in ("profile", "fade", "full"):
                    cache = Fade(model, mode, path)
                    for i in range(50):
                        cache.advance()
                        x = torch.tensor([float(i), 1.0])
                        y = cache.feature(0, module, x if cache.compute else None)
                        if cache.compute:
                            self.assertIs(x, y)
                    cache.finish(path)
                    if mode == "fade":
                        self.assertEqual(cache.hits, 40)


if __name__ == "__main__":
    unittest.main()
