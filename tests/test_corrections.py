"""Numerical regression checks for merge and activation-statistics routines."""
import argparse
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vit"))
sys.path.insert(0, str(ROOT / "llama/src"))
import torch
from scripts.setup.prepare_assisted_activations import SigmaCollector, cache_is_valid, save_json
from src.utils.cache_identity import file_identity
from reforge_llama.bo import cli
from reforge_llama.bo.core.worker import _save_merged_model


class Corrections(unittest.TestCase):
    def test_attention_gram_matches_actual_linear_input(self):
        torch.manual_seed(7)
        model = torch.nn.Module()
        model.block = torch.nn.Module()
        model.block.attn = torch.nn.MultiheadAttention(4, 2, batch_first=True)
        attention = model.block.attn
        collector = SigmaCollector({"block.attn.out_proj": "out"}, torch.float32)
        reference = []
        original = torch.nn.functional.linear
        def linear(x, weight, bias=None):
            if weight is attention.out_proj.weight:
                reference.append(x.detach().clone().reshape(-1, 4))
            return original(x, weight, bias)
        collector.register(model)
        x = torch.randn(2, 3, 4)
        with torch.no_grad(), patch("torch.nn.functional.linear", side_effect=linear):
            attention(x, x, x, need_weights=False)
        collector.remove()
        self.assertEqual(len(reference), 1)
        expected = reference[0].T @ reference[0] / reference[0].shape[0]
        torch.testing.assert_close(collector.finalize(["out"])["out"], expected)
        self.assertNotIn("forward", attention.__dict__)

    def test_zero_anchor_still_writes_solved_update(self):
        key = "model.layers.0.self_attn.q_proj.weight"
        state = {key: torch.full((2, 2), 10.0)}
        model = SimpleNamespace(state_dict=lambda: state, save_pretrained=lambda path: None)
        fake_transformers = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: model))
        params = {"scaling_coef": 1.0, "lamda_attn_in": .1, "lamda_attn_out": .1,
                  "lamda_mlp_fc": .1, "lamda_mlp_proj": .1}
        cache = {"merge_keys": [key], "anchor_tv_sd": {key: torch.zeros(2, 2)},
                 "tokenizer": SimpleNamespace(save_pretrained=lambda path: None)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"transformers": fake_transformers}), contextlib.redirect_stdout(io.StringIO()):
            _save_merged_model(trial_number=0, params=params, cache=cache, device="cpu", base_model="dummy",
                               trial_save_root=Path(tmp), merge_deps=SimpleNamespace(get_module_group=lambda k: "attn_in",
                               make_trial_model_path=lambda root, n, p: root / "trial"),
                               solve_one_key=lambda k, l: torch.full((2, 2), 2.0), verbose_every_n_keys=0)
        torch.testing.assert_close(state[key], torch.full((2, 2), 12.0))

    def test_yaml_ranges_and_cli_precedence(self):
        parser = argparse.ArgumentParser()
        cli.add_common_bo_args(parser, default_study_name="test")
        cli.add_assisted_args(parser)
        cfg = ROOT / "llama/configs/llama32_3b/5tasks/reforge_assisted_tsv.yaml"
        ns = cli.parse_configured_args(parser, ["--config", str(cfg), "--coarse-scaling-max", "1.2"])
        self.assertEqual(ns.coarse_scaling_min, 1.0)
        self.assertEqual(ns.coarse_scaling_max, 1.2)
        self.assertEqual(ns.coarse_lamda_attn_in_max, 100.0)
        self.assertFalse(ns.optimize_gamma)
        self.assertEqual(ns.gram_shot, 1000)

    def test_cache_requires_complete_matching_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = Path(tmp) / "cache.pt"; payload.write_bytes(b"first")
            manifest = Path(tmp) / "manifest.json"
            expected = {"schema": "true_projection_input_v2", "complete": True}
            save_json(manifest, {**expected, "payload_identity": file_identity(payload)})
            self.assertTrue(cache_is_valid(payload, manifest, expected))
            payload.write_bytes(b"replaced")
            self.assertFalse(cache_is_valid(payload, manifest, expected))
            save_json(manifest, {**expected, "complete": False, "payload_identity": file_identity(payload)})
            self.assertFalse(cache_is_valid(payload, manifest, expected))


if __name__ == "__main__":
    unittest.main()
