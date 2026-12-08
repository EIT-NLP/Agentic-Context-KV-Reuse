import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from attuner.export import export_merged_model, export_peft_lora


class ExportTests(unittest.TestCase):
    def _make_fixture(self, root: Path):
        base_dir = root / "base"
        adapter_dir = root / "adapter"
        base_dir.mkdir()
        adapter_dir.mkdir()

        torch.manual_seed(0)
        weights = {}
        for layer in range(4):
            weights[f"model.layers.{layer}.self_attn.q_proj.weight"] = torch.randn(16, 8, dtype=torch.bfloat16)
            weights[f"model.layers.{layer}.self_attn.k_proj.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
        save_file(weights, str(base_dir / "model.safetensors"), metadata={"format": "pt"})
        (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 4}))

        adapter = {}
        for layer in (1, 2):
            adapter[f"{layer}.q_proj.lora_a"] = torch.randn(4, 8, dtype=torch.bfloat16) * 0.1
            adapter[f"{layer}.q_proj.lora_b"] = torch.randn(16, 4, dtype=torch.bfloat16) * 0.1
        torch.save(adapter, adapter_dir / "adapter.pt")
        (adapter_dir / "adapter_config.json").write_text(json.dumps({
            "target": "q_proj",
            "layer_start": 1,
            "layer_end": 2,
            "rank": 4,
            "alpha": 8.0,
            "adapter_dtype": "bfloat16",
            "model_identifier": f"{base_dir}|qwen3|L4|H2|T32|torch.bfloat16",
        }))
        return base_dir, adapter_dir, weights, adapter

    def test_merged_and_peft_export_math(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, adapter_dir, weights, adapter = self._make_fixture(root)
            merged_dir = root / "merged"
            peft_dir = root / "peft"

            m1 = export_merged_model(base_dir, adapter_dir, merged_dir)
            self.assertEqual(m1["merged_weights_count"], 2)
            merged_weights = load_file(str(merged_dir / "model.safetensors"))

            # Untouched layers & k_proj must remain bitwise identical
            for key in (
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.3.self_attn.q_proj.weight",
                "model.layers.1.self_attn.k_proj.weight",
            ):
                self.assertTrue(torch.equal(merged_weights[key], weights[key]))

            # Adapted layers must match W + (alpha/r) * (B @ A)
            x = torch.randn(3, 8, dtype=torch.bfloat16)
            for layer in (1, 2):
                w_key = f"model.layers.{layer}.self_attn.q_proj.weight"
                a = adapter[f"{layer}.q_proj.lora_a"]
                b = adapter[f"{layer}.q_proj.lora_b"]
                ref = torch.nn.functional.linear(x, weights[w_key]) + 2.0 * torch.nn.functional.linear(
                    torch.nn.functional.linear(x, a), b
                )
                got = torch.nn.functional.linear(x, merged_weights[w_key])
                self.assertLess((ref.float() - got.float()).abs().max().item(), 5e-2)

            # PEFT LoRA export check
            m2 = export_peft_lora(adapter_dir, peft_dir, base_model_name_or_path=str(base_dir))
            self.assertEqual(m2["tensor_count"], 4)
            peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text())
            self.assertEqual(peft_cfg["layers_to_transform"], [1, 2])
            self.assertEqual(peft_cfg["target_modules"], ["q_proj"])
            self.assertEqual(peft_cfg["r"], 4)
            self.assertEqual(peft_cfg["lora_alpha"], 8)
            peft_tensors = load_file(str(peft_dir / "adapter_model.safetensors"))
            self.assertTrue(torch.equal(
                peft_tensors["base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight"],
                adapter["1.q_proj.lora_a"],
            ))
            self.assertTrue(torch.equal(
                peft_tensors["base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight"],
                adapter["2.q_proj.lora_b"],
            ))

    def test_export_rejects_overlapping_output_without_deleting_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir, adapter_dir, _, _ = self._make_fixture(root)

            for bad_out in (base_dir, adapter_dir, root, base_dir / "nested"):
                with self.assertRaises(ValueError):
                    export_merged_model(base_dir, adapter_dir, bad_out, overwrite=True)
            for bad_out in (adapter_dir, base_dir, root, adapter_dir / "nested"):
                with self.assertRaises(ValueError):
                    export_peft_lora(adapter_dir, bad_out, base_model_name_or_path=str(base_dir), overwrite=True)

            # Input directories must remain completely intact
            self.assertTrue((base_dir / "model.safetensors").is_file())
            self.assertTrue((adapter_dir / "adapter.pt").is_file())


if __name__ == "__main__":
    unittest.main()
