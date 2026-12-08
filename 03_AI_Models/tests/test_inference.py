"""Tests for inference, OOM retry logic, loader errors, and evaluation metrics."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

AI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

import model_research
from model_config import PRESETS, ModelConfig
from model_evaluation import compute_psnr, compute_ssim, evaluate_pair, evaluate_samples
from model_interface import register_backend, reset_manager, virtual_try_on
from model_loader import CatVTONLoader, ModelLoadError


class TestInferenceManagerAndEvaluation(unittest.TestCase):
    def tearDown(self):
        reset_manager()

    def test_oom_retries_fast_preset_then_succeeds(self):
        attempts = []

        class OOMFirstBackend:
            name = "oom_test"

            def load(self, cfg):
                return None

            def unload(self):
                pass

            def infer(self, person, garment, mask, cfg):
                attempts.append(cfg.resolution)
                if len(attempts) == 1:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
                return Image.new("RGB", cfg.resolution, (20, 40, 200))

        register_backend("oom_test", OOMFirstBackend)
        person = np.full((256, 192, 3), 200, dtype=np.uint8)
        garment = np.full((128, 128, 3), 100, dtype=np.uint8)
        mask = np.full((256, 192), 255, dtype=np.uint8)

        img, info = virtual_try_on(
            person,
            garment,
            mask,
            backend="oom_test",
            preset="quality",
            return_info=True,
        )
        self.assertEqual(len(attempts), 2)
        self.assertEqual(info["retries"], 1)
        self.assertEqual(info["backend_used"], "oom_test")
        self.assertEqual(info["resolution"], PRESETS["fast"]["resolution"])
        self.assertEqual(img.size, PRESETS["fast"]["resolution"])

    def test_loader_missing_catvton_dir_raises(self):
        cfg = ModelConfig(
            device="cuda", catvton_dir="/nonexistent/CatVTON_dir", auto_download=False
        )
        loader = CatVTONLoader(cfg)
        with self.assertRaises(ModelLoadError):
            loader.load()

    def test_ensure_catvton_code_respects_no_download_and_existing(self):
        from model_loader import ensure_catvton_code

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ModelLoadError):
                ensure_catvton_code(tmpdir, auto_download=False)
            model_dir = os.path.join(tmpdir, "model")
            os.makedirs(model_dir, exist_ok=True)
            with open(
                os.path.join(model_dir, "pipeline.py"), "w", encoding="utf-8"
            ) as f:
                f.write("# stub\n")
            self.assertEqual(ensure_catvton_code(tmpdir, auto_download=False), tmpdir)

    def test_evaluation_metrics_and_research_integration(self):
        a = np.full((128, 128, 3), 120, dtype=np.uint8)
        a[30:90, 30:90] = (200, 50, 60)
        b = a.copy()
        b[30:90, 30:90] = (180, 60, 70)

        self.assertEqual(compute_psnr(a, a), float("inf"))
        self.assertAlmostEqual(compute_ssim(a, a), 1.0, places=4)
        pair = evaluate_pair(b, a, include_lpips=False)
        self.assertGreater(pair["psnr"], 15.0)
        self.assertGreater(pair["ssim"], 0.8)

        person = np.full((256, 192, 3), 220, dtype=np.uint8)
        person[60:200, 40:150] = (50, 70, 90)
        garment = np.full((128, 128, 3), 255, dtype=np.uint8)
        garment[20:100, 20:100] = (190, 30, 40)
        mask = np.zeros((256, 192), dtype=np.uint8)
        mask[60:200, 40:150] = 255

        with tempfile.TemporaryDirectory() as tmpdir:
            res = evaluate_samples(
                [{"id": "s1", "person": person, "garment": garment, "mask": mask}],
                backend="baseline",
                preset="fast",
                output_dir=tmpdir,
                include_fid=False,
            )
            self.assertTrue(os.path.isfile(res["summary_csv"]))
            models = model_research.load_measured(res["summary_csv"])
            baseline_entry = [m for m in models if m["name"].startswith("Baseline")][0]
            self.assertTrue(baseline_entry["tested_by_us"])
            self.assertIn("mean_ssim", baseline_entry["measured"])


if __name__ == "__main__":
    unittest.main()
