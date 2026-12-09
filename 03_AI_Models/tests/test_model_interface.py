"""Tests for model_interface, preprocessing, config validation, and Module 04 bridge compatibility."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
from PIL import Image

AI_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AI_DIR not in sys.path:
    sys.path.insert(0, AI_DIR)

from model_config import DEFAULT_CONFIG, PRESETS, ModelConfig
from model_interface import (
    ModelInterface,
    TryOnInputError,
    VTONModelInterface,
    register_backend,
    reset_manager,
    run_tryon,
    virtual_try_on,
)
from model_preprocessing import prepare_inputs


def _sample_inputs(h: int = 480, w: int = 640):
    person = np.full((h, w, 3), 210, dtype=np.uint8)
    person[100:400, 200:440] = (60, 80, 100)

    garment = np.full((260, 220, 3), 255, dtype=np.uint8)
    garment[30:230, 40:180] = (190, 30, 50)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[100:400, 200:440] = 255
    return person, garment, mask


class TestModelConfigAndPreprocessing(unittest.TestCase):
    def tearDown(self):
        reset_manager()

    def test_config_presets_and_validation(self):
        cfg = DEFAULT_CONFIG.with_preset("fast")
        self.assertEqual(cfg.resolution, PRESETS["fast"]["resolution"])
        self.assertEqual(cfg.steps, PRESETS["fast"]["steps"])

        with self.assertRaises(ValueError):
            ModelConfig(dtype="int8")
        with self.assertRaises(ValueError):
            ModelConfig(resolution=(501, 500))  # not divisible by 8
        with self.assertRaises(ValueError):
            DEFAULT_CONFIG.with_preset("unknown")

    def test_prepare_inputs_and_errors(self):
        person, garment, mask = _sample_inputs()
        # 0/1 mask must work per input contract
        mask_01 = (mask > 0).astype(np.uint8)
        p_out, g_out, m_out = prepare_inputs(
            person, garment, mask_01, size=(384, 512), dilate_px=4
        )
        self.assertEqual(p_out.size, (384, 512))
        self.assertEqual(g_out.size, (384, 512))
        self.assertEqual(m_out.size, (384, 512))
        self.assertEqual(m_out.mode, "L")
        self.assertEqual(set(np.unique(np.asarray(m_out))).issubset({0, 255}), True)

        # Mismatched mask size raises TryOnInputError
        bad_mask = np.zeros((100, 100), dtype=np.uint8)
        with self.assertRaises(TryOnInputError):
            prepare_inputs(person, garment, bad_mask)

        with self.assertRaises(TryOnInputError):
            prepare_inputs(None, garment, mask)

    def test_virtual_try_on_baseline_and_info(self):
        person, garment, mask = _sample_inputs()
        out, info = virtual_try_on(
            person, garment, mask, backend="baseline", preset="fast", return_info=True
        )
        self.assertIsInstance(out, Image.Image)
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, PRESETS["fast"]["resolution"])
        self.assertEqual(info["backend_used"], "baseline")
        self.assertIsNone(info["fallback_reason"])
        self.assertGreaterEqual(info["seconds"], 0.0)

    def test_catvton_falls_back_gracefully_without_gpu(self):
        person, garment, mask = _sample_inputs()
        out, info = virtual_try_on(
            person, garment, mask, backend="catvton", preset="fast", return_info=True
        )
        self.assertIsInstance(out, Image.Image)
        self.assertEqual(info["backend_requested"], "catvton")
        self.assertEqual(info["backend_used"], "baseline")
        self.assertIsNotNone(info["fallback_reason"])

        with self.assertRaises(Exception):
            virtual_try_on(
                person,
                garment,
                mask,
                backend="catvton",
                preset="fast",
                allow_fallback=False,
            )

    def test_module_04_bridge_contract(self):
        person, garment, mask = _sample_inputs(h=512, w=512)
        out = run_tryon(
            agnostic_image=person,
            garment_image=garment,
            agnostic_mask=mask,
            person_image=person,
            backend="baseline",
            preset="fast",
        )
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (512, 512, 3))
        self.assertEqual(out.dtype, np.uint8)

        iface = VTONModelInterface(ModelConfig(backend="baseline"))
        out2 = iface.infer(
            agnostic_image=person,
            garment_image=garment,
            agnostic_mask=mask,
            person_image=person,
        )
        self.assertEqual(out2.shape, (512, 512, 3))
        self.assertIs(ModelInterface, VTONModelInterface)

        # Chest pixel should now have strong red component from garment
        chest_px = out2[250, 320]
        self.assertGreater(int(chest_px[0]), int(chest_px[2]) + 30)

    def test_custom_backend_registration(self):
        class EchoGreenBackend:
            name = "echo_green"

            def load(self, cfg):
                return None

            def unload(self):
                pass

            def infer(self, person, garment, mask, cfg):
                return Image.new("RGB", cfg.resolution, (0, 200, 0))

        register_backend("echo_green", EchoGreenBackend)
        person, garment, mask = _sample_inputs()
        out, info = virtual_try_on(
            person, garment, mask, backend="echo_green", preset="fast", return_info=True
        )
        self.assertEqual(info["backend_used"], "echo_green")
        self.assertEqual(out.getpixel((10, 10)), (0, 200, 0))


if __name__ == "__main__":
    unittest.main()
