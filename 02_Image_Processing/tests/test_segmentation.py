"""Unit and pipeline tests for human segmentation, multi-mask parsing, one-piece detection, and agnostic masking."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from body_parsing import parse_body_parts  # noqa: E402
from human_segmentation import (  # noqa: E402
    MP_CLASS_BODY_SKIN,
    MP_CLASS_CLOTHES,
    MP_CLASS_FACE_SKIN,
    HumanSegmenter,
)
from image_enhancement import refine_and_feather_mask  # noqa: E402
from image_processing_config import DEFAULT_CONFIG  # noqa: E402
from mask_generation import (  # noqa: E402
    ImageProcessingPipeline,
    deliver_to_ai_models,
    deliver_to_virtual_tryon,
    format_payload_for_ai_models,
    format_payload_for_virtual_tryon,
    process_frame,
)
from run_custom_images import main as run_custom_images_main  # noqa: E402


def _build_synthetic_person_scene(
    height: int = 480,
    width: int = 640,
    torso_half_w: int = 78,
    scale: float = 1.0,
    one_piece: bool = False,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    """Create a deterministic RGB person scene supporting slim, broad/heavy, child, and 1/2-piece builds."""
    image = np.full((height, width, 3), (220, 225, 232), dtype=np.uint8)
    image[:, ::16] = (210, 215, 224)

    cx = width // 2
    skin_rgb = (224, 172, 138)
    hair_rgb = (40, 32, 28)
    shirt_rgb = (35, 95, 195)
    pants_rgb = shirt_rgb if one_piece else (45, 52, 68)

    y_off = int(height * (1.0 - scale) * 0.5)
    s = scale

    def sy(y: float) -> int:
        return int(round(y_off + y * s))

    def sx(dx: float) -> int:
        return int(round(cx + dx * s))

    head_r = max(16, int(round(34 * s)))
    hair_r = max(20, int(round(42 * s)))
    thw = int(round(torso_half_w * s))

    # Head + hair + neck
    cv2.circle(image, (cx, sy(105)), hair_r, hair_rgb, -1)
    cv2.circle(image, (cx, sy(114)), head_r, skin_rgb, -1)
    cv2.rectangle(image, (sx(-16), sy(142)), (sx(16), sy(175)), skin_rgb, -1)

    # Upper-body garment + sleeves
    cv2.rectangle(image, (cx - thw, sy(172)), (cx + thw, sy(325)), shirt_rgb, -1)
    arm_x = thw + int(round(45 * s))
    cv2.line(image, (cx - thw, sy(190)), (cx - arm_x, sy(275)), shirt_rgb, max(12, int(24 * s)))
    cv2.line(image, (cx + thw, sy(190)), (cx + arm_x, sy(275)), shirt_rgb, max(12, int(24 * s)))

    # Forearms + hands (left hand crossing over chest)
    cv2.line(image, (cx - arm_x, sy(275)), (cx - arm_x - 5, sy(335)), skin_rgb, max(10, int(16 * s)))
    cv2.circle(image, (cx - arm_x - 5, sy(342)), max(8, int(15 * s)), skin_rgb, -1)

    hand_chest_x = cx + max(10, thw // 3)
    cv2.line(image, (cx + arm_x, sy(275)), (hand_chest_x + 5, sy(250)), skin_rgb, max(10, int(16 * s)))
    cv2.circle(image, (hand_chest_x, sy(248)), max(9, int(16 * s)), skin_rgb, -1)

    # Lower body (either continuous dress or distinct pants)
    if one_piece:
        cv2.rectangle(image, (cx - thw, sy(325)), (cx + thw, sy(455)), pants_rgb, -1)
    else:
        leg_w = max(20, int(round(thw * 0.85)))
        cv2.rectangle(image, (cx - leg_w, sy(325)), (cx - 10, sy(465)), pants_rgb, -1)
        cv2.rectangle(image, (cx + 10, sy(325)), (cx + leg_w, sy(465)), pants_rgb, -1)

    keypoints = {
        "nose": (float(cx), float(sy(114))),
        "left_shoulder": (float(cx + thw - 4), float(sy(185))),
        "right_shoulder": (float(cx - thw + 4), float(sy(185))),
        "left_elbow": (float(cx + arm_x), float(sy(275))),
        "right_elbow": (float(cx - arm_x), float(sy(275))),
        "left_wrist": (float(hand_chest_x), float(sy(248))),
        "right_wrist": (float(cx - arm_x - 5), float(sy(342))),
        "left_hip": (float(cx + int(thw * 0.72)), float(sy(325))),
        "right_hip": (float(cx - int(thw * 0.72)), float(sy(325))),
        "left_knee": (float(cx + int(thw * 0.65)), float(sy(400))),
        "right_knee": (float(cx - int(thw * 0.65)), float(sy(400))),
    }
    return image, keypoints


def test_human_segmenter_methods_return_valid_masks() -> None:
    scene, _ = _build_synthetic_person_scene()
    segmenter = HumanSegmenter(config=DEFAULT_CONFIG)
    try:
        for method in ("otsu", "grabcut", "mediapipe_binary", "mediapipe"):
            res = segmenter.segment(scene, method=method)
            assert res.person_mask.shape == scene.shape[:2]
            assert res.person_mask.dtype == np.uint8
            assert set(np.unique(res.person_mask)).issubset({0, 255})
            assert res.confidence_mask.shape == scene.shape[:2]
            assert res.confidence_mask.dtype == np.float32
    finally:
        segmenter.close()


def test_full_pipeline_preserves_face_and_hands_and_builds_multi_masks() -> None:
    scene, keypoints = _build_synthetic_person_scene(one_piece=False)
    pipeline = ImageProcessingPipeline(config=DEFAULT_CONFIG)
    try:
        out_upper = pipeline.process_frame(
            scene, keypoints_dict=keypoints, segmentation_method="grabcut", target_part="upper"
        )
        out_lower = pipeline.process_frame(
            scene, keypoints_dict=keypoints, segmentation_method="grabcut", target_part="lower"
        )
        out_full = pipeline.process_frame(
            scene, keypoints_dict=keypoints, segmentation_method="grabcut", target_part="full"
        )

        expected_keys = {
            "processed_frame",
            "person_mask",
            "person_alpha",
            "clothing_mask",
            "upper_clothing_mask",
            "lower_clothing_mask",
            "full_clothing_mask",
            "preserve_mask",
            "body_parse_map",
            "agnostic_mask",
            "agnostic_alpha",
            "upper_agnostic_mask",
            "lower_agnostic_mask",
            "full_agnostic_mask",
            "clothing_agnostic_image",
            "upper_agnostic_image",
            "lower_agnostic_image",
            "full_agnostic_image",
            "garment_structure",
            "active_target",
            "waist_split_y",
            "body_profile",
            "keypoints_resized",
            "transform_info",
            "segmentation_method",
            "latency_ms",
        }
        assert expected_keys.issubset(out_upper.keys())
        assert out_upper["garment_structure"] == "two_piece"
        assert out_upper["active_target"] == "upper"
        assert out_lower["active_target"] == "lower"
        # Full/whole mask must NEVER be activated on a two-piece outfit
        assert out_full["active_target"] == "upper"
        assert np.count_nonzero(out_upper["full_clothing_mask"]) == 0
        assert np.count_nonzero(out_upper["full_agnostic_mask"]) == 0
        assert np.count_nonzero(out_upper["upper_clothing_mask"]) > 2000
        assert np.count_nonzero(out_upper["lower_clothing_mask"]) > 1500
        assert np.count_nonzero(
            cv2.bitwise_and(out_upper["upper_agnostic_mask"], out_upper["lower_agnostic_mask"])
        ) == 0

        # Ensure face & overlapping left wrist remain strictly protected
        nose_x, nose_y = map(int, map(round, out_upper["keypoints_resized"]["nose"]))
        wrist_x, wrist_y = map(int, map(round, out_upper["keypoints_resized"]["left_wrist"]))
        assert out_upper["preserve_mask"][nose_y, nose_x] == 255
        assert out_upper["agnostic_mask"][nose_y, nose_x] == 0
        assert out_upper["preserve_mask"][wrist_y, wrist_x] == 255
        assert out_upper["agnostic_mask"][wrist_y, wrist_x] == 0
    finally:
        pipeline.close()


def test_body_builds_child_slim_and_broad_weights_adapt_cleanly() -> None:
    child_img, child_kp = _build_synthetic_person_scene(torso_half_w=62, scale=0.65)
    broad_img, broad_kp = _build_synthetic_person_scene(torso_half_w=125, scale=1.0)

    out_child = process_frame(child_img, keypoints_dict=child_kp, segmentation_method="grabcut")
    out_broad = process_frame(broad_img, keypoints_dict=broad_kp, segmentation_method="grabcut")

    assert out_child["body_profile"]["body_scale_px"] < out_broad["body_profile"]["body_scale_px"]
    assert out_broad["body_profile"]["body_scale_category"] == "broad"
    assert np.count_nonzero(out_child["upper_clothing_mask"]) > 800
    assert np.count_nonzero(out_broad["upper_clothing_mask"]) > np.count_nonzero(
        out_child["upper_clothing_mask"]
    )


def test_empty_background_frame_does_not_crash() -> None:
    blank = np.full((360, 480, 3), 180, dtype=np.uint8)
    out = process_frame(blank, keypoints_dict=None)
    assert out["processed_frame"].shape == (512, 512, 3)
    assert np.count_nonzero(out["clothing_mask"]) == 0
    assert np.count_nonzero(out["agnostic_mask"]) == 0
    assert out["latency_ms"] >= 0.0


def test_real_one_piece_and_two_piece_samples_when_present() -> None:
    samples_dir = MODULE_DIR.parent / "Dataset" / "Samples"
    one_piece_path = samples_dir / "female_sample_1.png"
    two_piece_path = samples_dir / "female_sample_2.png"
    male_one_piece_path = samples_dir / "male_sample_2.png"
    male_two_piece_path = samples_dir / "male_sample_1.png"

    if not all(p.is_file() for p in (one_piece_path, two_piece_path, male_one_piece_path, male_two_piece_path)):
        return

    pipeline = ImageProcessingPipeline(config=DEFAULT_CONFIG)
    try:
        # 1. One-piece female dress -> must cover ENTIRE dress (not chopped at hip!)
        dress_rgb = cv2.cvtColor(cv2.imread(str(one_piece_path)), cv2.COLOR_BGR2RGB)
        out_dress = pipeline.process_frame(dress_rgb, segmentation_method="mediapipe")
        assert out_dress["garment_structure"] == "one_piece"
        assert out_dress["active_target"] == "full"
        ys_dress = np.where(out_dress["agnostic_mask"] > 0)[0]
        assert int(ys_dress.max()) > 395  # full skirt/hem down near shins, not cut at 300!
        # Bare legs/sandals below dress & face above remain untouched
        assert np.count_nonzero(out_dress["preserve_mask"]) > 4000
        assert np.all(out_dress["agnostic_mask"][430:, :] == 0)

        # 2. One-piece male tunic -> must cover ENTIRE tunic
        tunic_rgb = cv2.cvtColor(cv2.imread(str(male_one_piece_path)), cv2.COLOR_BGR2RGB)
        out_tunic = pipeline.process_frame(tunic_rgb, segmentation_method="mediapipe")
        assert out_tunic["garment_structure"] == "one_piece"
        assert out_tunic["active_target"] == "full"
        assert int(np.where(out_tunic["agnostic_mask"] > 0)[0].max()) > 400

        # 3. Two-piece female (white shirt + navy skirt) -> separate upper & lower masks, NO full mask
        f2_rgb = cv2.cvtColor(cv2.imread(str(two_piece_path)), cv2.COLOR_BGR2RGB)
        out_f2_up = pipeline.process_frame(f2_rgb, segmentation_method="mediapipe", target_part="upper")
        out_f2_low = pipeline.process_frame(f2_rgb, segmentation_method="mediapipe", target_part="lower")
        out_f2_full_req = pipeline.process_frame(f2_rgb, segmentation_method="mediapipe", target_part="full")
        assert out_f2_up["garment_structure"] == "two_piece"
        assert out_f2_up["waist_split_y"] is not None
        assert out_f2_full_req["active_target"] == "upper"  # refuses whole-piece mask on 2-piece
        assert np.count_nonzero(out_f2_up["full_clothing_mask"]) == 0
        assert np.count_nonzero(out_f2_up["full_agnostic_mask"]) == 0
        assert np.count_nonzero(out_f2_up["upper_clothing_mask"]) > 4000
        assert np.count_nonzero(out_f2_low["lower_clothing_mask"]) > 4000
        assert np.count_nonzero(
            cv2.bitwise_and(out_f2_up["upper_agnostic_mask"], out_f2_low["lower_agnostic_mask"])
        ) == 0

        # 4. Two-piece male (red shirt + jeans) -> separate upper & lower masks, NO full mask, shoes untouched
        m1_rgb = cv2.cvtColor(cv2.imread(str(male_two_piece_path)), cv2.COLOR_BGR2RGB)
        out_m1 = pipeline.process_frame(m1_rgb, segmentation_method="mediapipe")
        assert out_m1["garment_structure"] == "two_piece"
        assert np.count_nonzero(out_m1["full_clothing_mask"]) == 0
        assert np.count_nonzero(out_m1["full_agnostic_mask"]) == 0
        assert np.count_nonzero(out_m1["upper_clothing_mask"]) > 6000
        assert np.count_nonzero(out_m1["lower_clothing_mask"]) > 8000
        assert np.count_nonzero(
            cv2.bitwise_and(out_m1["upper_agnostic_mask"], out_m1["lower_agnostic_mask"])
        ) == 0
        assert np.all(out_m1["agnostic_mask"][475:, :] == 0)  # shoes stay protected
    finally:
        pipeline.close()


def test_run_custom_images_cli_exports_strips_masks_and_reports(tmp_path: Path) -> None:
    input_dir = tmp_path / "صور_اختبار"
    output_dir = tmp_path / "custom_out"
    input_dir.mkdir()

    two_piece_rgb, _ = _build_synthetic_person_scene(one_piece=False)
    one_piece_rgb, _ = _build_synthetic_person_scene(one_piece=True)

    for fname, rgb in (("طقم_قطعتين.png", two_piece_rgb), ("قطعة_واحدة.jpg", one_piece_rgb)):
        ok, buf = cv2.imencode(Path(fname).suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        buf.tofile(str(input_dir / fname))

    exit_code = run_custom_images_main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--method",
            "grabcut",
            "--save-masks",
        ]
    )
    assert exit_code == 0
    assert (output_dir / "طقم_قطعتين_comparison.png").is_file()
    assert (output_dir / "قطعة_واحدة_comparison.png").is_file()
    assert (output_dir / "طقم_قطعتين_upper_clothing_mask.png").is_file()
    assert (output_dir / "طقم_قطعتين_lower_clothing_mask.png").is_file()
    assert (output_dir / "طقم_قطعتين_full_clothing_mask.png").is_file()
    assert (output_dir / "summary_grid.png").is_file()
    assert (output_dir / "results_summary.csv").is_file()

    summary = json.loads((output_dir / "results_summary.json").read_text(encoding="utf-8"))
    assert summary["processed_count"] == 2
    assert len(summary["results"]) == 2


def test_headwear_hijab_is_protected_and_shoulders_stay_below_head() -> None:
    h, w = 512, 512
    rgb = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    person_mask = np.zeros((h, w), dtype=np.uint8)
    m = np.zeros((h, w), dtype=np.uint8)

    # Hijab hood framing face (labeled as MP_CLASS_CLOTHES around face skin)
    cv2.ellipse(person_mask, (256, 56), (34, 42), 0, 0, 360, 255, -1)
    cv2.ellipse(m, (256, 56), (34, 42), 0, 0, 360, MP_CLASS_CLOTHES, -1)
    cv2.ellipse(m, (256, 56), (20, 26), 0, 0, 360, MP_CLASS_FACE_SKIN, -1)

    # Long black one-piece abaya below head (y=102..470) + bare hands
    cv2.rectangle(person_mask, (186, 102), (326, 470), 255, -1)
    cv2.rectangle(m, (186, 102), (326, 470), MP_CLASS_CLOTHES, -1)
    cv2.circle(m, (186, 260), 12, MP_CLASS_BODY_SKIN, -1)
    cv2.circle(m, (326, 260), 12, MP_CLASS_BODY_SKIN, -1)

    parts = parse_body_parts(rgb, person_mask, keypoints_dict=None, multiclass_map=m)
    # Hijab around upper face & crown must be protected, never treated as replaceable torso clothing
    assert parts["preserve_mask"][24, 256] == 255
    assert parts["semantic_clothes_mask"][24, 256] == 0
    assert parts["preserve_mask"][56, 228] == 255
    assert parts["semantic_clothes_mask"][56, 228] == 0
    # Lower abaya remains active clothing, and inferred build must not collapse to "broad"
    assert parts["semantic_clothes_mask"][260, 256] == 255
    assert parts["body_profile"]["body_scale_category"] in ("slim", "medium")


def test_two_piece_long_coat_flaps_stay_in_upper_and_out_of_lower() -> None:
    scene, keypoints = _build_synthetic_person_scene(one_piece=False)
    # Recolor shirt->navy coat + dark charcoal trousers and add navy coat flaps below waist (y=325..405)
    coat_rgb = (30, 68, 170)
    trouser_rgb = (48, 52, 62)
    cx = 320
    scene[172:325, cx - 78 : cx + 78] = coat_rgb
    scene[325:465, cx - 66 : cx - 10] = trouser_rgb
    scene[325:465, cx + 10 : cx + 66] = trouser_rgb
    # Outer coat flaps extending down on both sides of the trousers
    scene[325:405, cx - 92 : cx - 68] = coat_rgb
    scene[325:405, cx + 68 : cx + 92] = coat_rgb

    out = process_frame(scene, keypoints_dict=keypoints, segmentation_method="grabcut")
    assert out["garment_structure"] == "two_piece"
    assert np.count_nonzero(out["full_clothing_mask"]) == 0
    assert (
        np.count_nonzero(
            cv2.bitwise_and(out["upper_agnostic_mask"], out["lower_agnostic_mask"])
        )
        == 0
    )

    # Map flap coordinate (cx - 80, y = 365) into resized 512x512 space
    info = out["transform_info"]
    fx = int(round((cx - 80) * float(info["scale"]) + float(info["pad_left"])))
    fy = int(round(365 * float(info["scale"]) + float(info["pad_top"])))
    assert out["upper_clothing_mask"][fy, fx] == 255
    assert out["lower_clothing_mask"][fy, fx] == 0


def test_standardized_team_api_and_handoff_contracts() -> None:
    pkg = importlib.import_module("02_Image_Processing")
    for attr in (
        "enhance_camera_frame",
        "adjust_lighting_and_contrast",
        "isolate_person_from_background",
        "detect_clothing_region",
        "generate_clothing_agnostic_mask",
        "refine_and_feather_mask",
        "deliver_to_ai_models",
        "deliver_to_virtual_tryon",
        "format_payload_for_ai_models",
        "format_payload_for_virtual_tryon",
    ):
        assert hasattr(pkg, attr)
        assert getattr(pkg, attr).__name__ == attr

    assert pkg.preprocess_frame is pkg.enhance_camera_frame
    assert pkg.enhance_lighting is pkg.adjust_lighting_and_contrast
    assert pkg.segment_human is pkg.isolate_person_from_background
    assert pkg.segment_clothing is pkg.detect_clothing_region
    assert pkg.process_frame is pkg.generate_clothing_agnostic_mask
    assert ImageProcessingPipeline.process_frame is ImageProcessingPipeline.generate_clothing_agnostic_mask

    scene, keypoints = _build_synthetic_person_scene(one_piece=False)

    # Combined mask cleaner + edge feathering helper
    sample_mask = np.zeros((100, 100), dtype=np.uint8)
    sample_mask[20:80, 20:80] = 255
    refined, alpha = refine_and_feather_mask(sample_mask)
    assert refined.dtype == np.uint8 and refined.shape == (100, 100)
    assert alpha.dtype == np.float32 and 0.0 <= float(alpha.min()) <= float(alpha.max()) <= 1.0

    # Shared single-pass output formatted for both Mohamed Alaa and Nabil
    base = pkg.generate_clothing_agnostic_mask(
        scene, keypoints_dict=keypoints, segmentation_method="grabcut"
    )
    ai_from_base = format_payload_for_ai_models(base)
    tryon_from_base = format_payload_for_virtual_tryon(base)
    assert {"person_image", "agnostic_image", "clothing_mask", "preserve_mask"}.issubset(
        ai_from_base.keys()
    )
    assert {
        "frame",
        "person_alpha",
        "target_clothing_alpha",
        "foreground_preserve_mask",
        "keypoints_resized",
    }.issubset(tryon_from_base.keys())

    # Direct handoffs with catalog_clothing_type mapping ("Tops", "Bottoms")
    ai_top = deliver_to_ai_models(
        scene,
        keypoints_dict=keypoints,
        segmentation_method="grabcut",
        catalog_clothing_type="Tops",
    )
    tryon_bottom = deliver_to_virtual_tryon(
        scene,
        keypoints_dict=keypoints,
        segmentation_method="grabcut",
        catalog_clothing_type="Bottoms",
    )
    assert ai_top["active_target"] == "upper"
    assert tryon_bottom["active_target"] == "lower"
