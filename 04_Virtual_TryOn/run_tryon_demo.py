"""One-click interactive Real-Time Virtual Fitting Room runner for 04_Virtual_TryOn (Nabil — Team Leader).

Open this file in VS Code and click the Run (▶) button — no terminal commands needed!

Runs the complete integrated 4-module pipeline:
    01_Computer_Vision (Youssef) -> 02_Image_Processing (Metwally, Async)
    -> 04_Virtual_TryOn (Nabil: Loader, Articulated Alignment, 3-Part TPS Warp)
    -> 03_AI_Models (Mohamed Alaa: CUDA FP16 Neural VTON)
    -> 04_Virtual_TryOn (Nabil: Rendering + Full-HD Native Compositing)

Controls inside the live window:
    [N] / [P] : Next / Previous garment or outfit
    [G]       : Switch category (Men Tops / Men Pants / Full Outfits / Boys / Girls)
    [V]       : Switch view mode (Full Mirror / Split Before-After / Side-by-Side)
    [C]       : Switch input source (Webcam Live / Adult Full-Body / Kids Full-Body)
    [A]       : Toggle AI Neural VTON (GPU FP16) vs Fast Geometric Render
    [S]       : Save high-resolution snapshot to 04_Virtual_TryOn/experiments/
    [Q] / ESC : Quit
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for p in (PROJECT_ROOT, MODULE_DIR, PROJECT_ROOT / "01_Computer_Vision", PROJECT_ROOT / "03_AI_Models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from camera_manager import CameraManager  # noqa: E402
from model_evaluation import _find_demo_person_image  # noqa: E402
from tryon_config import TryOnConfig  # noqa: E402
from tryon_engine import TryOnFrameOutput, VirtualTryOnEngine  # noqa: E402
from vision_config import VisionConfig  # noqa: E402


def _build_collections(engine: VirtualTryOnEngine) -> list[tuple[str, list[dict[str, Any]]]]:
    """Build curated single-item and simultaneous full-outfit collections across all 4 categories."""
    all_hd = engine.list_catalog(hd_only=True)
    by_id = {g.product_id: g for g in all_hd}

    def _single(gid: str) -> dict[str, Any]:
        g = by_id[gid]
        return {
            "label": f"{g.product_id} - {g.product_name[:30]}",
            "top_id": None if g.clothing_type == "Bottoms" else g.product_id,
            "bottom_id": g.product_id if g.clothing_type == "Bottoms" else None,
        }

    men_top_ids = [i for i in ("HDM_W01", "HDM_W02", "HDM_W03", "HDM034", "HDM001", "HDM044", "HDM028") if i in by_id]
    men_tops = [_single(i) for i in men_top_ids]

    men_pant_ids = [i for i in ("HDM_B01", "HDM_B02") if i in by_id]
    men_pants = [_single(i) for i in men_pant_ids]

    outfits: list[dict[str, Any]] = []
    for t_id, b_id, title in (
        ("HDM_W01", "HDM_B01", "Olive Sweatshirt + Indigo Jeans"),
        ("HDM_W02", "HDM_B02", "Navy Sweater + Charcoal Chinos"),
        ("HDM_W03", "HDM_B01", "Burgundy Waffle + Indigo Jeans"),
        ("HDB_T01", "HDB_B01", "Boys Blue Sweatshirt + Navy Jeans"),
        ("HDG_T01", "HDG_B01", "Girls Lavender Sweater + Navy Trousers"),
    ):
        if t_id in by_id and b_id in by_id:
            outfits.append({"label": f"OUTFIT: {title}", "top_id": t_id, "bottom_id": b_id})

    boys = [_single(g.product_id) for g in all_hd if g.target_category == "Boys"]
    girls = [_single(g.product_id) for g in all_hd if g.target_category == "Girls"]

    cols = [
        ("Men Winter Tops", men_tops),
        ("Full Outfits (Top+Pants)", outfits),
        ("Men Pants", men_pants),
        ("Boys (Kids)", boys),
        ("Girls (Kids)", girls),
    ]
    return [(name, items) for name, items in cols if items]


def _decorate_frame(
    out: TryOnFrameOutput,
    *,
    collection_name: str,
    item_label: str,
    source_label: str,
    view_mode: str,
) -> np.ndarray:
    """Wrap the native-HD virtual mirror frame with a clean telemetry header & hotkey bar."""
    body = out.output_bgr
    # Keep display comfortable on standard laptop screens (height ~560px max)
    bh, bw = body.shape[:2]
    target_h = 540
    if bh != target_h:
        scale = target_h / float(max(1, bh))
        body = cv2.resize(body, (max(1, int(round(bw * scale))), target_h), interpolation=cv2.INTER_AREA)

    w = body.shape[1]
    min_w = 880
    if w < min_w:
        pad_l = (min_w - w) // 2
        pad_r = min_w - w - pad_l
        body = cv2.copyMakeBorder(body, 0, 0, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(24, 20, 18))
        w = min_w

    header = np.full((62, w, 3), (34, 26, 22), dtype=np.uint8)
    footer = np.full((34, w, 3), (26, 22, 18), dtype=np.uint8)

    title = f"AI Virtual Fitting Room  |  [{collection_name}]  {item_label}"
    cv2.putText(header, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 248, 252), 1, cv2.LINE_AA)

    st = out.stage_timings_ms
    mode_tag = f"{out.active_mode.upper()} ({out.device_used.upper()} {out.precision_used.upper()})"
    status = (
        f"Source: {source_label}  |  View: {view_mode.upper()}  |  {mode_tag}  |  "
        f"Live: {out.live_fps:.1f} FPS  |  Total: {out.total_latency_ms:.0f}ms "
        f"(CV {st.get('cv_ms', 0):.0f} / Warp {st.get('warp_ms', 0):.0f} / AI {st.get('render_ai_ms', 0):.0f})  |  "
        f"VRAM: {out.peak_vram_mb:.1f} MB"
    )
    cv2.putText(header, status, (12, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (125, 238, 195), 1, cv2.LINE_AA)

    controls = "[N/P] Item   [G] Category/Outfit   [V] Mirror/Split/Side   [C] Webcam/Adult/Kids   [A] AI/Fast   [S] Save   [Q] Quit"
    cv2.putText(footer, controls, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 220, 230), 1, cv2.LINE_AA)

    return cv2.vconcat([header, body, footer])


def run_virtual_mirror_demo(start_with_webcam: bool = True, self_test: bool = False) -> None:
    """Launch the full unified 01_CV + 02_IP + 03_AI_Models + 04_Virtual_TryOn Mirror."""
    engine = VirtualTryOnEngine(config=TryOnConfig(tps_grid_stride=8), device="auto")
    collections = _build_collections(engine)
    if not collections:
        raise RuntimeError("No garments found in Dataset/Catalog.")

    adult_bgr = _find_demo_person_image()
    kids_path = PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg"
    kids_bgr = cv2.imread(str(kids_path)) if kids_path.is_file() else None

    cam: CameraManager | None = None
    sources: list[str] = ["adult_photo"]
    if kids_bgr is not None:
        sources.append("kids_photo")

    if start_with_webcam and not self_test:
        try:
            cam = CameraManager(config=VisionConfig(camera_index=0, frame_width=640, frame_height=480))
            cam.open()
            ok, test_f = cam.read_frame()
            if ok and test_f is not None:
                sources.insert(0, "webcam")
                print("[OK] Webcam live! Running full integrated 4-module Virtual Mirror.")
            else:
                cam.release()
                cam = None
        except Exception as exc:
            print(f"[INFO] Webcam unavailable ({exc}) - starting in Studio Photo mode.")
            if cam is not None:
                cam.release()
                cam = None

    col_idx = 0
    item_idx = 0
    src_idx = 0
    view_modes = ["mirror", "side_by_side", "split"]
    view_idx = 0
    use_ai = True

    win_name = "AI Virtual Fitting Room - Full Mirror (04_Virtual_TryOn - Nabil)"
    print(f"[READY] Collections: {', '.join(f'{n} ({len(v)})' for n, v in collections)}")

    try:
        while True:
            col_name, items = collections[col_idx]
            cur = items[item_idx % len(items)]
            cur_src = sources[src_idx % len(sources)]
            cur_view = view_modes[view_idx % len(view_modes)]
            is_live = cur_src == "webcam" and cam is not None

            if is_live:
                ok, frame_bgr = cam.read_frame()
                if not ok or frame_bgr is None:
                    src_idx = (src_idx + 1) % len(sources)
                    continue
                src_label = "Webcam Live"
            elif cur_src == "kids_photo" and kids_bgr is not None:
                frame_bgr = kids_bgr
                src_label = "Kids Photo"
            else:
                frame_bgr = adult_bgr
                src_label = "Adult Photo"

            out = engine.process_frame(
                frame_bgr,
                top_id=cur["top_id"],
                bottom_id=cur["bottom_id"],
                live_mode=is_live,
                use_ai=use_ai,
                view_mode=cur_view,
            )
            canvas = _decorate_frame(
                out,
                collection_name=col_name,
                item_label=cur["label"],
                source_label=src_label,
                view_mode=cur_view,
            )

            if self_test:
                print(
                    f"[SELF-TEST OK] canvas={canvas.shape} mode={out.active_mode} "
                    f"items={out.active_garment_ids} device={out.device_used}/{out.precision_used} "
                    f"total={out.total_latency_ms:.1f}ms vram={out.peak_vram_mb:.1f}MB"
                )
                return

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1 if is_live else 50) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("n"), ord("N"), 83):
                item_idx = (item_idx + 1) % len(items)
                engine.reset_session()
            elif key in (ord("p"), ord("P"), 81):
                item_idx = (item_idx - 1) % len(items)
                engine.reset_session()
            elif key in (ord("g"), ord("G")):
                col_idx = (col_idx + 1) % len(collections)
                item_idx = 0
                engine.reset_session()
            elif key in (ord("v"), ord("V")):
                view_idx = (view_idx + 1) % len(view_modes)
            elif key in (ord("c"), ord("C")):
                src_idx = (src_idx + 1) % len(sources)
                engine.reset_session()
            elif key in (ord("a"), ord("A")):
                use_ai = not use_ai
            elif key in (ord("s"), ord("S")):
                out_dir = MODULE_DIR / "experiments"
                out_dir.mkdir(parents=True, exist_ok=True)
                tag = "_".join(out.active_garment_ids) or "snapshot"
                save_path = out_dir / f"mirror_{tag}_{cur_view}.png"
                cv2.imwrite(str(save_path), canvas)
                print(f"[SAVED] Snapshot written to: {save_path}")

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if not self_test:
            cv2.destroyAllWindows()
        if cam is not None:
            cam.release()
        engine.close()


if __name__ == "__main__":
    run_virtual_mirror_demo(
        start_with_webcam=("--photo" not in sys.argv),
        self_test=("--self-test" in sys.argv),
    )
