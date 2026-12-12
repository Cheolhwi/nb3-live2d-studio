#!/usr/bin/env python3
"""
Universal Character-Agnostic Nano Banana 3 -> Live2D Rig Processor

Zero hardcoded pixel coordinates and zero hardcoded eye colors!
Automatically detects:
- Face horizontal midline (MID_X) & anatomical head/neck pivots from face_base
- Left/Right iris centers & radii from eyes_iris_only (works for ANY eye color)
- Dynamic eye/brow/nose/mouth ROIs via connected components & master-vs-face diff
- Optional accessory layers (outerwear, headgear, rear/front props) — skipped gracefully if absent

Usage:
  python3 scripts/universal_process_rig.py --raw-dir <dir> --out-dir <model_dir> [--verify-dir <dir>] [--name "My Character"]
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def dilate_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] |
            p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
            p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def erode_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return ~dilate_bool(~mask, radius)


def close_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return erode_bool(dilate_bool(mask, radius), radius)


def keep_large_components(mask: np.ndarray, min_area: int = 20) -> np.ndarray:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return mask
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = mask[y0:y1, x0:x1]
    sh, sw = sub.shape
    visited = np.zeros_like(sub, dtype=bool)
    keep = np.zeros_like(sub, dtype=bool)

    for sy in range(sh):
        for sx in range(sw):
            if sub[sy, sx] and not visited[sy, sx]:
                q = deque([(sy, sx)])
                visited[sy, sx] = True
                comp = []
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < sh and 0 <= nx < sw and sub[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))
                if len(comp) >= min_area:
                    for cy, cx in comp:
                        keep[cy, cx] = True

    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = keep
    return out


def keep_main_connected_component(mask: np.ndarray, bridge_radius: int = 2, min_area: int = 200) -> np.ndarray:
    """Keep only the largest 8-connected foreground component (after optional small gap bridging), discarding tiny specks."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros_like(mask, dtype=bool)
    y0, y1 = max(0, int(ys.min()) - bridge_radius), min(mask.shape[0], int(ys.max()) + bridge_radius + 1)
    x0, x1 = max(0, int(xs.min()) - bridge_radius), min(mask.shape[1], int(xs.max()) + bridge_radius + 1)
    sub = mask[y0:y1, x0:x1]
    bridged = dilate_bool(sub, bridge_radius) if bridge_radius > 0 else sub
    sh, sw = bridged.shape
    visited = np.zeros_like(bridged, dtype=bool)
    best_comp = []

    for sy in range(sh):
        for sx in range(sw):
            if bridged[sy, sx] and not visited[sy, sx]:
                q = deque([(sy, sx)])
                visited[sy, sx] = True
                comp = []
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < sh and 0 <= nx < sw and bridged[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))
                if len(comp) > len(best_comp):
                    best_comp = comp

    out = np.zeros_like(mask, dtype=bool)
    if len(best_comp) < min_area:
        return out
    keep_sub = np.zeros_like(bridged, dtype=bool)
    for cy, cx in best_comp:
        keep_sub[cy, cx] = True
    out[y0:y1, x0:x1] = sub & keep_sub
    return out


def translate_rgba(rgba: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Integer-pixel translation of a full-canvas RGBA image with zero resampling blur."""
    if dx == 0 and dy == 0:
        return rgba
    H, W = rgba.shape[:2]
    out = np.zeros_like(rgba)
    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    src_x1 = min(W, W - dx)
    src_y1 = min(H, H - dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y0 + (src_y1 - src_y0), dst_x0:dst_x0 + (src_x1 - src_x0)] = rgba[src_y0:src_y1, src_x0:src_x1]
    return out


def trim_torso_leakage(
    arm_rgba: np.ndarray,
    torso_mask: np.ndarray | None,
    is_left: bool,
    target_pivot_px: tuple[float, float],
) -> np.ndarray:
    """
    Smoothly remove accidental torso/jacket front-panel leakage (e.g., hanging coat hems or chest lapels)
    WITHOUT ever cutting a hard 90-degree notch into the armpit!
    Because arm_R_raised / arm_L_raised render BEHIND body_inner & jacket_torso, preserving a generous
    feathered overhang (~22px inside the torso silhouette around the shoulder/armpit) guarantees zero
    white armpit gaps during arm lift, bob, and wave motions.
    """
    if torso_mask is None or not np.any(torso_mask):
        return arm_rgba
    H, W = arm_rgba.shape[:2]
    tx, ty = target_pivot_px
    yy, xx = np.mgrid[0:H, 0:W]

    # Erode torso inward by 22px so the entire outer armhole/shoulder/armpit overhang stays 100% intact!
    deep_torso = erode_bool(torso_mask, 22)
    # Only strip hanging front jacket panels well below the armpit (ty + 155px) or deep past the chest midline
    if not is_left:
        # Viewer's left (arm_R_raised): torso center is to the RIGHT
        hanging_hem = torso_mask & (yy > ty + 155.0) & (xx > tx - 20.0)
        deep_chest = deep_torso & (xx > tx + 42.0)
    else:
        # Viewer's right (arm_L_raised): torso center is to the LEFT
        hanging_hem = torso_mask & (yy > ty + 155.0) & (xx < tx + 20.0)
        deep_chest = deep_torso & (xx < tx - 42.0)

    remove = hanging_hem | deep_chest
    if not np.any(remove):
        return arm_rgba

    # Smooth 7px alpha feather along the trim boundary so no hard straight edge can ever appear
    keep_mask = (~remove).astype(np.float32) * 255.0
    keep_soft = np.array(
        Image.fromarray(keep_mask.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=3.5)),
        dtype=np.float32,
    ) / 255.0
    out = arm_rgba.copy()
    out[:, :, 3] = np.clip(np.round(out[:, :, 3].astype(np.float32) * keep_soft), 0, 255).astype(np.uint8)
    out[out[:, :, 3] < 4, :3] = 0
    out[out[:, :, 3] < 4, 3] = 0
    return out


def align_raised_arm_to_shoulder(
    arm_rgba: np.ndarray,
    is_left: bool,
    target_pivot_px: tuple[float, float],
    ref_inner_x: float | None = None,
    torso_mask: np.ndarray | None = None,
    max_shift: int = 24,
):
    """
    Trim torso-panel leakage, keep the main connected arm component, and verify/align
    the inner-bottom shoulder cap to the exact original torso shoulder socket (clamped to +/-max_shift px).
    """
    H, W = arm_rgba.shape[:2]
    tx, ty = target_pivot_px

    trimmed = trim_torso_leakage(arm_rgba, torso_mask, is_left=is_left, target_pivot_px=target_pivot_px)
    fg_mask = trimmed[:, :, 3] > 20
    main_mask = keep_main_connected_component(fg_mask, bridge_radius=3, min_area=300)
    if not np.any(main_mask):
        return np.zeros_like(arm_rgba), (0, 0), False

    # Keep soft anti-aliased fringe within 2px of main connected component
    clean_mask = dilate_bool(main_mask, 2) & (trimmed[:, :, 3] > 6)
    cleaned = mask_region(trimmed, clean_mask)

    ys, xs = np.where(cleaned[:, :, 3] > 60)
    if len(xs) < 100:
        return cleaned, (0, 0), False

    # Check if the unshifted raised arm ALREADY solidly overlaps the target shoulder socket
    px_i = int(np.clip(round(tx), 0, W - 1))
    py_i = int(np.clip(round(ty), 0, H - 1))
    win = cleaned[max(0, py_i - 8):min(H, py_i + 9), max(0, px_i - 8):min(W, px_i + 9), 3]
    pivot_cov = float((win > 120).mean()) if win.size > 0 else 0.0

    if pivot_cov >= 0.60:
        # Unshifted raised shoulder cap already solidly covers the exact torso shoulder socket!
        dx, dy = 0, 0
    else:
        # Measure inner shoulder cap strictly around the shoulder band (ignoring raised hands & hanging straps)
        band_sel = (ys >= ty - 85.0) & (ys <= ty + 95.0)
        if int(band_sel.sum()) < 80:
            y_min, y_max = int(ys.min()), int(ys.max())
            band_sel = ys >= (y_min + (y_max - y_min) * 0.45)
        if int(band_sel.sum()) < 30:
            band_sel = np.ones_like(ys, dtype=bool)

        xs_band = xs[band_sel]
        ys_band = ys[band_sel]

        if not is_left:
            # Viewer's left (arm_R_raised): inner shoulder cap is on the RIGHT side (max x)
            inner_edge_x = float(np.percentile(xs_band, 98))
            strip_sel = xs_band >= (inner_edge_x - 38.0)
            desired_inner_x = min(ref_inner_x, tx + 32.0) if ref_inner_x is not None else (tx + 22.0)
        else:
            # Viewer's right (arm_L_raised): inner shoulder cap is on the LEFT side (min x)
            inner_edge_x = float(np.percentile(xs_band, 2))
            strip_sel = xs_band <= (inner_edge_x + 38.0)
            desired_inner_x = max(ref_inner_x, tx - 32.0) if ref_inner_x is not None else (tx - 22.0)

        if int(strip_sel.sum()) < 15:
            strip_sel = np.ones_like(xs_band, dtype=bool)

        # Target upper-center of the shoulder cap (p35 vertically in the inner shoulder strip)
        cap_y = float(np.percentile(ys_band[strip_sel], 35))
        raw_dx = desired_inner_x - inner_edge_x
        raw_dy = ty - cap_y

        dx = int(round(np.clip(raw_dx, -max_shift, max_shift)))
        dy = int(round(np.clip(raw_dy, -max_shift, max_shift)))

    aligned = translate_rgba(cleaned, dx, dy)
    if dx != 0 or dy != 0:
        # Re-trim torso leakage after translation in case shift moved pixels deep into torso
        aligned = trim_torso_leakage(aligned, torso_mask, is_left=is_left, target_pivot_px=target_pivot_px)
    win_after = aligned[max(0, py_i - 8):min(H, py_i + 9), max(0, px_i - 8):min(W, px_i + 9), 3]
    covered_after = float((win_after > 120).mean()) > 0.30 if win_after.size > 0 else False
    return aligned, (dx, dy), covered_after


def measure_ref_arm_inner_x(arm_rgba_canvas: np.ndarray, is_left: bool) -> float | None:
    """Measure the inner shoulder tuck x-coordinate in the upper 25% of a lowered arm."""
    ys, xs = np.where(arm_rgba_canvas[:, :, 3] > 60)
    if len(xs) < 60:
        return None
    top_cut = ys.min() + (ys.max() - ys.min()) * 0.25
    m_top = ys <= top_cut
    if int(m_top.sum()) < 20:
        return None
    return float(np.percentile(xs[m_top], 8 if is_left else 92))


def render_raised_arms_verify(
    model_dir: Path,
    manifest: dict,
    verify_out: Path,
):
    """Render a 3-panel verification sheet: Neutral | Raised Reassembly | Isolated Raised Arms."""
    W, H = int(manifest["canvasWidth"]), int(manifest["canvasHeight"])
    parts_dir = model_dir / "parts"
    parts = sorted(manifest["parts"], key=lambda p: p["zIndex"])

    skip_common = {
        "eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
    }

    def compose(skip_ids: set[str], only_ids: set[str] | None = None):
        canvas = Image.new("RGBA", (W, H), (22, 26, 38, 255))
        for p in parts:
            pid = p["id"]
            if only_ids is not None and pid not in only_ids:
                continue
            if pid in skip_ids:
                continue
            part_path = parts_dir / f"{pid}.png"
            if not part_path.exists():
                continue
            im = Image.open(part_path).convert("RGBA")
            canvas.alpha_composite(im, (int(p["bounds"]["x"]), int(p["bounds"]["y"])))
        return canvas

    neutral_panel = compose(skip_common | {"arm_R_raised", "arm_L_raised"})
    raised_panel = compose(skip_common | {"arm_R", "arm_L"})
    isolated_panel = compose(set(), only_ids={"arm_R_raised", "arm_L_raised"})

    comp = Image.new("RGB", (W * 3, H), (16, 20, 30))
    comp.paste(neutral_panel.convert("RGB"), (0, 0))
    comp.paste(raised_panel.convert("RGB"), (W, 0))
    comp.paste(isolated_panel.convert("RGB"), (W * 2, 0))

    draw = ImageDraw.Draw(comp)
    # Draw shoulder pivot crosshairs on panel 2 & panel 3 and bounding boxes on panel 3
    for pid, color in [("arm_R_raised", (80, 255, 210)), ("arm_L_raised", (255, 190, 90))]:
        p = next((x for x in parts if x["id"] == pid), None)
        if not p:
            continue
        px = int(round(p["pivot"][0] * W))
        py = int(round(p["pivot"][1] * H))
        b = p["bounds"]
        for offset_x in (W, W * 2):
            draw.line([offset_x + px - 14, py, offset_x + px + 14, py], fill=color, width=2)
            draw.line([offset_x + px, py - 14, offset_x + px, py + 14], fill=color, width=2)
            draw.ellipse([offset_x + px - 5, py - 5, offset_x + px + 5, py + 5], outline=color, width=2)
        draw.rectangle(
            [W * 2 + b["x"], b["y"], W * 2 + b["x"] + b["w"], b["y"] + b["h"]],
            outline=color,
            width=2,
        )

    labels = [
        (0, "Original Neutral (Lowered Arms)"),
        (W, "Raised-Arm Pose-Swap Composite"),
        (W * 2, "Isolated Raised Arms + Pivots"),
    ]
    for ox, text in labels:
        draw.rectangle([ox + 12, 12, ox + 360, 42], fill=(10, 14, 24))
        draw.text((ox + 20, 20), text, fill=(140, 245, 220))

    verify_out.parent.mkdir(parents=True, exist_ok=True)
    comp.save(verify_out)
    print(f"[RaisedArms] Saved verification composite -> {verify_out}")


def add_raised_arms_to_model(
    raw_arms_path: Path,
    model_dir: Path,
    verify_out: Path | None = None,
):
    """Extract arm_R_raised.png & arm_L_raised.png from raw_arms_raised.png and splice into existing rig.json."""
    rig_path = model_dir / "rig.json"
    if not rig_path.exists():
        raise FileNotFoundError(f"Missing {rig_path}")
    manifest = json.loads(rig_path.read_text(encoding="utf-8"))
    W = int(manifest["canvasWidth"])
    H = int(manifest["canvasHeight"])
    parts_dir = model_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    parts = manifest["parts"]
    arm_R_entry = next((p for p in parts if p["id"] == "arm_R"), None)
    arm_L_entry = next((p for p in parts if p["id"] == "arm_L"), None)
    if arm_R_entry is None and arm_L_entry is None:
        raise RuntimeError("rig.json does not contain arm_R or arm_L entries.")

    ref_src = (arm_R_entry or arm_L_entry)["src"]
    src_prefix = ref_src.rsplit("/", 1)[0] if "/" in ref_src else "./parts"

    # Compute anatomical midline between shoulder sockets (fallback to headPivot / W//2)
    if arm_R_entry and arm_L_entry:
        mid_x = int(round(((arm_R_entry["pivot"][0] + arm_L_entry["pivot"][0]) * 0.5) * W))
    elif "headPivot" in manifest:
        mid_x = int(round(manifest["headPivot"][0] * W))
    else:
        mid_x = W // 2

    # Matte at native 2K resolution with identical anti-halo #FF00FF unmixing, then 2x premultiplied Lanczos downsample
    rgba_hi = matte_magenta(raw_arms_path, target_size=None, m_low=26.0, m_high=155.0, edge_radius=5)
    rgba = downsample_to(rgba_hi, W, H)

    raw_R, raw_L = split_lr(rgba, mid_x)

    def load_ref_arm_canvas(entry):
        if not entry:
            return None
        p_file = parts_dir / f"{entry['id']}.png"
        if not p_file.exists():
            return None
        canvas = np.zeros((H, W, 4), dtype=np.uint8)
        im = np.array(Image.open(p_file).convert("RGBA"))
        bx, by = int(entry["bounds"]["x"]), int(entry["bounds"]["y"])
        ih, iw = im.shape[:2]
        y1, x1 = min(H, by + ih), min(W, bx + iw)
        if y1 > by and x1 > bx:
            canvas[by:y1, bx:x1] = im[:y1 - by, :x1 - bx]
        return canvas

    ref_R_canvas = load_ref_arm_canvas(arm_R_entry)
    ref_L_canvas = load_ref_arm_canvas(arm_L_entry)
    ref_R_inner_x = measure_ref_arm_inner_x(ref_R_canvas, is_left=False) if ref_R_canvas is not None else None
    ref_L_inner_x = measure_ref_arm_inner_x(ref_L_canvas, is_left=True) if ref_L_canvas is not None else None

    # Build combined torso mask (body_inner | jacket_torso) so accidental hanging jacket panels are trimmed cleanly
    torso_mask = np.zeros((H, W), dtype=bool)
    for t_pid in ("body_inner", "jacket_torso"):
        t_entry = next((p for p in parts if p["id"] == t_pid), None)
        t_canvas = load_ref_arm_canvas(t_entry)
        if t_canvas is not None:
            torso_mask |= (t_canvas[:, :, 3] > 120)
    if not np.any(torso_mask):
        torso_mask = None

    new_entries = {}
    for pid, side_rgba, ref_entry, is_left, ref_inner_x, name, name_zh in [
        ("arm_R_raised", raw_R, arm_R_entry, False, ref_R_inner_x, "Right Raised Waving Arm", "右举手挥舞臂"),
        ("arm_L_raised", raw_L, arm_L_entry, True, ref_L_inner_x, "Left Raised Waving Arm", "左举手挥舞臂"),
    ]:
        if ref_entry is None:
            continue
        pivot = list(ref_entry["pivot"])
        target_px = (pivot[0] * W, pivot[1] * H)
        aligned, (dx, dy), covered = align_raised_arm_to_shoulder(
            side_rgba,
            is_left=is_left,
            target_pivot_px=target_px,
            ref_inner_x=ref_inner_x,
            torso_mask=torso_mask,
            max_shift=24,
        )
        if not has_content(aligned, 200):
            print(f"[RaisedArms] WARNING: {pid} has too few foreground pixels; skipping.")
            continue
        info = crop_and_save(aligned, parts_dir, pid, W, H, pad=10)
        if info is None:
            continue
        print(
            f"[RaisedArms] {pid}: bounds={info['bounds']}, pivot=({target_px[0]:.1f},{target_px[1]:.1f}), "
            f"shift=({dx:+d},{dy:+d}), pivot_covered={covered}"
        )
        new_entries[pid] = {
            "id": pid,
            "name": name,
            "nameZh": name_zh,
            "group": "body",
            "zIndex": 0,
            "pivot": pivot,
            "meshCols": 12,
            "meshRows": 16,
            "src": f"{src_prefix}/{pid}.png",
            "bounds": info["bounds"],
            "visible": True,
            "opacity": 1,
        }

    if not new_entries:
        raise RuntimeError("Failed to extract either arm_R_raised or arm_L_raised from raw image.")

    # Splice arm_R_raised / arm_L_raised right next to arm_R / arm_L (replacing any prior versions idempotently)
    cleaned_parts = [p for p in parts if p["id"] not in ("arm_R_raised", "arm_L_raised")]
    updated_parts = []
    inserted_R = False
    inserted_L = False
    for p in cleaned_parts:
        updated_parts.append(p)
        if p["id"] == "arm_R" and "arm_R_raised" in new_entries:
            updated_parts.append(new_entries["arm_R_raised"])
            inserted_R = True
        elif p["id"] == "arm_L" and "arm_L_raised" in new_entries:
            updated_parts.append(new_entries["arm_L_raised"])
            inserted_L = True
    if "arm_R_raised" in new_entries and not inserted_R:
        updated_parts.insert(0, new_entries["arm_R_raised"])
    if "arm_L_raised" in new_entries and not inserted_L:
        updated_parts.insert(0, new_entries["arm_L_raised"])

    for idx, p in enumerate(updated_parts):
        p["zIndex"] = idx

    manifest["parts"] = updated_parts
    with open(rig_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if verify_out is not None:
        render_raised_arms_verify(model_dir, manifest, verify_out)

    print(f"[RaisedArms] Updated {rig_path} ({len(updated_parts)} total parts)")
    return manifest


def _rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack([y, cb, cr], axis=-1)


def _calibrate_skin_from_face(face_rgba: np.ndarray | None) -> dict:
    """Automatically sample median skin RGB/YCbCr & warmth range from face_base.png (100% character-agnostic)."""
    if face_rgba is not None:
        fg = face_rgba[:, :, 3] > 200
        if int(fg.sum()) < 50:
            fg = face_rgba[:, :, 3] > 100
        if int(fg.sum()) >= 30:
            f_rgb = face_rgba[fg, :3].astype(np.float32)
            f_ycc = _rgb_to_ycbcr(f_rgb)
            skin_rgb = np.median(f_rgb, axis=0)
            skin_ycc = np.median(f_ycc, axis=0)
            f_warm = f_ycc[:, 2] - f_ycc[:, 1]
            warm_p10 = float(np.percentile(f_warm, 10))
            warm_min = max(4.0, warm_p10 - 2.0) if warm_p10 > 5.0 else (warm_p10 - 3.0)
            y_min = min(120.0, float(np.percentile(f_ycc[:, 0], 5)) - 45.0)
            return {
                "skin_rgb": skin_rgb,
                "skin_ycc": skin_ycc,
                "warm_min": warm_min,
                "y_min": y_min,
            }
    # Safe generic fallback if face_base is unavailable
    skin_rgb = np.array([245.0, 224.0, 212.0], dtype=np.float32)
    return {
        "skin_rgb": skin_rgb,
        "skin_ycc": _rgb_to_ycbcr(skin_rgb),
        "warm_min": 6.0,
        "y_min": 100.0,
    }


def _compute_skin_mask(rgba: np.ndarray, skin_stats: dict, relaxed: bool = False) -> np.ndarray:
    fg = rgba[:, :, 3] > 24
    if not np.any(fg):
        return np.zeros(rgba.shape[:2], dtype=bool)
    rgb = rgba[:, :, :3].astype(np.float32)
    ycc = _rgb_to_ycbcr(rgb)
    skin_rgb = skin_stats["skin_rgb"]
    skin_ycc = skin_stats["skin_ycc"]
    d_rgb = np.linalg.norm(rgb - skin_rgb, axis=-1)
    d_chr = np.hypot(ycc[..., 1] - skin_ycc[1], ycc[..., 2] - skin_ycc[2])
    warm = ycc[..., 2] - ycc[..., 1]
    if not relaxed:
        return (
            fg &
            (d_chr < 12.5) &
            (d_rgb < 78.0) &
            (warm >= skin_stats["warm_min"]) &
            (ycc[..., 0] > skin_stats["y_min"])
        )
    return (
        fg &
        (d_chr < 16.5) &
        (d_rgb < 96.0) &
        (warm >= skin_stats["warm_min"] - 2.5) &
        (ycc[..., 0] > skin_stats["y_min"] - 18.0)
    )


def _find_connected_components(mask: np.ndarray, min_area: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 8-connected components as list of (ys, xs) arrays sorted largest-first."""
    ys_all, xs_all = np.where(mask)
    if len(xs_all) == 0:
        return []
    y0, y1 = int(ys_all.min()), int(ys_all.max()) + 1
    x0, x1 = int(xs_all.min()), int(xs_all.max()) + 1
    sub = mask[y0:y1, x0:x1]
    sh, sw = sub.shape
    visited = np.zeros_like(sub, dtype=bool)
    comps = []
    for sy in range(sh):
        for sx in range(sw):
            if sub[sy, sx] and not visited[sy, sx]:
                q = deque([(sy, sx)])
                visited[sy, sx] = True
                cys = []
                cxs = []
                while q:
                    cy, cx = q.popleft()
                    cys.append(cy + y0)
                    cxs.append(cx + x0)
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < sh and 0 <= nx < sw and sub[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                q.append((ny, nx))
                if len(cxs) >= min_area:
                    comps.append((np.array(cys, dtype=np.int32), np.array(cxs, dtype=np.int32)))
    comps.sort(key=lambda c: len(c[0]), reverse=True)
    return comps


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _affine_warp_rgba(
    src_rgba: np.ndarray,
    out_w: int,
    out_h: int,
    src_origin: tuple[float, float],
    dst_origin: tuple[float, float],
    scale: float,
    angle_rad: float,
) -> np.ndarray:
    """
    Premultiplied-alpha bicubic affine warp mapping:
      p_dst = dst_origin + scale * R(angle_rad) @ (p_src - src_origin)
    with R(a) = [[cos a, -sin a], [sin a, cos a]] (matching WebGL rotate2D).
    """
    inv_s = 1.0 / max(scale, 1e-4)
    c = math.cos(-angle_rad)
    s = math.sin(-angle_rad)
    sx0, sy0 = src_origin
    dx0, dy0 = dst_origin
    a = inv_s * c
    b = -inv_s * s
    tx = sx0 - a * dx0 - b * dy0
    d = inv_s * s
    e = inv_s * c
    ty = sy0 - d * dx0 - e * dy0
    coeffs = (a, b, tx, d, e, ty)

    arr = src_rgba.astype(np.float32)
    alpha = arr[:, :, 3:4] / 255.0
    pm = np.zeros_like(arr)
    pm[:, :, :3] = arr[:, :, :3] * alpha
    pm[:, :, 3] = arr[:, :, 3]

    warped = np.zeros((out_h, out_w, 4), dtype=np.float32)
    for ch in range(4):
        ch_im = Image.fromarray(np.clip(np.round(pm[:, :, ch]), 0, 255).astype(np.uint8), "L")
        w_im = ch_im.transform((out_w, out_h), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC)
        warped[:, :, ch] = np.array(w_im, dtype=np.float32)

    out_a = warped[:, :, 3:4] / 255.0
    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    valid = out_a[:, :, 0] > 0.012
    out[valid, :3] = np.clip(np.round(warped[valid, :3] / out_a[valid]), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(warped[:, :, 3]), 0, 255).astype(np.uint8)
    out[~valid, :4] = 0
    return out


def _add_wrist_stem_tab(
    hand_rgba: np.ndarray,
    wrist_pt: tuple[float, float],
    u_axis: tuple[float, float],
    u_perp: tuple[float, float],
    wrist_half_w: float,
    skin_stats: dict,
    cuff_clip_mask: np.ndarray | None = None,
    tab_len: float = 20.0,
) -> np.ndarray:
    """
    Composite a seamless proximal wrist-stem extension tab BEHIND hand_rgba by sampling
    the actual lateral RGB/outline profile of the hand's wrist cross-section and extruding
    it proximally into the sleeve cuff. Guarantees zero step/notch, zero stippled seam,
    and zero gap when rotating +/-25 deg inside the cuff.
    """
    H, W = hand_rgba.shape[:2]
    wx, wy = wrist_pt
    ux, uy = u_axis
    px, py = u_perp

    # Restrict work to a small ROI around wrist_pt
    pad = int(math.ceil(max(tab_len + 14.0, wrist_half_w * 2.2) + 20))
    x0, x1 = max(0, int(math.floor(wx)) - pad), min(W, int(math.ceil(wx)) + pad + 1)
    y0, y1 = max(0, int(math.floor(wy)) - pad), min(H, int(math.ceil(wy)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return hand_rgba

    sub = hand_rgba[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    t_w = (xx - wx) * ux + (yy - wy) * uy
    s_w = (xx - wx) * px + (yy - wy) * py

    opaque = sub[:, :, 3] > 170
    # Find the clean proximal wrist anchor band t_anchor where the hand reaches full wrist width
    t_anchor = 1.0
    s_lo = -wrist_half_w * 0.95
    s_hi = wrist_half_w * 0.95
    min_expected_w = max(10.0, 1.15 * wrist_half_w)
    max_allowed_w = max(2.35 * wrist_half_w, 52.0)

    found_slice = False
    for tc in np.arange(-4.0, 13.0, 1.5):
        sl = opaque & (t_w >= tc) & (t_w <= tc + 3.5) & (np.abs(s_w) <= wrist_half_w * 1.8)
        if int(sl.sum()) >= 14:
            sv = s_w[sl]
            lo_c = float(np.percentile(sv, 2))
            hi_c = float(np.percentile(sv, 98))
            if (hi_c - lo_c) >= min_expected_w * 0.72:
                t_anchor = float(tc)
                s_lo, s_hi = lo_c, hi_c
                found_slice = True
                break

    if not found_slice:
        wrist_zone = opaque & (t_w >= -4.0) & (t_w <= 16.0) & (np.abs(s_w) <= wrist_half_w * 1.6)
        if int(wrist_zone.sum()) >= 12:
            sv = s_w[wrist_zone]
            tv = t_w[wrist_zone]
            t_anchor = float(np.percentile(tv, 15))
            s_lo = float(np.percentile(sv, 2))
            s_hi = float(np.percentile(sv, 98))

    # Clamp width gently so thumb/palm flare never distorts wrist stem
    if (s_hi - s_lo) > max_allowed_w:
        s_c = 0.5 * (s_lo + s_hi)
        s_lo = s_c - 0.5 * max_allowed_w
        s_hi = s_c + 0.5 * max_allowed_w

    s_mid = 0.5 * (s_lo + s_hi)
    tab_hw = max(7.0, 0.5 * (s_hi - s_lo))

    # Sample lateral 1D RGB profile directly from the clean wrist band [t_anchor + 0.5, t_anchor + 6.5]
    # so the side outlines and skin shading gradient continue seamlessly into the cuff!
    sample_band = opaque & (t_w >= t_anchor + 0.5) & (t_w <= t_anchor + 6.5) & (s_w >= s_lo - 1.5) & (s_w <= s_hi + 1.5)
    if int(sample_band.sum()) < 15:
        sample_band = opaque & (t_w >= t_anchor - 1.0) & (t_w <= t_anchor + 12.0) & (s_w >= s_lo - 2.0) & (s_w <= s_hi + 2.0)

    n_bins = max(16, int(round(2.0 * tab_hw)) + 3)
    s_grid = np.linspace(s_lo, s_hi, n_bins, dtype=np.float32)
    prof_rgb = np.full((n_bins, 3), np.nan, dtype=np.float32)

    if int(sample_band.sum()) >= 12:
        sb_s = s_w[sample_band]
        sb_rgb = sub[sample_band, :3].astype(np.float32)
        sb_lum = 0.299 * sb_rgb[:, 0] + 0.587 * sb_rgb[:, 1] + 0.114 * sb_rgb[:, 2]
        bright_sel = sb_lum >= np.percentile(sb_lum, 35)
        fallback_rgb = np.median(sb_rgb[bright_sel], axis=0) if np.any(bright_sel) else np.median(sb_rgb, axis=0)
        bin_step = (s_hi - s_lo) / max(n_bins - 1, 1)
        for bi, sc in enumerate(s_grid):
            sel = np.abs(sb_s - sc) <= max(1.1, bin_step * 0.9)
            if int(sel.sum()) >= 1:
                prof_rgb[bi] = np.median(sb_rgb[sel], axis=0)
        valid_b = ~np.isnan(prof_rgb[:, 0])
        if np.any(valid_b):
            idx_all = np.arange(n_bins)
            for c in range(3):
                prof_rgb[:, c] = np.interp(idx_all, idx_all[valid_b], prof_rgb[valid_b, c])
        else:
            prof_rgb[:] = fallback_rgb
    else:
        prof_rgb[:] = skin_stats["skin_rgb"]

    # Gentle 1-2-1 smoothing on interior bins (preserving crisp outer side outlines!)
    if n_bins >= 5:
        sm = prof_rgb.copy()
        sm[2:-2] = 0.25 * prof_rgb[1:-3] + 0.5 * prof_rgb[2:-2] + 0.25 * prof_rgb[3:-1]
        prof_rgb = sm

    # Taper ONLY deep inside the cuff (more than 10px proximal to t_anchor)
    prox_depth = np.maximum(0.0, (t_anchor - 10.0) - t_w)
    end_taper = np.clip(1.0 - (prox_depth / max(tab_len - 8.0, 6.0)) ** 2 * 0.20, 0.76, 1.0)
    local_hw = tab_hw * end_taper

    # Map pixel lateral coordinate into the sampled wrist profile (accounting for deep proximal taper)
    s_rel = (s_w - s_mid) / np.maximum(end_taper, 0.5)
    u_bin = np.clip((s_rel + tab_hw) / max(2.0 * tab_hw, 1e-4) * (n_bins - 1), 0.0, n_bins - 1.001)
    bi0 = np.floor(u_bin).astype(np.int32)
    bi1 = np.minimum(bi0 + 1, n_bins - 1)
    bf = (u_bin - bi0)[:, :, None]
    sampled_rgb = prof_rgb[bi0] * (1.0 - bf) + prof_rgb[bi1] * bf

    # Smooth alpha envelope: t_w in [t_anchor - tab_len, t_anchor + 5.0]
    a_prox = _smoothstep(t_anchor - tab_len, t_anchor - tab_len + 2.5, t_w)
    a_dist = _smoothstep(t_anchor + 6.0, t_anchor + 1.5, t_w)
    a_lat = _smoothstep(local_hw + 0.9, local_hw - 0.7, np.abs(s_w - s_mid))
    tab_a = a_prox * a_dist * a_lat

    # For resting hand, clip proximal stem strictly inside the original cuff silhouette so rest pose has 0 extra pixels
    if cuff_clip_mask is not None:
        clip_sub = erode_bool(cuff_clip_mask[y0:y1, x0:x1], 1).astype(np.float32)
        clip_soft = np.array(
            Image.fromarray((clip_sub * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=0.8)),
            dtype=np.float32,
        ) / 255.0
        # Apply clip only proximal to t_anchor + 1.0
        prox_blend = _smoothstep(t_anchor + 1.5, t_anchor - 0.5, t_w)
        tab_a = tab_a * (1.0 - prox_blend * (1.0 - clip_soft))

    if not np.any(tab_a > 0.01):
        return hand_rgba

    # Subtle cuff-interior shadow toward the far proximal tip
    shade = 0.90 + 0.10 * np.clip((t_w - (t_anchor - tab_len)) / max(tab_len, 1.0), 0.0, 1.0)
    tab_rgb = sampled_rgb * shade[:, :, None]

    # Porter-Duff composite: existing hand OVER tab (never alters opaque hand pixels!)
    fg_a = sub[:, :, 3:4].astype(np.float32) / 255.0
    fg_rgb = sub[:, :, :3].astype(np.float32)
    bg_a = tab_a[:, :, None]
    out_a = fg_a + bg_a * (1.0 - fg_a)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (fg_rgb * fg_a + tab_rgb * bg_a * (1.0 - fg_a)) / safe_a

    res = hand_rgba.copy()
    valid = out_a[:, :, 0] > 0.015
    sub_out = np.zeros_like(sub)
    sub_out[valid, :3] = np.clip(np.round(out_rgb[valid]), 0, 255).astype(np.uint8)
    sub_out[:, :, 3] = np.clip(np.round(out_a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)
    sub_out[~valid] = 0
    res[y0:y1, x0:x1] = sub_out
    return res


def _extract_open_hand_from_raised(
    raised_rgba: np.ndarray,
    is_left: bool,
    wrist_pt: tuple[float, float],
    forearm_axis_angle: float,
    wrist_half_w: float,
    skin_stats: dict,
    out_w: int,
    out_h: int,
    tuck_px: float = 4.0,
) -> tuple[np.ndarray | None, dict]:
    """
    Extract ONLY the wrist-distal open palm hand from arm_X_raised.png, strip any raised
    cuff-edge residue, align & tuck its wrist base cleanly inside wrist_pt via pure 2D rotation
    (preserving thumb chirality so thumb faces INWARD toward face when waving!), and extrude
    a seamless full-width wrist-stem tab.
    """
    fg = raised_rgba[:, :, 3] > 24
    if int(fg.sum()) < 200:
        return None, {}

    rgb_r = raised_rgba[:, :, :3].astype(np.float32)
    ycc_r = _rgb_to_ycbcr(rgb_r)
    lum_r = ycc_r[:, :, 0]
    gb_r = rgb_r[:, :, 1] - rgb_r[:, :, 2]

    skin_strict = _compute_skin_mask(raised_rgba, skin_stats, relaxed=False)
    # Reject magenta-pink cuff highlights if face skin is warm peachy (G > B)
    face_gb = float(skin_stats["skin_rgb"][1] - skin_stats["skin_rgb"][2])
    if face_gb >= 4.0:
        skin_strict = skin_strict & (gb_r >= -1.0)
    skin_comps = _find_connected_components(skin_strict, min_area=120)
    if not skin_comps:
        skin_relaxed = _compute_skin_mask(raised_rgba, skin_stats, relaxed=True)
        skin_comps = _find_connected_components(skin_relaxed, min_area=120)
    if not skin_comps:
        return None, {}

    # Pick the largest distal (highest-up / lowest-y) substantial skin component
    # (for raised arms, the open palm is always near the top of the sprite)
    best_comp = skin_comps[0]
    if len(skin_comps) > 1:
        cands = [c for c in skin_comps[:3] if len(c[0]) >= len(skin_comps[0][0]) * 0.35]
        best_comp = min(cands, key=lambda c: float(c[0].mean())) if cands else skin_comps[0]

    hand_core = np.zeros(raised_rgba.shape[:2], dtype=bool)
    hand_core[best_comp[0], best_comp[1]] = True

    # Separate the thick cuff/sleeve body by eroding non-hand foreground by 2px so thin 1-3px
    # dark finger outlines detach cleanly from the cuff!
    non_hand = fg & (~hand_core)
    cuff_eroded = erode_bool(non_hand, 2)
    cuff_comps = _find_connected_components(cuff_eroded, min_area=60)
    cuff_mask = np.zeros(raised_rgba.shape[:2], dtype=bool)
    if cuff_comps:
        cuff_core = np.zeros(raised_rgba.shape[:2], dtype=bool)
        # Keep all substantial sleeve/cuff components (handles lace/cuff split into multiple sub-regions)
        max_ca = len(cuff_comps[0][0])
        for cys, cxs in cuff_comps:
            if len(cys) >= max(80, int(max_ca * 0.05)):
                cuff_core[cys, cxs] = True
        cuff_mask = dilate_bool(cuff_core, 2) & fg

    # Strip cuff-contact residue (dark cuff outline, pink/white lace fringe) within 2px of cuff_mask
    # while preserving 100% of dark finger outlines & palm shadows away from the cuff!
    cuff_rim = dilate_bool(cuff_mask, 2)
    skin_relaxed = _compute_skin_mask(raised_rgba, skin_stats, relaxed=True)
    if face_gb >= 4.0:
        skin_relaxed = skin_relaxed & (gb_r >= -1.0)
    rim_clean_skin = cuff_rim & (~cuff_mask) & skin_relaxed & (lum_r > 145.0)
    cand_hand = (
        (fg & (~cuff_rim) & dilate_bool(hand_core, 5)) |
        (hand_core & (~cuff_rim)) |
        rim_clean_skin
    )
    h_comps = _find_connected_components(cand_hand, min_area=100)
    if not h_comps:
        return None, {}
    hand_mask = np.zeros(raised_rgba.shape[:2], dtype=bool)
    hand_mask[h_comps[0][0], h_comps[0][1]] = True

    # Keep 1px anti-aliased outer fringe ONLY away from the cuff cut!
    aa_mask = hand_mask | (dilate_bool(hand_mask, 1) & (raised_rgba[:, :, 3] > 6) & (~cuff_rim))
    hand_crop = mask_region(raised_rgba, aa_mask)

    # Detect exact clean wrist base W_open where trimmed hand_mask meets cuff_rim
    wrist_contact = hand_mask & dilate_bool(cuff_mask, 5)
    if int(wrist_contact.sum()) >= 8:
        wys, wxs = np.where(wrist_contact)
        w_open_x, w_open_y = float(np.mean(wxs)), float(np.mean(wys))
    else:
        # Fallback: bottom 12% of hand_mask
        hys_all, hxs_all = np.where(hand_mask)
        y_cut = float(np.percentile(hys_all, 88))
        bot = hys_all >= y_cut
        w_open_x, w_open_y = float(np.mean(hxs_all[bot])), float(np.mean(hys_all[bot]))
        wys, wxs = hys_all[bot], hxs_all[bot]

    hys, hxs = np.where(hand_mask)
    dists = np.hypot(hxs - w_open_x, hys - w_open_y)
    L_open = float(np.percentile(dists, 99.5))
    if L_open < 20.0:
        return None, {}

    # Pointing axis from wrist base to distal finger cluster (top 15% furthest pixels -> aligns with middle fingers!)
    far_sel = dists >= np.percentile(dists, 85)
    fx_open = float(np.mean(hxs[far_sel]))
    fy_open = float(np.mean(hys[far_sel]))
    ang_open = math.atan2(fy_open - w_open_y, fx_open - w_open_x)

    # Measure wrist base width w_open & center cleanly perpendicular to ang_open
    u_ox, u_oy = math.cos(ang_open), math.sin(ang_open)
    p_ox, p_oy = -u_oy, u_ox
    t_all = (hxs - w_open_x) * u_ox + (hys - w_open_y) * u_oy
    s_all = (hxs - w_open_x) * p_ox + (hys - w_open_y) * p_oy
    # Sample clean proximal wrist band t in [0, 8] to re-center w_open laterally
    w_band = (t_all >= -2.0) & (t_all <= 8.0)
    if int(w_band.sum()) >= 10:
        sb = s_all[w_band]
        s_shift = 0.5 * (float(np.percentile(sb, 4)) + float(np.percentile(sb, 96)))
        w_open_x += p_ox * s_shift
        w_open_y += p_oy * s_shift
        w_open = float(np.percentile(sb, 96) - np.percentile(sb, 4))
    else:
        ws = (wxs - w_open_x) * p_ox + (wys - w_open_y) * p_oy
        w_open = float(np.percentile(ws, 95) - np.percentile(ws, 5)) if len(ws) >= 4 else (2.0 * wrist_half_w)

    # Check thumb chirality in raised pose (mid-palm band d in [0.35, 0.72]*L_open):
    # Thumb sticks out laterally on the INWARD side toward face:
    #   R (viewer's left, is_left=False): inward = +x -> +perp (since hand points UP, -uy > 0)
    #   L (viewer's right, is_left=True): inward = -x -> -perp (since hand points UP, -uy > 0)
    mid_band = (dists >= 0.35 * L_open) & (dists <= 0.72 * L_open)
    s_mid = (hxs[mid_band] - w_open_x) * p_ox + (hys[mid_band] - w_open_y) * p_oy
    s_pos_max = float(np.percentile(s_mid, 98)) if len(s_mid) > 10 else 0.0
    s_neg_min = float(np.percentile(s_mid, 2)) if len(s_mid) > 10 else 0.0
    thumb_inward = (s_pos_max > abs(s_neg_min)) if not is_left else (abs(s_neg_min) > s_pos_max)

    # Scale gently to match resting wrist width (clamped to [0.95, 1.05] to preserve true anatomical hand size)
    target_w = 2.0 * wrist_half_w
    scale = float(np.clip(target_w / max(w_open, 10.0), 0.95, 1.05))
    delta_rad = forearm_axis_angle - ang_open

    u_ax = (math.cos(forearm_axis_angle), math.sin(forearm_axis_angle))
    u_pp = (-u_ax[1], u_ax[0])
    # Tuck the trimmed wrist base slightly proximally inside the resting sleeve cuff so
    # zero cuff-lip gap or cut transition is ever exposed (even for curved or scalloped cuffs!)
    dst_wrist = (wrist_pt[0] - u_ax[0] * tuck_px, wrist_pt[1] - u_ax[1] * tuck_px)

    warped = _affine_warp_rgba(
        hand_crop,
        out_w=out_w,
        out_h=out_h,
        src_origin=(w_open_x, w_open_y),
        dst_origin=dst_wrist,
        scale=scale,
        angle_rad=delta_rad,
    )

    eff_hw = max(wrist_half_w, 0.5 * w_open * scale)
    warped = _add_wrist_stem_tab(
        warped, dst_wrist, u_ax, u_pp, eff_hw, skin_stats, cuff_clip_mask=None, tab_len=22.0
    )

    meta = {
        "w_open": round(w_open, 2),
        "L_open": round(L_open, 2),
        "ang_open_deg": round(math.degrees(ang_open), 2),
        "scale": round(scale, 3),
        "delta_deg": round(math.degrees(delta_rad), 2),
        "tuck_px": round(float(tuck_px), 1),
        "thumb_inward_verified": bool(thumb_inward),
    }
    return warped, meta


def _split_single_arm_canvas(
    arm_rgba: np.ndarray,
    raised_rgba: np.ndarray | None,
    shoulder_px: tuple[float, float],
    is_left: bool,
    skin_stats: dict,
    min_elbow_ratio: float | None = None,
) -> dict:
    """
    Universal character-agnostic 3-segment arm splitter on a full W x H canvas:
    Splits arm_rgba into arm_upper + arm_forearm + hand (+ optional hand_open from raised_rgba).
    """
    H, W = arm_rgba.shape[:2]
    sx, sy = shoulder_px
    fg = arm_rgba[:, :, 3] > 24
    ys_fg, xs_fg = np.where(fg)
    if len(xs_fg) < 100:
        raise RuntimeError("Arm sprite has too few foreground pixels to split.")

    # 1. Distal fingertip F & primary arm axis
    gx = xs_fg.astype(np.float32)
    gy = ys_fg.astype(np.float32)
    dists = np.hypot(gx - sx, gy - sy)
    fi = int(np.argmax(dists))
    fx, fy, L = float(gx[fi]), float(gy[fi]), float(dists[fi])
    ux, uy = (fx - sx) / L, (fy - sy) / L
    px, py = -uy, ux

    t_fg = (gx - sx) * ux + (gy - sy) * uy
    s_fg = (gx - sx) * px + (gy - sy) * py

    skin_strict_map = _compute_skin_mask(arm_rgba, skin_stats, relaxed=False)
    skin_fg = skin_strict_map[ys_fg, xs_fg]

    # 2. Sample cross-sections along t in [0, L] at 2px step, tracking main sleeve cylinder
    t_grid = np.arange(0.0, L + 1.0, 2.0, dtype=np.float32)
    n_t = len(t_grid)
    s_center = np.full(n_t, np.nan, dtype=np.float32)
    s_min_arr = np.full(n_t, np.nan, dtype=np.float32)
    s_max_arr = np.full(n_t, np.nan, dtype=np.float32)
    half_width = np.full(n_t, np.nan, dtype=np.float32)
    n_runs_arr = np.zeros(n_t, dtype=np.int32)
    skin_frac = np.zeros(n_t, dtype=np.float32)

    prev_sc = None
    for i, tc in enumerate(t_grid):
        sel = np.abs(t_fg - tc) <= 2.5
        if int(sel.sum()) < 6:
            continue
        sv = s_fg[sel]
        skv = skin_fg[sel]
        order = np.argsort(sv)
        sv = sv[order]
        skv = skv[order]
        gaps = np.where(np.diff(sv) > 4.5)[0]
        starts = np.r_[0, gaps + 1]
        ends = np.r_[gaps + 1, len(sv)]

        # Collect meaningful runs (>= 8 pixels)
        runs = []
        for a, b in zip(starts, ends):
            cnt = int(b - a)
            if cnt >= 8:
                r_sv = sv[a:b]
                runs.append((cnt, float(np.median(r_sv)), float(r_sv[0]), float(r_sv[-1]), float(skv[a:b].mean())))
        if not runs:
            runs = [(len(sv), float(np.median(sv)), float(sv[0]), float(sv[-1]), float(skv.mean()))]

        n_runs_arr[i] = len(runs)
        if prev_sc is None:
            chosen = max(runs, key=lambda r: r[0])
        else:
            max_cnt = max(r[0] for r in runs)
            major_runs = [r for r in runs if r[0] >= max_cnt * 0.45]
            chosen = min(major_runs, key=lambda r: abs(r[1] - prev_sc))

        prev_sc = chosen[1]
        s_center[i] = chosen[1]
        s_min_arr[i] = chosen[2]
        s_max_arr[i] = chosen[3]
        half_width[i] = 0.5 * (chosen[3] - chosen[2])
        skin_frac[i] = chosen[4]

    # Interpolate any missing slices cleanly
    valid_idx = np.where(~np.isnan(s_center))[0]
    s_center = np.interp(np.arange(n_t), valid_idx, s_center[valid_idx])
    s_min_arr = np.interp(np.arange(n_t), valid_idx, s_min_arr[valid_idx])
    s_max_arr = np.interp(np.arange(n_t), valid_idx, s_max_arr[valid_idx])
    half_width = np.interp(np.arange(n_t), valid_idx, half_width[valid_idx])

    # 3. Universal Wrist Detection (t_wrist in [0.68L, 0.88L])
    i_lo = int(np.searchsorted(t_grid, 0.68 * L))
    i_hi = min(n_t - 3, int(np.searchsorted(t_grid, 0.88 * L)))
    i_pre_lo = int(np.searchsorted(t_grid, 0.58 * L))

    t_wrist = None
    is_cuffed = False
    for i in range(max(i_lo, 3), i_hi):
        pre_window = skin_frac[max(i_pre_lo, i - 10):max(i_pre_lo + 1, i - 2)]
        pre_low = (len(pre_window) > 0) and (float(np.median(pre_window)) < 0.22)
        if pre_low and skin_frac[i] >= 0.45 and skin_frac[i + 1] >= 0.45 and skin_frac[i + 2] >= 0.42:
            w_hi = min(i_hi, i + 3)
            best_i = i
            for j in range(i, w_hi):
                if skin_frac[j] >= 0.48 and half_width[j] < half_width[best_i] - 1.5:
                    best_i = j
            t_wrist = float(t_grid[best_i])
            is_cuffed = True
            break

    if t_wrist is None:
        f_lo = int(np.searchsorted(t_grid, 0.72 * L))
        f_hi = min(n_t - 1, int(np.searchsorted(t_grid, 0.86 * L)))
        best_i = f_lo + int(np.argmin(half_width[f_lo:f_hi + 1]))
        t_wrist = float(t_grid[best_i])
        is_cuffed = False

    # Compute exact anatomical wrist center W_pt & wrist_half_w
    if is_cuffed:
        w_sel = (t_fg >= t_wrist - 1.0) & (t_fg <= t_wrist + 12.0) & skin_fg
        if int(w_sel.sum()) >= 12:
            s_w_vals = s_fg[w_sel]
            s_wrist = float(np.median(s_w_vals))
            wrist_half_w = float(0.5 * (np.percentile(s_w_vals, 96) - np.percentile(s_w_vals, 4)))
        else:
            iw = int(np.clip(round(t_wrist / 2.0), 0, n_t - 1))
            s_wrist = float(s_center[iw])
            wrist_half_w = float(half_width[iw])
    else:
        iw = int(np.clip(round(t_wrist / 2.0), 0, n_t - 1))
        s_wrist = float(s_center[iw])
        wrist_half_w = float(half_width[iw])

    wrist_half_w = float(np.clip(wrist_half_w, 10.0, 0.14 * t_wrist))
    W_pt = (sx + ux * t_wrist + px * s_wrist, sy + uy * t_wrist + py * s_wrist)

    # 4. Universal Elbow Detection (t_elbow, E_pt, R_elbow)
    t_elbow = 0.515 * t_wrist
    e_scan_lo = int(np.searchsorted(t_grid, 0.48 * t_wrist))
    e_scan_hi = min(n_t - 3, int(np.searchsorted(t_grid, 0.62 * t_wrist)))
    t_detach = None
    for i in range(e_scan_lo, e_scan_hi):
        if n_runs_arr[i] >= 2 and n_runs_arr[i + 1] >= 2 and n_runs_arr[i + 2] >= 2:
            t_detach = float(t_grid[i])
            break

    if t_detach is not None:
        t_elbow = float(np.clip(t_detach, 0.515 * t_wrist, 0.595 * t_wrist))
    else:
        c_lo = int(np.searchsorted(t_grid, 0.48 * t_wrist))
        c_hi = min(n_t - 1, int(np.searchsorted(t_grid, 0.53 * t_wrist)))
        if c_hi > c_lo:
            local_hw = half_width[c_lo:c_hi + 1]
            min_idx = c_lo + int(np.argmin(local_hw))
            if local_hw.max() - local_hw.min() >= 1.5:
                t_elbow = float(t_grid[min_idx])

    if min_elbow_ratio is not None:
        t_elbow = max(t_elbow, float(min_elbow_ratio) * t_wrist)

    # Measure sleeve centerline & half-width strictly from the clean main sleeve cylinder
    # (if a detached strap starts at t_detach, sample immediately distal where runs>=2 so strap is excluded!)
    if t_detach is not None:
        e_win = (t_grid >= t_detach + 2.0) & (t_grid <= t_detach + 16.0) & (n_runs_arr >= 2)
        if not np.any(e_win):
            e_win = np.abs(t_grid - t_elbow) <= 6.0
    else:
        e_win = np.abs(t_grid - t_elbow) <= 6.0

    s_elbow = float(np.median(s_center[e_win])) if np.any(e_win) else float(s_center[int(round(t_elbow / 2.0))])
    hw_elbow = float(np.median(half_width[e_win])) if np.any(e_win) else float(half_width[int(round(t_elbow / 2.0))])
    s_main_lo = float(np.median(s_min_arr[e_win])) if np.any(e_win) else (s_elbow - hw_elbow)
    s_main_hi = float(np.median(s_max_arr[e_win])) if np.any(e_win) else (s_elbow + hw_elbow)
    R_elbow = float(np.clip(hw_elbow, 0.12 * t_wrist, 0.30 * t_wrist))
    E_pt = (sx + ux * t_elbow + px * s_elbow, sy + uy * t_elbow + py * s_elbow)

    # Local segment axes
    dux, duy = E_pt[0] - sx, E_pt[1] - sy
    upper_axis_angle = math.atan2(duy, dux)
    dfx, dfy = W_pt[0] - E_pt[0], W_pt[1] - E_pt[1]
    L_forearm = math.hypot(dfx, dfy)
    u_ex, u_ey = dfx / max(L_forearm, 1e-4), dfy / max(L_forearm, 1e-4)
    p_ex, p_ey = -u_ey, u_ex
    forearm_axis_angle = math.atan2(u_ey, u_ex)

    # 5. Pixel-exact Elbow-frame Coordinates
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx_e = xx - E_pt[0]
    dy_e = yy - E_pt[1]
    d_E = np.hypot(dx_e, dy_e)
    t_E = dx_e * u_ex + dy_e * u_ey
    s_E = dx_e * p_ex + dy_e * p_ey
    s_orig_map = (xx - sx) * px + (yy - sy) * py

    # 5a. Detect detached upper-arm dangling straps/protrusions below elbow (t_E > 0)
    upper_strap_mask = np.zeros((H, W), dtype=bool)
    below_elbow_fg = fg & (t_E > 0.0) & (t_E < L_forearm - 8.0)
    below_comps = _find_connected_components(below_elbow_fg, min_area=40)
    strap_side_sign = 0.0
    if len(below_comps) > 1:
        main_c = np.zeros((H, W), dtype=bool)
        main_c[below_comps[0][0], below_comps[0][1]] = True
        main_core = erode_bool(main_c, 1)
        for cys, cxs in below_comps[1:]:
            c_ts = t_E[cys, cxs]
            if float(c_ts.min()) <= 24.0 and float(c_ts.max()) < L_forearm - 12.0:
                upper_strap_mask[cys, cxs] = True
        if np.any(upper_strap_mask):
            strap_side_sign = 1.0 if float(np.median(s_E[upper_strap_mask])) >= 0.0 else -1.0
            upper_strap_mask |= dilate_bool(upper_strap_mask, 1) & (arm_rgba[:, :, 3] > 6) & (t_E > 0.0) & (~main_core)

    # 5b. Separate wrist cuff vs hand_X (keeps entire diagonal cuff / white lace / crisp cuff
    #     bottom outline on arm_forearm while capturing 100% of shaded wrist skin on hand_X
    #     via self-calibrated bright distal hand palette!)
    cuff_tuck_px = 4.0
    if is_cuffed:
        rgb_f = arm_rgba[:, :, :3].astype(np.float32)
        ycc_map = _rgb_to_ycbcr(rgb_f)
        lum = ycc_map[:, :, 0]
        warm_map = ycc_map[:, :, 2] - ycc_map[:, :, 1]
        gb_diff = rgb_f[:, :, 1] - rgb_f[:, :, 2]

        # Calibrate hand skin strictly from bright distal hand/palm pixels (lum > 150, excluding dark outlines!)
        hand_samp = fg & (t_E >= L_forearm + 12.0) & (lum > 150.0)
        if int(hand_samp.sum()) >= 30:
            h_ycc = ycc_map[hand_samp]
            h_gb = gb_diff[hand_samp]
            h_warm = warm_map[hand_samp]
            hand_cb_hi = min(126.0, float(np.percentile(h_ycc[:, 1], 96)) + 2.0)
            hand_cr_lo = max(130.0, float(np.percentile(h_ycc[:, 2], 4)) - 2.0)
            hand_gb_lo = float(np.clip(float(np.percentile(h_gb, 5)) - 2.0, -3.0, 2.5))
            hand_warm_lo = max(6.0, float(np.percentile(h_warm, 5)) - 3.5)
        else:
            hand_cb_hi = min(126.0, float(skin_stats["skin_ycc"][1]) + 6.0)
            hand_cr_lo = max(130.0, float(skin_stats["skin_ycc"][2]) - 4.0)
            hand_gb_lo = -2.0
            hand_warm_lo = max(6.0, float(skin_stats["warm_min"]) - 2.0)

        # Warm shaded skin in wrist-to-hand zone (extends up to L_forearm - 26px to release skin
        # inside scalloped/diagonal lace cuffs while strictly rejecting pink cuffs, white lace, and dark outlines!)
        shaded_hand_skin = (
            fg &
            (t_E >= L_forearm - 26.0) &
            (lum > 125.0) &
            (ycc_map[:, :, 1] <= hand_cb_hi) &
            (ycc_map[:, :, 2] >= hand_cr_lo) &
            (warm_map >= hand_warm_lo) &
            (gb_diff >= hand_gb_lo)
        )
        # Filter skin_strict_map near the cuff boundary by the same warm/G-B guard so pink cuff highlights never leak!
        strict_filtered = skin_strict_map & (
            (t_E > L_forearm + 8.0) |
            ((lum > 130.0) & (gb_diff >= hand_gb_lo) & (warm_map >= hand_warm_lo))
        )
        hand_skin_cands = (strict_filtered | shaded_hand_skin) & (t_E >= L_forearm - 26.0)
        hs_comps = _find_connected_components(hand_skin_cands, min_area=60)
        hand_seed = np.zeros((H, W), dtype=bool)
        if hs_comps:
            # Choose the main component connected to the distal hand (t_E.max() >= L_forearm + 12)
            distal_comps = [c for c in hs_comps if float(t_E[c[0], c[1]].max()) >= L_forearm + 12.0]
            chosen_hs = distal_comps[0] if distal_comps else hs_comps[0]
            hand_seed[chosen_hs[0], chosen_hs[1]] = True
        else:
            hand_seed = fg & (t_E >= L_forearm)

        # Build cuff_core from non-hand foreground WITHOUT blocking the cuff's own bottom dark outline!
        # Eroding by 1px naturally breaks thin 1-2px dark finger/hand side outlines while keeping the solid cuff intact.
        non_hand_upper = fg & (t_E <= L_forearm + 22.0) & (~hand_seed) & (~upper_strap_mask)
        non_hand_eroded = erode_bool(non_hand_upper, 1)
        nh_comps = _find_connected_components(non_hand_eroded, min_area=30)
        cuff_core = np.zeros((H, W), dtype=bool)
        for cys, cxs in nh_comps:
            if float(t_E[cys, cxs].min()) < L_forearm - 12.0:
                cuff_core[cys, cxs] = True
        # Expand back 2px (strictly excluding hand_seed!) to retain 100% of crisp cuff bottom outline & delicate lace tips
        cuff_mask = (
            (cuff_core | (dilate_bool(cuff_core, 2) & fg & (~hand_seed) & (t_E <= L_forearm + 22.0))) &
            (~upper_strap_mask)
        )
        cuff_mask &= ~hand_seed

        # Hand = foreground distal to cuff (excluding cuff_mask), keep largest component + 1px AA fringe
        hand_cand = (fg & (~cuff_mask) & (t_E >= L_forearm - 28.0)) | hand_seed
        h_comps = _find_connected_components(hand_cand, min_area=60)
        hand_orig_mask = np.zeros((H, W), dtype=bool)
        if h_comps:
            hand_orig_mask[h_comps[0][0], h_comps[0][1]] = True
            hand_orig_mask |= dilate_bool(hand_orig_mask, 1) & (arm_rgba[:, :, 3] > 6) & (~cuff_mask)
        else:
            hand_orig_mask = fg & (t_E >= L_forearm - 1.0)

        forearm_distal_mask = (
            (t_E >= 0.0) &
            (~upper_strap_mask) &
            (cuff_mask | ((t_E <= L_forearm - 26.0) & (~hand_seed)))
        )
        forearm_wrist_feather = np.ones((H, W), dtype=np.float32)

        # Re-calibrate anatomical wrist pivot W_pt, wrist_half_w, and cuff tuck depth from the
        # true segmented hand_orig_mask & cuff_mask (captures full width including lace-shaded skin!)
        wrist_seam = hand_orig_mask & dilate_bool(cuff_mask, 4)
        if int(wrist_seam.sum()) >= 10:
            ws_t = t_E[wrist_seam]
            ws_s = s_E[wrist_seam]
            t_seam_med = float(np.median(ws_t))
            # Measure full wrist width in a clean band just distal to the seam median
            w_band = hand_orig_mask & (t_E >= t_seam_med) & (t_E <= t_seam_med + 12.0)
            if int(w_band.sum()) >= 20:
                wb_s = s_E[w_band]
                s_seam_mid = 0.5 * (float(np.percentile(wb_s, 4)) + float(np.percentile(wb_s, 96)))
                true_hw = 0.5 * (float(np.percentile(wb_s, 96)) - float(np.percentile(wb_s, 4)))
            else:
                s_seam_mid = 0.5 * (float(np.percentile(ws_s, 5)) + float(np.percentile(ws_s, 95)))
                true_hw = 0.5 * (float(np.percentile(ws_s, 95)) - float(np.percentile(ws_s, 5)))
            wrist_half_w = float(np.clip(true_hw, 12.0, 0.14 * t_wrist))
            W_pt = (
                E_pt[0] + u_ex * t_seam_med + p_ex * s_seam_mid,
                E_pt[1] + u_ey * t_seam_med + p_ey * s_seam_mid,
            )
            dfx, dfy = W_pt[0] - E_pt[0], W_pt[1] - E_pt[1]
            L_forearm = math.hypot(dfx, dfy)
            u_ex, u_ey = dfx / max(L_forearm, 1e-4), dfy / max(L_forearm, 1e-4)
            p_ex, p_ey = -u_ey, u_ex
            forearm_axis_angle = math.atan2(u_ey, u_ex)
            # Cuff concavity / slant depth -> tuck open hand smoothly behind cuff edge
            seam_spread = float(np.percentile(ws_t, 92) - np.percentile(ws_t, 8))
            cuff_tuck_px = float(np.clip(3.5 + 0.35 * seam_spread, 4.0, 7.5))
    else:
        hand_orig_mask = (arm_rgba[:, :, 3] > 6) & (t_E >= L_forearm - 2.0)
        forearm_distal_mask = (t_E >= 0.0) & (t_E <= L_forearm + 2.0) & (~upper_strap_mask)
        forearm_wrist_feather = np.where(
            t_E > L_forearm - 2.0,
            _smoothstep(L_forearm + 2.0, L_forearm - 2.0, t_E),
            1.0,
        ).astype(np.float32)

    orig_a = arm_rgba[:, :, 3].astype(np.float32)

    # 5c. Build arm_X_upper (t_E <= 0 + upper_strap_mask + tangent circular cap on t_E > 0)
    upper_w = np.zeros((H, W), dtype=np.float32)
    upper_w[t_E <= 0.0] = 1.0
    upper_w[upper_strap_mask] = 1.0
    cap_zone = (t_E > 0.0) & (~upper_strap_mask) & (~hand_orig_mask) & (d_E <= R_elbow * 1.02)
    cap_w = _smoothstep(R_elbow * 1.02, R_elbow * 0.86, d_E)
    upper_w[cap_zone] = np.maximum(upper_w[cap_zone], cap_w[cap_zone])

    arm_upper = arm_rgba.copy()
    arm_upper[:, :, 3] = np.clip(np.round(orig_a * upper_w), 0, 255).astype(np.uint8)
    arm_upper[arm_upper[:, :, 3] < 4] = 0

    # 5d. Build arm_X_forearm (forearm_distal_mask + smooth C1-continuous feathered elbow dome on t_E < 0)
    # Keep dome depth compact (<=28px) and clipped strictly to the main sleeve cylinder so upper-arm
    # pockets/straps never ghost onto the rotating forearm!
    dome_r_s = R_elbow * 0.98
    dome_r_t = min(R_elbow * 0.56, 28.0)
    r_norm = np.hypot(t_E / max(dome_r_t, 8.0), s_E / max(dome_r_s, 8.0))

    forearm_w = np.zeros((H, W), dtype=np.float32)
    forearm_w[forearm_distal_mask] = forearm_wrist_feather[forearm_distal_mask]

    in_main_cyl = (s_orig_map >= s_main_lo - 2.0) & (s_orig_map <= s_main_hi + 2.0)
    dome_zone = (t_E < 0.0) & (~upper_strap_mask) & (r_norm <= 1.0) & (np.abs(s_E) <= R_elbow * 1.02) & in_main_cyl
    if strap_side_sign != 0.0:
        # On the outer strap side above t_E = 0, exclude any pixel protruding past the sleeve edge
        dome_zone &= (s_E * strap_side_sign) <= (R_elbow * 0.88)

    arc_px = (1.0 - r_norm) * dome_r_t
    w_arc = _smoothstep(0.0, min(14.0, dome_r_t * 0.55), arc_px)
    t_prox = _smoothstep(0.0, 5.0, -t_E)
    w_dome = 1.0 - t_prox * (1.0 - w_arc)
    forearm_w[dome_zone] = np.maximum(forearm_w[dome_zone], w_dome[dome_zone])

    arm_forearm = arm_rgba.copy()
    arm_forearm[:, :, 3] = np.clip(np.round(orig_a * forearm_w), 0, 255).astype(np.uint8)
    arm_forearm[arm_forearm[:, :, 3] < 4] = 0

    # 5e. Build hand_X (original relaxed hand + seamless proximal wrist-stem tab clipped inside cuff)
    hand_orig = mask_region(arm_rgba, hand_orig_mask)
    hand_orig = _add_wrist_stem_tab(
        hand_orig,
        W_pt,
        (u_ex, u_ey),
        (p_ex, p_ey),
        wrist_half_w,
        skin_stats,
        cuff_clip_mask=fg,
        tab_len=20.0,
    )

    # 5f. Optional hand_X_open extracted from raised_rgba
    hand_open = None
    open_meta = {}
    if raised_rgba is not None and has_content(raised_rgba, 200):
        hand_open, open_meta = _extract_open_hand_from_raised(
            raised_rgba=raised_rgba,
            is_left=is_left,
            wrist_pt=W_pt,
            forearm_axis_angle=forearm_axis_angle,
            wrist_half_w=wrist_half_w,
            skin_stats=skin_stats,
            out_w=W,
            out_h=H,
            tuck_px=cuff_tuck_px,
        )

    joint_meta = {
        "shoulder": [float(sx) / float(W), float(sy) / float(H)],
        "elbow": [float(E_pt[0]) / float(W), float(E_pt[1]) / float(H)],
        "wrist": [float(W_pt[0]) / float(W), float(W_pt[1]) / float(H)],
        "upperAxisAngle": float(upper_axis_angle),
        "forearmAxisAngle": float(forearm_axis_angle),
        "elbowRadiusPx": round(float(R_elbow), 2),
        "wristWidthPx": round(float(2.0 * wrist_half_w), 2),
    }
    diagnostics = {
        "L": round(L, 1),
        "t_elbow": round(t_elbow, 1),
        "t_wrist": round(t_wrist, 1),
        "elbow_ratio": round(t_elbow / max(t_wrist, 1.0), 4),
        "is_cuffed": is_cuffed,
        "has_upper_strap": bool(np.any(upper_strap_mask)),
        "strap_px": int(upper_strap_mask.sum()),
        "E_px": (round(E_pt[0], 1), round(E_pt[1], 1)),
        "W_px": (round(W_pt[0], 1), round(W_pt[1], 1)),
        "open_hand": open_meta,
    }

    return {
        "upper": arm_upper,
        "forearm": arm_forearm,
        "hand": hand_orig,
        "hand_open": hand_open,
        "joint": joint_meta,
        "diagnostics": diagnostics,
    }


def _rot2d(x: float, y: float, px: float, py: float, rad: float) -> tuple[float, float]:
    dx, dy = x - px, y - py
    c, s = math.cos(rad), math.sin(rad)
    return px + dx * c - dy * s, py + dx * s + dy * c


def _load_part_canvas(parts_dir: Path, pid: str, bounds: dict, W: int, H: int) -> np.ndarray | None:
    p_file = parts_dir / f"{pid}.png"
    if not p_file.exists():
        return None
    canvas = np.zeros((H, W, 4), dtype=np.uint8)
    im = np.array(Image.open(p_file).convert("RGBA"))
    bx, by = int(bounds["x"]), int(bounds["y"])
    ih, iw = im.shape[:2]
    y1, x1 = min(H, by + ih), min(W, bx + iw)
    if y1 > by and x1 > bx:
        canvas[by:y1, bx:x1] = im[:y1 - by, :x1 - bx]
    return canvas


def render_arm_joints_verify(model_dir: Path, manifest: dict, verify_out: Path):
    """
    Render a 4-panel verification strip for 3-segment articulated arms:
      Panel 1: Reconstructed Rest Pose (0 deg shoulder, 0 deg elbow) vs Original arm_R/arm_L diff metrics
      Panel 2: Mid-Raise (+25 deg shoulder, +50 deg elbow, hand_R/L starting wrist twist)
      Panel 3: Wave Peak (+38 deg shoulder, +102 deg elbow, hand_R_open/hand_L_open palm forward)
      Panel 4: Separated Exploded Parts (arm_R_upper, arm_R_forearm, hand_R, hand_R_open) with S/E/W dots
    """
    W, H = int(manifest["canvasWidth"]), int(manifest["canvasHeight"])
    parts_dir = model_dir / "parts"
    parts = sorted(manifest["parts"], key=lambda p: p["zIndex"])
    p_by_id = {p["id"]: p for p in parts}
    arm_joints = manifest.get("armJoints", {})

    skip_common = {
        "eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
    }
    arm_ids = {
        "arm_R_upper", "arm_R_forearm", "hand_R", "hand_R_open",
        "arm_L_upper", "arm_L_forearm", "hand_L", "hand_L_open",
    }

    # Pre-load full-canvas RGBA arrays for all arm parts
    arm_canvases = {}
    for pid in arm_ids:
        if pid in p_by_id:
            arr = _load_part_canvas(parts_dir, pid, p_by_id[pid]["bounds"], W, H)
            if arr is not None:
                arm_canvases[pid] = arr

    def render_fk_pose(sh_deg: float, elb_deg: float, wrist_deg: float, use_open_hand: bool) -> Image.Image:
        canvas = Image.new("RGBA", (W, H), (22, 26, 38, 255))
        # Render non-arm layers in zIndex order, substituting FK-transformed arm segments at their z-positions
        for p in parts:
            pid = p["id"]
            if pid in skip_common:
                continue
            if pid in arm_ids:
                side = "R" if "_R" in pid else "L"
                if side not in arm_joints:
                    continue
                is_open = pid.endswith("_open")
                is_relaxed_hand = pid in ("hand_R", "hand_L")
                has_open = f"hand_{side}_open" in arm_canvases
                if is_open and not use_open_hand:
                    continue
                if is_relaxed_hand and use_open_hand and has_open:
                    continue
                src = arm_canvases.get(pid)
                if src is None:
                    continue

                j = arm_joints[side]
                sgn = -1.0 if side == "L" else 1.0
                th_sh = math.radians(sh_deg * sgn)
                th_elb = math.radians(elb_deg * sgn)
                th_wr = math.radians(wrist_deg * sgn)

                S = (j["shoulder"][0] * W, j["shoulder"][1] * H)
                E = (j["elbow"][0] * W, j["elbow"][1] * H)
                Wpt = (j["wrist"][0] * W, j["wrist"][1] * H)
                E_live = _rot2d(E[0], E[1], S[0], S[1], th_sh)
                W_rel = _rot2d(Wpt[0] - E[0], Wpt[1] - E[1], 0.0, 0.0, th_sh + th_elb)
                W_live = (E_live[0] + W_rel[0], E_live[1] + W_rel[1])

                if pid.endswith("_upper"):
                    warped = _affine_warp_rgba(src, W, H, S, S, 1.0, th_sh) if abs(th_sh) > 1e-5 else src
                elif pid.endswith("_forearm"):
                    warped = _affine_warp_rgba(src, W, H, E, E_live, 1.0, th_sh + th_elb) if abs(th_sh + th_elb) > 1e-5 else src
                else:
                    tot = th_sh + th_elb + th_wr
                    warped = _affine_warp_rgba(src, W, H, Wpt, W_live, 1.0, tot) if (abs(tot) > 1e-5 or abs(W_live[0] - Wpt[0]) > 0.1) else src
                canvas.alpha_composite(Image.fromarray(warped, "RGBA"), (0, 0))
            else:
                part_path = parts_dir / f"{pid}.png"
                if not part_path.exists():
                    continue
                im = Image.open(part_path).convert("RGBA")
                canvas.alpha_composite(im, (int(p["bounds"]["x"]), int(p["bounds"]["y"])))
        return canvas

    # Compute exact rest-pose reconstruction accuracy vs original arm_R.png
    rest_mae = None
    if "R" in arm_joints and "sourceBounds" in arm_joints["R"]:
        orig_R = _load_part_canvas(parts_dir, "arm_R", arm_joints["R"]["sourceBounds"], W, H)
        if orig_R is not None and "arm_R_upper" in arm_canvases and "arm_R_forearm" in arm_canvases and "hand_R" in arm_canvases:
            rec = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            rec.alpha_composite(Image.fromarray(arm_canvases["arm_R_upper"], "RGBA"), (0, 0))
            rec.alpha_composite(Image.fromarray(arm_canvases["hand_R"], "RGBA"), (0, 0))
            rec.alpha_composite(Image.fromarray(arm_canvases["arm_R_forearm"], "RGBA"), (0, 0))
            rec_arr = np.array(rec, dtype=np.float32)
            orig_arr = orig_R.astype(np.float32)
            # Compare inside original opaque arm region
            m_orig = orig_arr[:, :, 3] > 200
            if np.any(m_orig):
                rest_mae = float(np.abs(rec_arr[m_orig, :3] - orig_arr[m_orig, :3]).mean())

    p1 = render_fk_pose(0.0, 0.0, 0.0, use_open_hand=False)
    p2 = render_fk_pose(25.0, 50.0, 12.0, use_open_hand=False)
    p3 = render_fk_pose(38.0, 102.0, 0.0, use_open_hand=True)

    # Panel 4: Exploded view of R parts (upper, forearm, hand_R, hand_R_open) with S/E/W joint dots
    p4 = Image.new("RGBA", (W, H), (22, 26, 38, 255))
    dr4 = ImageDraw.Draw(p4)
    if "R" in arm_joints:
        jR = arm_joints["R"]
        S = (jR["shoulder"][0] * W, jR["shoulder"][1] * H)
        E = (jR["elbow"][0] * W, jR["elbow"][1] * H)
        Wpt = (jR["wrist"][0] * W, jR["wrist"][1] * H)

        def draw_dot(pt, col, label):
            x, y = int(round(pt[0])), int(round(pt[1]))
            dr4.ellipse([x - 7, y - 7, x + 7, y + 7], fill=col, outline=(255, 255, 255, 255), width=2)
            dr4.text((x + 10, y - 7), label, fill=col)

        # Layout 4 separated parts cleanly across the W x H panel
        placements = [
            ("arm_R_upper", 40, -140, [(S, (255, 70, 70, 255), "S"), (E, (70, 255, 110, 255), "E")]),
            ("arm_R_forearm", 340, -140, [(E, (70, 255, 110, 255), "E"), (Wpt, (80, 170, 255, 255), "W")]),
            ("hand_R", 120, 200, [(Wpt, (80, 170, 255, 255), "W (relaxed)")]),
            ("hand_R_open", 430, 200, [(Wpt, (80, 170, 255, 255), "W (open)")]),
        ]
        for pid, off_x, off_y, dots in placements:
            if pid not in p_by_id:
                continue
            part_path = parts_dir / f"{pid}.png"
            if not part_path.exists():
                continue
            im = Image.open(part_path).convert("RGBA")
            b = p_by_id[pid]["bounds"]
            px_dst = b["x"] + off_x
            py_dst = b["y"] + off_y
            # Clamp inside panel while keeping dot offsets consistent
            dx_adj = max(12, min(W - b["w"] - 12, px_dst)) - b["x"]
            dy_adj = max(56, min(H - b["h"] - 24, py_dst)) - b["y"]
            p4.alpha_composite(im, (b["x"] + dx_adj, b["y"] + dy_adj))
            dr4.rectangle(
                [b["x"] + dx_adj, b["y"] + dy_adj, b["x"] + dx_adj + b["w"], b["y"] + dy_adj + b["h"]],
                outline=(100, 140, 190, 180),
                width=1,
            )
            dr4.text((b["x"] + dx_adj + 4, b["y"] + dy_adj - 16), pid, fill=(210, 235, 255, 255))
            for pt, col, lbl in dots:
                draw_dot((pt[0] + dx_adj, pt[1] + dy_adj), col, lbl)

    comp = Image.new("RGB", (W * 4, H), (16, 20, 30))
    comp.paste(p1.convert("RGB"), (0, 0))
    comp.paste(p2.convert("RGB"), (W, 0))
    comp.paste(p3.convert("RGB"), (W * 2, 0))
    comp.paste(p4.convert("RGB"), (W * 3, 0))

    draw = ImageDraw.Draw(comp)
    mae_txt = f" (MAE={rest_mae:.2f})" if rest_mae is not None else ""
    labels = [
        (0, f"1. Rest Pose 0/0 deg{mae_txt}"),
        (W, "2. Mid-Raise +25sh / +50elb"),
        (W * 2, "3. Wave Peak +38sh / +102elb (hand_open)"),
        (W * 3, "4. Exploded Parts (R=S, G=E, B=W)"),
    ]
    for ox, text in labels:
        draw.rectangle([ox + 12, 12, ox + 430, 44], fill=(10, 14, 24))
        draw.text((ox + 20, 22), text, fill=(140, 245, 220))

    verify_out.parent.mkdir(parents=True, exist_ok=True)
    comp.save(verify_out)
    print(f"[ArmJoints] Saved 4-panel verification strip -> {verify_out}")


def split_arm_into_joints(
    model_dir: Path,
    verify_out: Path | None = None,
    raw_arms_raised_path: Path | None = None,
) -> dict:
    """
    Universal 3-segment Live2D articulated arm splitter:
    Splits parts/arm_R.png and parts/arm_L.png into:
      arm_X_upper + arm_X_forearm + hand_X (+ optional wrist-only hand_X_open from arm_X_raised.png)
    Idempotent: preserves original parts/arm_R.png & parts/arm_L.png on disk and stores sourceBounds
    in rig.json['armJoints'] so re-running produces identical results.
    """
    rig_path = model_dir / "rig.json"
    if not rig_path.exists():
        raise FileNotFoundError(f"Missing {rig_path}")
    manifest = json.loads(rig_path.read_text(encoding="utf-8"))
    W = int(manifest["canvasWidth"])
    H = int(manifest["canvasHeight"])
    parts_dir = model_dir / "parts"
    parts = manifest["parts"]
    existing_joints = manifest.get("armJoints", {})

    # Calibrate character skin RGB/YCbCr automatically from face_base.png
    face_path = parts_dir / "face_base.png"
    face_rgba = np.array(Image.open(face_path).convert("RGBA")) if face_path.exists() else None
    skin_stats = _calibrate_skin_from_face(face_rgba)
    print(
        f"[ArmJoints] {model_dir.name}: calibrated face skin RGB={skin_stats['skin_rgb'].round(1).tolist()}, "
        f"warm_min={skin_stats['warm_min']:.1f}"
    )

    # Determine srcPrefix from existing parts
    sample_part = next((p for p in parts if "src" in p), None)
    src_prefix = sample_part["src"].rsplit("/", 1)[0] if (sample_part and "/" in sample_part["src"]) else "./parts"

    # Optionally matte raw_arms_raised.png if provided and arm_X_raised.png isn't already saved
    raw_raised_R = raw_raised_L = None
    if raw_arms_raised_path is not None and raw_arms_raised_path.exists():
        mid_x = int(round(manifest.get("headPivot", [0.5, 0.25])[0] * W))
        rgba_hi = matte_magenta(raw_arms_raised_path, target_size=None, m_low=26.0, m_high=155.0, edge_radius=5)
        rgba_lo = downsample_to(rgba_hi, W, H)
        raw_raised_R, raw_raised_L = split_lr(rgba_lo, mid_x)

    arm_joints_out = {}
    new_arm_parts = []

    # First pass: split both sides independently; if one side shifted elbow due to an asymmetrical
    # detached upper-arm strap, harmonize the opposite side to the same anatomical elbow ratio for L/R symmetry!
    side_inputs = []
    side_results = {}
    for side, is_left, label_en, label_zh in [
        ("R", False, "Right", "右"),
        ("L", True, "Left", "左"),
    ]:
        arm_id = f"arm_{side}"
        raised_id = f"arm_{side}_raised"
        arm_entry = next((p for p in parts if p["id"] == arm_id), None)
        raised_entry = next((p for p in parts if p["id"] == raised_id), None)
        prev_j = existing_joints.get(side, {})

        if arm_entry is not None:
            shoulder_norm = list(arm_entry["pivot"])
            src_bounds = dict(arm_entry["bounds"])
        elif "shoulder" in prev_j and "sourceBounds" in prev_j:
            shoulder_norm = list(prev_j["shoulder"])
            src_bounds = dict(prev_j["sourceBounds"])
        else:
            print(f"[ArmJoints] Skipping {side}: missing {arm_id} entry and sourceBounds.")
            continue

        arm_canvas = _load_part_canvas(parts_dir, arm_id, src_bounds, W, H)
        if arm_canvas is None:
            print(f"[ArmJoints] Skipping {side}: missing {parts_dir / (arm_id + '.png')}")
            continue

        raised_bounds = None
        raised_canvas = None
        if raised_entry is not None:
            raised_bounds = dict(raised_entry["bounds"])
            raised_canvas = _load_part_canvas(parts_dir, raised_id, raised_bounds, W, H)
        elif "raisedSourceBounds" in prev_j:
            raised_bounds = dict(prev_j["raisedSourceBounds"])
            raised_canvas = _load_part_canvas(parts_dir, raised_id, raised_bounds, W, H)
        elif (parts_dir / f"{raised_id}.png").exists():
            raised_canvas = np.array(Image.open(parts_dir / f"{raised_id}.png").convert("RGBA"))
        elif (raw_raised_L if is_left else raw_raised_R) is not None:
            raised_canvas = raw_raised_L if is_left else raw_raised_R

        shoulder_px = (shoulder_norm[0] * W, shoulder_norm[1] * H)
        side_inputs.append((side, is_left, label_en, label_zh, arm_canvas, raised_canvas, shoulder_px, src_bounds, raised_bounds))
        side_results[side] = _split_single_arm_canvas(
            arm_rgba=arm_canvas,
            raised_rgba=raised_canvas,
            shoulder_px=shoulder_px,
            is_left=is_left,
            skin_stats=skin_stats,
        )

    # Harmonize L/R elbow ratio if one arm shifted downward to clear an asymmetrical upper-arm strap
    if "R" in side_results and "L" in side_results:
        r_ratio = side_results["R"]["diagnostics"]["elbow_ratio"]
        l_ratio = side_results["L"]["diagnostics"]["elbow_ratio"]
        r_strap = side_results["R"]["diagnostics"]["has_upper_strap"]
        l_strap = side_results["L"]["diagnostics"]["has_upper_strap"]
        if (r_strap != l_strap) and abs(r_ratio - l_ratio) > 0.025:
            target_ratio = max(r_ratio, l_ratio)
            for side, is_left, label_en, label_zh, arm_canvas, raised_canvas, shoulder_px, src_bounds, raised_bounds in side_inputs:
                if side_results[side]["diagnostics"]["elbow_ratio"] < target_ratio - 0.01:
                    side_results[side] = _split_single_arm_canvas(
                        arm_rgba=arm_canvas,
                        raised_rgba=raised_canvas,
                        shoulder_px=shoulder_px,
                        is_left=is_left,
                        skin_stats=skin_stats,
                        min_elbow_ratio=target_ratio,
                    )

    for side, is_left, label_en, label_zh, arm_canvas, raised_canvas, shoulder_px, src_bounds, raised_bounds in side_inputs:
        res = side_results[side]
        joint_info = dict(res["joint"])
        joint_info["sourceBounds"] = src_bounds
        if raised_bounds is not None:
            joint_info["raisedSourceBounds"] = raised_bounds
        arm_joints_out[side] = joint_info

        diag = res["diagnostics"]
        print(
            f"[ArmJoints] {side}: S=({shoulder_px[0]:.1f},{shoulder_px[1]:.1f}), "
            f"E={diag['E_px']} (t={diag['t_elbow']}, ratio={diag['elbow_ratio']}, R={joint_info['elbowRadiusPx']}), "
            f"W={diag['W_px']} (t={diag['t_wrist']}, w={joint_info['wristWidthPx']}, cuffed={diag['is_cuffed']}), "
            f"upper_strap={diag['has_upper_strap']}({diag['strap_px']}px), open={diag['open_hand']}"
        )

        # Save all 3 (or 4) articulated parts in strict z-order: upper -> hand / hand_open -> forearm
        segment_specs = [
            (f"arm_{side}_upper", res["upper"], joint_info["shoulder"], 10, 12, f"{label_en} Upper Arm & Sleeve", f"{label_zh}上臂与袖根"),
            (f"hand_{side}", res["hand"], joint_info["wrist"], 8, 8, f"{label_en} Relaxed Hand", f"{label_zh}自然垂手"),
            (f"hand_{side}_open", res["hand_open"], joint_info["wrist"], 8, 8, f"{label_en} Open Waving Hand", f"{label_zh}张开挥手"),
            (f"arm_{side}_forearm", res["forearm"], joint_info["elbow"], 10, 12, f"{label_en} Forearm & Cuff", f"{label_zh}前臂与袖口"),
        ]
        for pid, arr, piv, cols, rows, name_en, name_zh in segment_specs:
            if arr is None or not has_content(arr, 20):
                continue
            info = crop_and_save(arr, parts_dir, pid, W, H, pad=8)
            if info is None:
                continue
            new_arm_parts.append({
                "id": pid,
                "name": name_en,
                "nameZh": name_zh,
                "group": "body",
                "zIndex": 0,
                "pivot": piv,
                "meshCols": cols,
                "meshRows": rows,
                "src": f"{src_prefix}/{pid}.png",
                "bounds": info["bounds"],
                "visible": True,
                "opacity": 1,
            })

    if not arm_joints_out:
        raise RuntimeError(f"Failed to split any arms in {model_dir}")

    # Replace old arm_R/arm_L/arm_*_raised (and any prior 3-segment arm parts) at exact original arm z-slot
    old_arm_ids = {
        "arm_R", "arm_L", "arm_R_raised", "arm_L_raised",
        "arm_R_upper", "arm_R_forearm", "hand_R", "hand_R_open",
        "arm_L_upper", "arm_L_forearm", "hand_L", "hand_L_open",
    }
    insert_idx = None
    filtered_parts = []
    for p in parts:
        if p["id"] in old_arm_ids:
            if insert_idx is None:
                insert_idx = len(filtered_parts)
            continue
        filtered_parts.append(p)

    if insert_idx is None:
        # Fallback: insert immediately before body_inner
        insert_idx = next((i for i, p in enumerate(filtered_parts) if p["id"] == "body_inner"), 0)

    updated_parts = filtered_parts[:insert_idx] + new_arm_parts + filtered_parts[insert_idx:]
    for idx, p in enumerate(updated_parts):
        p["zIndex"] = idx

    manifest["armJoints"] = arm_joints_out
    manifest["parts"] = updated_parts
    with open(rig_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[ArmJoints] Updated {rig_path}: {len(new_arm_parts)} arm joint parts, {len(updated_parts)} total parts")

    if verify_out is not None:
        render_arm_joints_verify(model_dir, manifest, verify_out)

    return manifest


def matte_magenta(path: Path, target_size=None, m_low: float = 26.0, m_high: float = 155.0, edge_radius: int = 5) -> np.ndarray:
    """Chroma-key #FF00FF matting with mathematical background color unmixing & edge despill."""
    im = Image.open(path).convert("RGB")
    if target_size is not None and im.size != target_size:
        im = im.resize(target_size, Image.Resampling.LANCZOS)
    rgb = np.array(im, dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    m = np.minimum(r, b) - g
    rb_diff = np.abs(r - b)

    core_bg = (m > m_high) & (r > 175.0) & (b > 175.0) & (g < 95.0) & (rb_diff < 65.0)
    edge_zone = dilate_bool(core_bg, edge_radius) & (~core_bg)

    alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    alpha[core_bg] = 0.0

    in_ramp = edge_zone & (m > m_low) & (rb_diff < 110.0)
    a_est = 1.0 - np.clip((m[in_ramp] - m_low) / (255.0 - m_low), 0.0, 1.0)
    a_est = np.where(a_est < 0.06, 0.0, a_est)
    alpha[in_ramp] = a_est

    out_rgb = rgb.copy()
    semi = in_ramp & (alpha > 0.01) & (alpha < 0.995)
    if np.any(semi):
        a_s = alpha[semi]
        inv_a = 1.0 / np.maximum(a_s, 0.12)
        bg_w = 1.0 - a_s
        r_fg = np.clip((r[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)
        g_fg = np.clip((g[semi]) * inv_a, 0.0, 255.0)
        b_fg = np.clip((b[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)

        min_rb = np.minimum(r_fg, b_fg)
        excess = np.maximum(0.0, min_rb - g_fg - 14.0)
        r_fg = np.clip(r_fg - excess * 0.65, 0.0, 255.0)
        b_fg = np.clip(b_fg - excess * 0.85, 0.0, 255.0)

        out_rgb[semi, 0] = r_fg
        out_rgb[semi, 1] = g_fg
        out_rgb[semi, 2] = b_fg

    rim = edge_zone & (~semi) & (alpha >= 0.995) & (m > 18.0) & (rb_diff < 70.0)
    if np.any(rim):
        min_rb = np.minimum(out_rgb[rim, 0], out_rgb[rim, 2])
        excess = np.maximum(0.0, min_rb - out_rgb[rim, 1] - 14.0)
        out_rgb[rim, 0] = np.clip(out_rgb[rim, 0] - excess * 0.6, 0.0, 255.0)
        out_rgb[rim, 2] = np.clip(out_rgb[rim, 2] - excess * 0.8, 0.0, 255.0)

    out_rgb[alpha <= 0.01] = 0.0
    rgba = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = np.round(out_rgb).astype(np.uint8)
    rgba[:, :, 3] = np.round(alpha * 255.0).astype(np.uint8)
    return rgba


def load_optional(raw_dir: Path, names, target_size, m_low=26.0):
    for n in names:
        p = raw_dir / f"{n}.png"
        if p.exists():
            arr = matte_magenta(p, target_size=target_size, m_low=m_low)
            if int((arr[:, :, 3] > 24).sum()) >= 80:
                return arr
    return None


def mask_region(rgba: np.ndarray, cond_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgba)
    out[cond_mask] = rgba[cond_mask]
    return out


def split_lr(rgba: np.ndarray, mid_x: int):
    H, W = rgba.shape[:2]
    xs = np.arange(W)[None, :]
    r_part = mask_region(rgba, np.broadcast_to(xs < mid_x, (H, W)))
    l_part = mask_region(rgba, np.broadcast_to(xs >= mid_x, (H, W)))
    return r_part, l_part


def has_content(rgba: np.ndarray, min_px: int = 12) -> bool:
    return rgba is not None and int((rgba[:, :, 3] > 20).sum()) >= min_px


def bbox_of(rgba: np.ndarray, thr: int = 24):
    ys, xs = np.where(rgba[:, :, 3] > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def split_eye_color_agnostic(features_rgba: np.ndarray, iris_side_rgba: np.ndarray, x0: int, x1: int, y0: int, y1: int):
    """
    Color-agnostic 7-layer Eye Jelly splitter:
    Works for ANY iris color (blue, teal, red, gold, purple, brown, heterochromia)
    by using eyes_iris_only as the ground-truth iris mask and diffing features_neutral against it!
    """
    H, W = features_rgba.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    f_sub = features_rgba[y0:y1, x0:x1]
    i_sub = iris_side_rgba[y0:y1, x0:x1]
    sh, sw = f_sub.shape[:2]

    fr = f_sub[:, :, 0].astype(np.float32)
    fg = f_sub[:, :, 1].astype(np.float32)
    fb = f_sub[:, :, 2].astype(np.float32)
    fa = f_sub[:, :, 3]
    lum_f = 0.299 * fr + 0.587 * fg + 0.114 * fb
    sat_f = np.maximum(np.maximum(fr, fg), fb) - np.minimum(np.minimum(fr, fg), fb)

    ir = i_sub[:, :, 0].astype(np.float32)
    ig = i_sub[:, :, 1].astype(np.float32)
    ib = i_sub[:, :, 2].astype(np.float32)
    lum_i = 0.299 * ir + 0.587 * ig + 0.114 * ib

    iris_mask = i_sub[:, :, 3] > 80
    i_ys, i_xs = np.where(iris_mask)
    cx = float(i_xs.mean()) if len(i_xs) else sw / 2.0
    cy = float(i_ys.mean()) if len(i_ys) else sh / 2.0
    rx = max(14.0, (i_xs.max() - i_xs.min()) * 0.52) if len(i_xs) else 24.0
    ry = max(14.0, (i_ys.max() - i_ys.min()) * 0.52) if len(i_ys) else 24.0

    yy, xx = np.mgrid[0:sh, 0:sw]
    iris_inner = erode_bool(iris_mask, 1)

    # Color-agnostic highlights: bright neutral speculars OR pixels significantly brighter than clean iris_only
    hl_main_mask = iris_inner & (fa > 90) & (lum_f > 226.0) & (sat_f < 48.0) & (yy < cy + ry * 0.48)
    hl_sub_mask = (
        iris_inner & (fa > 90) & (~hl_main_mask) &
        (yy >= cy + ry * 0.12) &
        (((lum_f - lum_i) > 22.0) | (lum_f > 205.0))
    )

    # Sclera white & lashes
    iris_eroded = erode_bool(iris_mask, 2)
    is_white_sclera = (fa > 70) & (lum_f > 198.0) & (sat_f < 44.0) & (~iris_mask)
    # Dark/warm lash pixels outside eroded iris interior (also keep dark upper lash crossing top edge of iris)
    pupil_protect = (np.hypot((xx - cx) / (rx * 0.88), (yy - cy) / (ry * 0.78)) < 1.0) & (yy > cy - ry * 0.62)
    is_lash = (
        (fa > 35) &
        (~is_white_sclera) &
        (~pupil_protect) &
        (
            ((lum_f < 145.0) & (~iris_eroded)) |
            ((yy < cy - ry * 0.62) & (lum_f < 178.0)) |
            ((yy > cy + ry * 0.72) & (lum_f < 185.0))
        )
    )
    lash_clean = keep_large_components(close_bool(is_lash, 1) & (fa > 25), min_area=10)

    upper_lash_mask = lash_clean & (~((yy >= cy + ry * 0.52) & (np.abs(xx - cx) < rx * 1.45)))
    lower_lash_mask = lash_clean & ((yy >= cy + ry * 0.52) & (np.abs(xx - cx) < rx * 1.45))
    upper_lash_mask = keep_large_components(upper_lash_mask, min_area=14)
    lower_lash_mask = keep_large_components(lower_lash_mask, min_area=8)

    # Clean noise-free Sclera Stencil Mask
    eye_interior = keep_large_components(close_bool(is_white_sclera | iris_mask, 2), min_area=120)
    sclera_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    for col in range(sw):
        col_ys = np.where(eye_interior[:, col])[0]
        if len(col_ys) < 4:
            continue
        top_y = max(0, int(col_ys.min()) - 2)
        bot_y = min(sh - 1, int(col_ys.max()) + 1)
        span = max(1, bot_y - top_y)
        for row in range(top_y, bot_y + 1):
            t = (row - top_y) / span
            shadow = max(0.0, 1.0 - t / 0.38)
            sclera_sub[row, col, 0] = int(round(253 - shadow * 26))
            sclera_sub[row, col, 1] = int(round(252 - shadow * 24))
            sclera_sub[row, col, 2] = int(round(255 - shadow * 10))
            sclera_sub[row, col, 3] = 210 if (row == top_y or row == bot_y) else 255

    s_img = Image.fromarray(sclera_sub, "RGBA")
    sclera_sub[:, :, 3] = np.array(s_img.split()[3].filter(ImageFilter.GaussianBlur(radius=0.6)))

    def place(sub_rgba):
        full = np.zeros((H, W, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = sub_rgba
        return full

    def place_mask(m, a_scale=1.0):
        sub = np.zeros((sh, sw, 4), dtype=np.uint8)
        sub[m] = f_sub[m]
        if a_scale != 1.0:
            sub[m, 3] = np.clip(sub[m, 3].astype(np.float32) * a_scale, 0, 255).astype(np.uint8)
        return place(sub)

    iris_full = np.zeros((H, W, 4), dtype=np.uint8)
    iris_full[y0:y1, x0:x1] = i_sub

    return {
        "sclera": place(sclera_sub),
        "iris": iris_full,
        "highlight_main": place_mask(hl_main_mask, 1.0),
        "highlight_sub": place_mask(hl_sub_mask, 0.85),
        "lashes_upper": place_mask(upper_lash_mask, 1.0),
        "lashes_lower": place_mask(lower_lash_mask, 1.0),
        "center": [(x0 + cx) / W, (y0 + cy) / H],
    }


def split_open_mouth_auto(expr_alt_rgba: np.ndarray, nose_y: int, face_box):
    H, W = expr_alt_rgba.shape[:2]
    fx0, fy0, fx1, fy1 = face_box
    mouth_band = (expr_alt_rgba[:, :, 3] > 35) & (np.arange(H)[:, None] >= nose_y) & (np.arange(H)[:, None] <= fy1 + 20)
    ys, xs = np.where(mouth_band)
    if len(xs) < 20:
        empty = np.zeros((H, W, 4), dtype=np.uint8)
        return {"cavity": empty, "teeth": empty, "tongue": empty, "lip_open": empty}

    x0 = max(0, int(xs.min()) - 8)
    x1 = min(W, int(xs.max()) + 9)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(H, int(ys.max()) + 9)

    sub = expr_alt_rgba[y0:y1, x0:x1]
    sh, sw = sub.shape[:2]
    r = sub[:, :, 0].astype(np.float32)
    g = sub[:, :, 1].astype(np.float32)
    b = sub[:, :, 2].astype(np.float32)
    a = sub[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    fg = keep_large_components(a > 40, min_area=30)
    fys, fxs = np.where(fg)
    if len(fxs) == 0:
        empty = np.zeros((H, W, 4), dtype=np.uint8)
        return {"cavity": empty, "teeth": empty, "tongue": empty, "lip_open": empty}

    my_min, my_max = int(fys.min()), int(fys.max())
    filled_mask = np.zeros((sh, sw), dtype=bool)
    for col in range(sw):
        c_ys = np.where(fg[:, col])[0]
        if len(c_ys) >= 2:
            filled_mask[int(c_ys.min()):int(c_ys.max()) + 1, col] = True

    cavity_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    cavity_sub[filled_mask, 0] = 166
    cavity_sub[filled_mask, 1] = 74
    cavity_sub[filled_mask, 2] = 88
    cavity_sub[filled_mask, 3] = 255
    outer_ring = filled_mask & (~erode_bool(filled_mask, 2))
    cavity_sub[outer_ring, 3] = np.maximum(a[outer_ring], 180)

    teeth_mask = fg & (lum > 198.0) & (sat < 52.0) & (np.arange(sh)[:, None] <= my_min + (my_max - my_min) * 0.42)
    teeth_mask = keep_large_components(teeth_mask, min_area=10)

    border_ring = filled_mask & (~erode_bool(filled_mask, 3))
    dark_outline = fg & (lum < 112.0) & (~teeth_mask)
    lip_mask = (border_ring | dark_outline) & filled_mask & (~teeth_mask)

    tongue_mask = (
        fg & (~lip_mask) & (~teeth_mask) &
        (np.arange(sh)[:, None] >= my_min + (my_max - my_min) * 0.30) &
        (r > 180.0) & (g > 95.0)
    )
    tongue_mask = keep_large_components(close_bool(tongue_mask, 1), min_area=16)

    throat_mask = fg & (~lip_mask) & (~teeth_mask) & (~tongue_mask)
    cavity_sub[throat_mask, :3] = sub[throat_mask, :3]

    def place(arr_sub):
        full = np.zeros((H, W, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = arr_sub
        return full

    teeth_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    teeth_sub[teeth_mask] = sub[teeth_mask]
    tongue_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    tongue_sub[tongue_mask] = sub[tongue_mask]

    lip_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    lip_sub[lip_mask] = sub[lip_mask]
    lip_sub[lip_mask, 0] = np.round(np.minimum(r[lip_mask], 145.0) * 0.85).astype(np.uint8)
    lip_sub[lip_mask, 1] = np.round(np.minimum(g[lip_mask], 88.0) * 0.72).astype(np.uint8)
    lip_sub[lip_mask, 2] = np.round(np.minimum(b[lip_mask], 92.0) * 0.75).astype(np.uint8)
    lip_sub[lip_mask, 3] = np.maximum(a[lip_mask], 225)

    return {
        "cavity": place(cavity_sub),
        "teeth": place(teeth_sub),
        "tongue": place(tongue_sub),
        "lip_open": place(lip_sub),
    }


def extract_diff_feature(master_rgba: np.ndarray, face_rgba: np.ndarray, x0: int, x1: int, y0: int, y1: int, thr: float = 13.0):
    H, W = master_rgba.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    out = np.zeros((H, W, 4), dtype=np.uint8)
    m_patch = master_rgba[y0:y1, x0:x1, :3].astype(np.float32)
    f_patch = face_rgba[y0:y1, x0:x1, :3].astype(np.float32)
    m_lum = 0.299 * m_patch[:, :, 0] + 0.587 * m_patch[:, :, 1] + 0.114 * m_patch[:, :, 2]
    f_lum = 0.299 * f_patch[:, :, 0] + 0.587 * f_patch[:, :, 1] + 0.114 * f_patch[:, :, 2]
    dark = f_lum - m_lum
    mask = keep_large_components(dark > thr, min_area=4)
    alpha = np.clip((dark - (thr - 3.0)) * 5.8, 0.0, 255.0).astype(np.uint8)
    alpha[~mask] = 0
    out[y0:y1, x0:x1, :3] = master_rgba[y0:y1, x0:x1, :3]
    out[y0:y1, x0:x1, 3] = alpha
    return out


def build_neck_shadow_auto(body_inner_rgba: np.ndarray, mid_x: int, chin_y: int, face_w: int) -> np.ndarray:
    H, W = body_inner_rgba.shape[:2]
    out = np.zeros((H, W, 4), dtype=np.uint8)
    nrx = max(24, int(face_w * 0.22))
    nry = max(16, int(face_w * 0.12))
    ncy = chin_y + int(nry * 0.35)
    y0, y1 = max(0, ncy - nry - 6), min(H, ncy + nry + 6)
    x0, x1 = max(0, mid_x - nrx - 6), min(W, mid_x + nrx + 6)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot((xx - mid_x) / float(nrx), (yy - ncy) / float(nry))
    skin = (body_inner_rgba[y0:y1, x0:x1, 3] > 120) & (body_inner_rgba[y0:y1, x0:x1, 0] > 140)
    valid = skin & (d < 1.0)
    falloff = np.power(np.clip(1.0 - d, 0.0, 1.0), 1.55)
    out[y0:y1, x0:x1, 0] = 138
    out[y0:y1, x0:x1, 1] = 88
    out[y0:y1, x0:x1, 2] = 112
    a = np.round(falloff * 115.0).astype(np.uint8)
    a[~valid] = 0
    out[y0:y1, x0:x1, 3] = a
    return out


def downsample_to(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    H, W = rgba.shape[:2]
    if W == target_w and H == target_h:
        return rgba
    arr = rgba.astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    pm = np.zeros_like(arr)
    pm[:, :, :3] = arr[:, :, :3] * a
    pm[:, :, 3] = arr[:, :, 3]

    out_pm = np.zeros((target_h, target_w, 4), dtype=np.float32)
    for c in range(4):
        ch_img = Image.fromarray(np.clip(np.round(pm[:, :, c]), 0, 255).astype(np.uint8), "L")
        out_pm[:, :, c] = np.array(ch_img.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.float32)

    out_a = out_pm[:, :, 3:4] / 255.0
    out = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    valid = out_a[:, :, 0] > 0.004
    out[valid, :3] = np.clip(np.round(out_pm[valid, :3] / out_a[valid]), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(out_pm[:, :, 3]), 0, 255).astype(np.uint8)
    return out


def crop_and_save(rgba_hi: np.ndarray, out_parts_dir: Path, part_id: str, tW: int, tH: int, pad: int = 8):
    small = downsample_to(rgba_hi, tW, tH)
    H, W = small.shape[:2]
    ys, xs = np.where(small[:, :, 3] > 6)
    if len(xs) == 0:
        return None
    rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    x0 = max(0, rx0 - pad)
    y0 = max(0, ry0 - pad)
    x1 = min(W - 1, rx1 + pad)
    y1 = min(H - 1, ry1 + pad)
    crop = small[y0:y1 + 1, x0:x1 + 1]
    Image.fromarray(crop, "RGBA").save(out_parts_dir / f"{part_id}.png", optimize=True)
    return {
        "src": f"./parts/{part_id}.png",
        "bounds": {"x": x0, "y": y0, "w": int(crop.shape[1]), "h": int(crop.shape[0])},
        "rawBox": {"x": rx0, "y": ry0, "w": rx1 - rx0 + 1, "h": ry1 - ry0 + 1},
    }


def trim_back_hair_duplicate_pigtails(
    back_hair: np.ndarray | None,
    hair_sides: np.ndarray | None,
    face_bbox: tuple[int, int, int, int],
    mid_x: int,
) -> np.ndarray | None:
    """
    Removes duplicate temple-level side pigtails / twin-tails that NB3 occasionally
    paints onto BOTH `back_hair` and `hair_sides`.

    Preserves 100% of the solid head-core & lower-back hair fill (so swaying side
    hair never exposes a gap), while smoothly feathering out exterior side protrusions
    (`|x - mid_x| > 0.76 * fw`, upper temple-to-jaw band) that are already owned by
    `hair_sides` so head tilts never show double-pigtail ghosting.
    """
    if back_hair is None or hair_sides is None:
        return back_hair
    if not has_content(back_hair, 50) or not has_content(hair_sides, 50):
        return back_hair

    H, W = back_hair.shape[:2]
    fx0, fy0, fx1, fy1 = face_bbox
    fw = max(1.0, float(fx1 - fx0))
    fh = max(1.0, float(fy1 - fy0))

    bh_bb = bbox_of(back_hair)
    if not bh_bb:
        return back_hair
    bh_h = bh_bb[3] - bh_bb[1]
    # Only trim exterior upper pigtails on medium/long back hair or clear temple protrusions;
    # short bobs (bh_h < 1.55 * fh) rely on the flared side silhouette for back-hair volume.
    if bh_h < fh * 1.55:
        return back_hair

    yy, xx = np.mgrid[0:H, 0:W]
    dx_abs = np.abs(xx.astype(np.float32) - float(mid_x))

    # Exterior temple zone: outside main skull width & above lower shoulder drape
    hs_zone = dilate_bool(hair_sides[:, :, 3] > 40, 8)
    y_cut = fy1 + fh * 0.28
    in_dup_zone = (back_hair[:, :, 3] > 8) & hs_zone & (dx_abs > fw * 0.72) & (yy < y_cut)
    if int(in_dup_zone.sum()) < 400:
        return back_hair

    # Smooth horizontal & vertical feather so the hidden transition tucked behind hair_sides has zero hard seam
    w_x = _smoothstep(fw * 0.70, fw * 0.84, dx_abs)
    w_y = 1.0 - _smoothstep(fy1 + fh * 0.08, y_cut, yy.astype(np.float32))
    erase_w = (w_x * w_y) * hs_zone.astype(np.float32)

    out = back_hair.copy()
    keep_factor = np.clip(1.0 - erase_w, 0.0, 1.0)
    out[:, :, 3] = np.round(out[:, :, 3].astype(np.float32) * keep_factor).astype(np.uint8)

    # Remove tiny disconnected whisker specks left outside the crown
    rem_comps = _find_connected_components(out[:, :, 3] > 24, min_area=1)
    for ys, xs in rem_comps:
        if len(xs) < 150:
            out[ys, xs, 3] = 0

    trimmed_px = int(((back_hair[:, :, 3] > 24) & (out[:, :, 3] <= 24)).sum())
    if trimmed_px > 0:
        print(f"[Rig] Back-hair duplicate exterior pigtails trimmed: {trimmed_px} px feathered cleanly")
    return out


def strip_outerwear_back_lining(
    outerwear: np.ndarray | None,
    body_inner: np.ndarray | None,
    master: np.ndarray | None,
) -> np.ndarray | None:
    """
    Removes hallucinated jacket/coat interior back-lining painted by NB3 across the
    open chest gap of open-front outerwear.

    When NB3 isolates an open jacket onto #FF00FF, it often fills the hollow center
    opening with gray/shaded back-interior fabric and a curved rear hem. Because
    `jacket_torso` renders IN FRONT OF `body_inner`, that back lining hides the
    character's real inner shirt.

    Using pixel-locked `master` vs `outerwear` vs `body_inner`, any cohesive region
    overlapping `body_inner` where `master` closely matches `body_inner` instead of
    `outerwear` is carved cleanly back to alpha=0 while preserving front lapels,
    collars, pockets, and chest buckle straps 100% intact.
    """
    if outerwear is None or body_inner is None or master is None:
        return outerwear

    ov = (outerwear[:, :, 3] > 24) & (body_inner[:, :, 3] > 80) & (master[:, :, 3] > 120)
    if int(ov.sum()) < 400:
        return outerwear

    m_rgb = master[:, :, :3].astype(np.float32)
    o_rgb = outerwear[:, :, :3].astype(np.float32)
    b_rgb = body_inner[:, :, :3].astype(np.float32)

    d_outer = np.linalg.norm(m_rgb - o_rgb, axis=-1)
    d_body = np.linalg.norm(m_rgb - b_rgb, axis=-1)

    # Strong back-lining pixels: master clearly shows body_inner, NOT outerwear
    strong_lining = ov & (d_outer > 32.0) & (d_body + 20.0 < d_outer) & (d_body < 55.0)
    if int(strong_lining.sum()) < 400:
        return outerwear

    seed = erode_bool(strong_lining, 2)
    comps = _find_connected_components(seed, min_area=400)
    if not comps:
        return outerwear

    H, W = outerwear.shape[:2]
    lining_core = np.zeros((H, W), dtype=bool)
    for ys, xs in comps:
        lining_core[ys, xs] = True

    # Grow back up to the real front-lapel boundary, including dark inner-hem outline strokes
    # drawn over body_inner, without eating into real front lapels/straps (where d_outer is small)
    soft_lining = ov & (d_outer > 20.0) & (d_body + 8.0 < d_outer)
    carve_mask = lining_core | (dilate_bool(lining_core, 6) & soft_lining)
    # Catch 2-3px dark outline rim along the carved interior edge where master != outerwear
    rim_outline = dilate_bool(carve_mask, 3) & (~carve_mask) & ov & (d_outer > 26.0) & (d_body < 65.0)
    carve_mask |= rim_outline

    # Soft 1px feather on the outer edge of the carve mask for clean anti-aliasing
    feather_ring = dilate_bool(carve_mask, 1) & (~carve_mask) & (outerwear[:, :, 3] > 0)

    out = outerwear.copy()
    out[carve_mask, 3] = 0
    out[feather_ring, 3] = (out[feather_ring, 3].astype(np.float32) * 0.45).astype(np.uint8)

    # Drop any tiny disconnected debris islands left inside the carved chest opening
    rem_comps = _find_connected_components(out[:, :, 3] > 24, min_area=1)
    for ys, xs in rem_comps:
        if len(xs) < 120:
            out[ys, xs, 3] = 0

    carved_px = int(carve_mask.sum())
    print(f"[Rig] Outerwear back-lining stripped: {len(comps)} region(s), {carved_px} px carved cleanly")
    return out


def classify_headgear_components(
    headgear: np.ndarray | None,
    hair_bangs: np.ndarray | None,
    hair_sides: np.ndarray | None,
    face_bbox: tuple[int, int, int, int],
    mid_x: int,
) -> dict[str, np.ndarray | None]:
    """
    Character-agnostic headgear segmentation & classification.

    Unlike naive `split_lr(headgear, mid_x)`, this segments connected components
    first so hats, nurse caps, crowns, halos, headbands, and center hairpins are
    NEVER sliced down the midline or misclassified as twitching animal ears.

    Returns dict with keys:
      - `kemono_ear_R`, `kemono_ear_L`: ONLY true symmetric L/R animal ear / horn pairs
        protruding above the hair crown (placed behind hair_bangs with ear-bounce physics)
      - `headgear_front`: whole center / cross-midline headgear (hats, caps, halos,
        crowns, center bows, forehead clips — placed ABOVE hair_bangs, uncut)
      - `hairpin_R`, `hairpin_L`: side-mounted front hairpins, flowers, ribbons, or
        asymmetric side hats (placed ABOVE hair_bangs & hair_sides)
    """
    result: dict[str, np.ndarray | None] = {
        "kemono_ear_R": None,
        "kemono_ear_L": None,
        "headgear_front": None,
        "hairpin_R": None,
        "hairpin_L": None,
    }
    if headgear is None or not has_content(headgear, 20):
        return result

    H, W = headgear.shape[:2]
    fx0, fy0, fx1, fy1 = face_bbox
    fw = max(1.0, float(fx1 - fx0))
    fh = max(1.0, float(fy1 - fy0))

    # Robust hair-crown top (ignore thin ahoge strands by requiring >= 35% face width)
    crown_y0 = float(fy0)
    if hair_bangs is not None and has_content(hair_bangs, 20):
        hb_mask = hair_bangs[:, :, 3] > 80
        row_counts = hb_mask.sum(axis=1)
        wide_rows = np.where(row_counts >= max(16, int(fw * 0.35)))[0]
        if len(wide_rows) > 0:
            crown_y0 = float(wide_rows[0])
        else:
            b_bb = bbox_of(hair_bangs)
            if b_bb:
                crown_y0 = float(b_bb[1])

    front_hair_mask = np.zeros((H, W), dtype=bool)
    if hair_bangs is not None:
        front_hair_mask |= hair_bangs[:, :, 3] > 80
    if hair_sides is not None:
        front_hair_mask |= hair_sides[:, :, 3] > 80

    comps_raw = _find_connected_components(headgear[:, :, 3] > 8, min_area=20)
    if not comps_raw:
        return result

    mid_tol = max(8.0, fw * 0.025)
    comp_infos = []
    for ys, xs in comps_raw:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cx, cy = float(xs.mean()), float(ys.mean())
        area = int(len(xs))
        crosses_mid = (x0 < mid_x - mid_tol) and (x1 > mid_x + mid_tol)
        centered = abs(cx - mid_x) < fw * 0.14
        ov_ratio = float(front_hair_mask[ys, xs].sum()) / float(max(1, area))
        side = "CENTER" if (crosses_mid or centered) else ("R" if cx < mid_x else "L")
        comp_infos.append({
            "ys": ys,
            "xs": xs,
            "bb": (x0, y0, x1, y1),
            "cx": cx,
            "cy": cy,
            "area": area,
            "side": side,
            "ov_ratio": ov_ratio,
            "bucket": None,
        })

    # Detect true symmetric animal-ear / horn pairs strictly above the hair crown
    def _is_ear_candidate(c: dict) -> bool:
        if c["side"] not in ("R", "L"):
            return False
        _, y0, _, _ = c["bb"]
        if c["area"] < fw * fh * 0.03:
            return False
        # Must protrude noticeably above main hair crown & sit above upper forehead
        if y0 >= crown_y0 - fh * 0.08:
            return False
        if c["cy"] >= fy0 + fh * 0.10:
            return False
        # Animal ears protrude into open air; clips/ribbons pinned onto hair have high overlap
        if c["ov_ratio"] >= 0.58:
            return False
        return True

    r_ear_cands = [c for c in comp_infos if c["side"] == "R" and _is_ear_candidate(c)]
    l_ear_cands = [c for c in comp_infos if c["side"] == "L" and _is_ear_candidate(c)]

    used_l: set[int] = set()
    for rc in r_ear_cands:
        best_idx = -1
        best_score = 1e9
        r_dx = abs(rc["cx"] - mid_x)
        for li, lc in enumerate(l_ear_cands):
            if li in used_l:
                continue
            area_ratio = rc["area"] / max(1.0, float(lc["area"]))
            if not (0.45 <= area_ratio <= 2.2):
                continue
            dy0 = abs(rc["bb"][1] - lc["bb"][1])
            dcy = abs(rc["cy"] - lc["cy"])
            if dy0 > fh * 0.18 or dcy > fh * 0.18:
                continue
            l_dx = abs(lc["cx"] - mid_x)
            dx_ratio = r_dx / max(1.0, l_dx)
            if not (0.55 <= dx_ratio <= 1.8):
                continue
            score = abs(1.0 - area_ratio) + (dy0 + dcy) / fh + abs(1.0 - dx_ratio)
            if score < best_score:
                best_score = score
                best_idx = li
        if best_idx >= 0:
            used_l.add(best_idx)
            rc["bucket"] = "kemono_ear_R"
            l_ear_cands[best_idx]["bucket"] = "kemono_ear_L"

    # Assign all remaining non-ear components cleanly without cutting across MID2
    for c in comp_infos:
        if c["bucket"] is not None:
            continue
        if c["side"] == "CENTER":
            c["bucket"] = "headgear_front"
        elif c["side"] == "R":
            c["bucket"] = "hairpin_R"
        else:
            c["bucket"] = "hairpin_L"

    # Assemble RGBA buffers per bucket (preserving full anti-aliased edge pixels)
    bucket_masks: dict[str, np.ndarray] = {}
    for c in comp_infos:
        b = c["bucket"]
        if b not in bucket_masks:
            bucket_masks[b] = np.zeros((H, W), dtype=bool)
        bucket_masks[b][c["ys"], c["xs"]] = True

    fg_any = headgear[:, :, 3] > 0
    for b, m in bucket_masks.items():
        # Include 2px soft alpha fringe (1..8) belonging solely to this bucket
        m_dil = dilate_bool(m, 2) & fg_any
        out = np.zeros_like(headgear)
        out[m_dil] = headgear[m_dil]
        if has_content(out, 20):
            result[b] = out

    summary = ", ".join(
        f"{k}({sum(1 for c in comp_infos if c['bucket'] == k)} comps)"
        for k in ("kemono_ear_R", "kemono_ear_L", "headgear_front", "hairpin_R", "hairpin_L")
        if result[k] is not None
    )
    print(f"[Rig] Headgear classified (crown_y0={crown_y0:.0f}, mid_x={mid_x}): {summary or 'none'}")
    return result


def process_rig(raw_dir: Path, out_dir: Path, verify_dir: Path | None, model_name: str, src_prefix: str = "./model/parts"):
    out_parts_dir = out_dir / "parts"
    out_parts_dir.mkdir(parents=True, exist_ok=True)
    for old in out_parts_dir.glob("*.png"):
        old.unlink()

    master_path = raw_dir / "master_front.png"
    if not master_path.exists():
        raise FileNotFoundError(f"Missing {master_path}")

    master_im = Image.open(master_path).convert("RGB")
    W2, H2 = master_im.size
    target_size = (W2, H2)
    # Canonical rig canvas (~876px wide while keeping exact aspect ratio)
    scale = 2 if W2 >= 1400 else 1
    W, H = W2 // scale, H2 // scale

    print(f"[Rig] Native size: {W2}x{H2} -> Canonical rig canvas: {W}x{H}")
    master = matte_magenta(master_path, target_size=target_size)
    face_base = load_optional(raw_dir, ["face_base"], target_size)
    body_inner = load_optional(raw_dir, ["body_inner"], target_size)
    if face_base is None or body_inner is None:
        raise RuntimeError("Required layers face_base.png and body_inner.png must be non-empty.")

    # Auto-detect face box & anatomical midline
    fb = bbox_of(face_base)
    fx0, fy0, fx1, fy1 = fb
    fw, fh = fx1 - fx0, fy1 - fy0
    f_ys, f_xs = np.where(face_base[:, :, 3] > 120)
    MID2 = int(round(float(f_xs.mean())))
    print(f"[Rig] Auto-detected face bbox={fb}, MID_X={MID2}")

    # Load all remaining layers (supporting both universal and mint-kemono filenames!)
    back_hair = load_optional(raw_dir, ["back_hair"], target_size)
    arms_sleeves = load_optional(raw_dir, ["arms_sleeves"], target_size)
    outerwear = load_optional(raw_dir, ["outerwear", "jacket_torso"], target_size)
    outerwear = strip_outerwear_back_lining(outerwear, body_inner, master)
    acc_back = load_optional(raw_dir, ["accessories_back", "tail"], target_size)
    acc_front = load_optional(raw_dir, ["accessories_front"], target_size)
    hip_bag_plush = load_optional(raw_dir, ["hip_bag_plush"], target_size)
    camera_strap = load_optional(raw_dir, ["camera_strap"], target_size)
    headgear = load_optional(raw_dir, ["headgear", "kemono_ears"], target_size)
    ears_human = load_optional(raw_dir, ["ears_human", "ears_human_earring"], target_size)
    hair_bangs = load_optional(raw_dir, ["hair_bangs"], target_size)
    hair_sides = load_optional(raw_dir, ["hair_sides"], target_size)
    back_hair = trim_back_hair_duplicate_pigtails(back_hair, hair_sides, fb, MID2)
    features_neutral = load_optional(raw_dir, ["features_neutral"], target_size, m_low=24.0)
    eyes_iris_only = load_optional(raw_dir, ["eyes_iris_only"], target_size, m_low=24.0)
    expr_alt = load_optional(raw_dir, ["expr_alt"], target_size, m_low=24.0)
    mouth_pout = load_optional(raw_dir, ["mouth_pout"], target_size, m_low=24.0)
    eyes_starry = load_optional(raw_dir, ["eyes_starry"], target_size, m_low=24.0)

    Image.fromarray(downsample_to(master, W, H), "RGBA").save(out_dir / "master_front.png", optimize=True)

    yy2, xx2 = np.mgrid[0:H2, 0:W2]

    # Auto-detect eye centers & dynamic eye ROIs from eyes_iris_only!
    iris_R_raw, iris_L_raw = split_lr(eyes_iris_only, MID2) if eyes_iris_only is not None else (None, None)
    b_iR = bbox_of(iris_R_raw) if has_content(iris_R_raw) else None
    b_iL = bbox_of(iris_L_raw) if has_content(iris_L_raw) else None

    if b_iR and b_iL:
        ir_cx, ir_cy = (b_iR[0] + b_iR[2]) / 2.0, (b_iR[1] + b_iR[3]) / 2.0
        il_cx, il_cy = (b_iL[0] + b_iL[2]) / 2.0, (b_iL[1] + b_iL[3]) / 2.0
        ir_rx, ir_ry = max(16.0, (b_iR[2] - b_iR[0]) * 0.5), max(16.0, (b_iR[3] - b_iR[1]) * 0.5)
        il_rx, il_ry = max(16.0, (b_iL[2] - b_iL[0]) * 0.5), max(16.0, (b_iL[3] - b_iL[1]) * 0.5)
    else:
        # Fallback anatomical ratios inside face_base
        ir_cx, ir_cy = MID2 - fw * 0.27, fy0 + fh * 0.56
        il_cx, il_cy = MID2 + fw * 0.27, fy0 + fh * 0.56
        ir_rx = il_rx = fw * 0.09
        ir_ry = il_ry = fh * 0.08

    eye_top_y = int(min(ir_cy - ir_ry * 1.9, il_cy - il_ry * 1.9))
    eye_bot_y = int(max(ir_cy + ir_ry * 1.5, il_cy + il_ry * 1.5))
    nose_y = int(eye_bot_y + (fy1 - eye_bot_y) * 0.22)

    print(f"[Rig] Auto-detected eye centers: R=({ir_cx:.1f},{ir_cy:.1f}), L=({il_cx:.1f},{il_cy:.1f}), nose_y={nose_y}")

    # Extract Eyes (7-layer color-agnostic)
    eye_R = eye_L = None
    if features_neutral is not None and iris_R_raw is not None and iris_L_raw is not None:
        eye_R = split_eye_color_agnostic(
            features_neutral, iris_R_raw,
            int(ir_cx - ir_rx * 2.8), MID2,
            int(ir_cy - ir_ry * 2.0), int(ir_cy + ir_ry * 1.7),
        )
        eye_L = split_eye_color_agnostic(
            features_neutral, iris_L_raw,
            MID2, int(il_cx + il_rx * 2.8),
            int(il_cy - il_ry * 2.0), int(il_cy + il_ry * 1.7),
        )

    # Eyebrows strictly above eye_top_y inside face height
    brow_R = brow_L = None
    if features_neutral is not None:
        brow_band = (yy2 >= max(0, fy0)) & (yy2 < eye_top_y)
        brow_R = mask_region(features_neutral, brow_band & (xx2 < MID2))
        brow_L = mask_region(features_neutral, brow_band & (xx2 >= MID2))

    # Nose from master vs face_base diff (auto-fallback to softer threshold for pale anime noses)
    nose = extract_diff_feature(
        master, face_base,
        int(MID2 - fw * 0.08), int(MID2 + fw * 0.08),
        int(eye_bot_y - 2), int(fy1 - fh * 0.23),
        thr=13.0,
    )
    if not has_content(nose, 4):
        nose = extract_diff_feature(
            master, face_base,
            int(MID2 - fw * 0.08), int(MID2 + fw * 0.08),
            int(eye_bot_y - 2), int(fy1 - fh * 0.23),
            thr=8.5,
        )

    # Closed smile mouth from master vs face_base diff (fallback to features_neutral)
    mouth_closed = extract_diff_feature(
        master, face_base,
        int(MID2 - fw * 0.16), int(MID2 + fw * 0.16),
        int(nose_y + fh * 0.06), int(fy1 - fh * 0.08),
        thr=12.0,
    )
    if not has_content(mouth_closed, 8) and features_neutral is not None:
        mouth_closed = mask_region(features_neutral, (yy2 >= nose_y + 10) & (yy2 <= fy1))

    # Closed eyes & open mouth from expr_alt
    eye_R_closed = eye_L_closed = None
    open_mouth = None
    if expr_alt is not None:
        eye_R_closed = mask_region(expr_alt, (xx2 < MID2) & (yy2 >= eye_top_y - 12) & (yy2 <= eye_bot_y + 16))
        eye_L_closed = mask_region(expr_alt, (xx2 >= MID2) & (yy2 >= eye_top_y - 12) & (yy2 <= eye_bot_y + 16))
        open_mouth = split_open_mouth_auto(expr_alt, nose_y, fb)

    neck_shadow = build_neck_shadow_auto(body_inner, MID2, fy1, fw)

    # Split symmetrical pairs
    arm_R, arm_L = split_lr(arms_sleeves, MID2) if arms_sleeves is not None else (None, None)
    hair_side_R, hair_side_L = split_lr(hair_sides, MID2) if hair_sides is not None else (None, None)
    starry_R, starry_L = split_lr(eyes_starry, MID2) if eyes_starry is not None else (None, None)

    # Character-agnostic component-level headgear classification:
    # - True symmetric animal ears/horns above crown -> kemono_ear_R / kemono_ear_L (behind hair_bangs)
    # - Whole center hats/caps/halos/crowns/clips -> headgear_front (ABOVE hair_bangs, never cut at MID2)
    # - Side-mounted front hairpins/flowers/ribbons -> hairpin_R / hairpin_L (ABOVE hair_bangs & hair_sides)
    hg_parts = classify_headgear_components(headgear, hair_bangs, hair_sides, fb, MID2)
    kemono_ear_R = hg_parts["kemono_ear_R"]
    kemono_ear_L = hg_parts["kemono_ear_L"]
    headgear_front = hg_parts["headgear_front"]
    hairpin_R = hg_parts["hairpin_R"]
    hairpin_L = hg_parts["hairpin_L"]

    ear_R = ear_L = earring_R = earring_L = None
    if ears_human is not None:
        ear_split_y = int(fy0 + fh * 0.78)
        ear_R = mask_region(ears_human, (xx2 < MID2) & (yy2 <= ear_split_y))
        ear_L = mask_region(ears_human, (xx2 >= MID2) & (yy2 <= ear_split_y))
        cand_R = mask_region(ears_human, (xx2 < MID2) & (yy2 > ear_split_y))
        cand_L = mask_region(ears_human, (xx2 >= MID2) & (yy2 > ear_split_y))
        if has_content(cand_R, 25):
            earring_R = cand_R
        else:
            ear_R = mask_region(ears_human, xx2 < MID2)
        if has_content(cand_L, 25):
            earring_L = cand_L
        else:
            ear_L = mask_region(ears_human, xx2 >= MID2)

    # Split generic accessories_front into left/right props if hip_bag_plush/camera_strap weren't separate
    if acc_front is not None and hip_bag_plush is None and camera_strap is None:
        hip_bag_plush, camera_strap = split_lr(acc_front, MID2)

    # Helper for normalized auto-pivot from a layer's bbox
    def auto_pivot(arr, anchor_x=0.5, anchor_y=0.15, fallback=(0.5, 0.5)):
        bb = bbox_of(arr) if arr is not None else None
        if not bb:
            return list(fallback)
        return [
            (bb[0] + (bb[2] - bb[0]) * anchor_x) / float(W2),
            (bb[1] + (bb[3] - bb[1]) * anchor_y) / float(H2),
        ]

    head_pivot = [MID2 / float(W2), (fy1 - fh * 0.02) / float(H2)]
    neck_pivot = [MID2 / float(W2), (fy1 + fh * 0.24) / float(H2)]
    eye_R_center = eye_R["center"] if eye_R else [ir_cx / W2, ir_cy / H2]
    eye_L_center = eye_L["center"] if eye_L else [il_cx / W2, il_cy / H2]
    mc_bb = bbox_of(mouth_closed)
    mouth_center = (
        [(mc_bb[0] + mc_bb[2]) / (2.0 * W2), (mc_bb[1] + mc_bb[3]) / (2.0 * H2)]
        if mc_bb
        else [MID2 / float(W2), (fy1 - fh * 0.16) / float(H2)]
    )

    candidate_parts = [
        ("tail", acc_back, 12, "Rear Accessory / Tail", "后置尾巴与配饰", "accessory", auto_pivot(acc_back, 0.15, 0.20), 14, 12, None),
        ("back_hair", back_hair, 12, "Back Hair", "后发", "hair", auto_pivot(back_hair, 0.5, 0.25), 16, 14, None),
        ("arm_R", arm_R, 10, "Right Arm & Sleeve", "右臂与袖子", "body", auto_pivot(arm_R, 0.85, 0.12), 12, 16, None),
        ("arm_L", arm_L, 10, "Left Arm & Sleeve", "左臂与袖子", "body", auto_pivot(arm_L, 0.15, 0.12), 12, 16, None),
        ("body_inner", body_inner, 8, "Inner Body & Legs", "内搭躯干与下装", "body", neck_pivot, 16, 36, None),
        ("neck_shadow", neck_shadow, 6, "Dynamic Chin Shadow", "动态下颌颈影", "body", [MID2 / float(W2), (fy1 + 10) / float(H2)], 6, 4, "body_inner"),
        ("jacket_torso", outerwear, 10, "Outerwear Jacket", "外套主体", "body", auto_pivot(outerwear, 0.5, 0.12), 16, 16, None),
        ("hip_bag_plush", hip_bag_plush, 10, "Right Side Props", "右侧配饰与挂件", "accessory", auto_pivot(hip_bag_plush, 0.72, 0.08), 10, 16, None),
        ("camera_strap", camera_strap, 10, "Left Side Props / Strap", "左侧配饰与斜挎带", "accessory", auto_pivot(camera_strap, 0.25, 0.08), 12, 16, None),
        ("kemono_ear_R", kemono_ear_R, 10, "Right Kemono Ear / Horn", "右侧兽耳/角", "accessory", auto_pivot(kemono_ear_R, 0.55, 0.85), 8, 8, None),
        ("kemono_ear_L", kemono_ear_L, 10, "Left Kemono Ear / Horn", "左侧兽耳/角", "accessory", auto_pivot(kemono_ear_L, 0.45, 0.85), 8, 8, None),
        ("ear_R", ear_R, 6, "Right Ear", "右耳（反视差）", "head", auto_pivot(ear_R, 0.65, 0.5), 4, 4, None),
        ("ear_L", ear_L, 6, "Left Ear", "左耳（反视差）", "head", auto_pivot(ear_L, 0.35, 0.5), 4, 4, None),
        ("face_base", face_base, 10, "Earless Face Base", "无耳干净脸模", "head", head_pivot, 14, 14, None),
        ("nose", nose, 4, "Nose (+Parallax)", "鼻尖（高视差）", "face", auto_pivot(nose, 0.5, 0.5), 2, 2, None),
        ("eye_R_sclera", eye_R["sclera"] if eye_R else None, 6, "Right Sclera (Mask)", "右眼眼白（蒙版）", "face", eye_R_center, 8, 4, None),
        ("eye_L_sclera", eye_L["sclera"] if eye_L else None, 6, "Left Sclera (Mask)", "左眼眼白（蒙版）", "face", eye_L_center, 8, 4, None),
        ("eye_R_iris", eye_R["iris"] if eye_R else None, 6, "Right Iris", "右眼完整虹膜", "face", eye_R_center, 6, 6, "eye_R_sclera"),
        ("eye_L_iris", eye_L["iris"] if eye_L else None, 6, "Left Iris", "左眼完整虹膜", "face", eye_L_center, 6, 6, "eye_L_sclera"),
        ("eye_R_highlight_sub", eye_R["highlight_sub"] if eye_R else None, 4, "Right Sub-Highlight", "右眼次高光", "face", eye_R_center, 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_sub", eye_L["highlight_sub"] if eye_L else None, 4, "Left Sub-Highlight", "左眼次高光", "face", eye_L_center, 4, 4, "eye_L_sclera"),
        ("eye_R_highlight_main", eye_R["highlight_main"] if eye_R else None, 4, "Right Main Highlight", "右眼主高光", "face", eye_R_center, 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_main", eye_L["highlight_main"] if eye_L else None, 4, "Left Main Highlight", "左眼主高光", "face", eye_L_center, 4, 4, "eye_L_sclera"),
        ("eye_R_starry", starry_R, 6, "Right Starry Overlay", "右眼星芒", "face", eye_R_center, 4, 4, "eye_R_sclera"),
        ("eye_L_starry", starry_L, 6, "Left Starry Overlay", "左眼星芒", "face", eye_L_center, 4, 4, "eye_L_sclera"),
        ("eye_R_lashes_lower", eye_R["lashes_lower"] if eye_R else None, 4, "Right Lower Lash", "右眼下睫毛", "face", eye_R_center, 6, 2, None),
        ("eye_L_lashes_lower", eye_L["lashes_lower"] if eye_L else None, 4, "Left Lower Lash", "左眼下睫毛", "face", eye_L_center, 6, 2, None),
        ("eye_R_lashes_upper", eye_R["lashes_upper"] if eye_R else None, 6, "Right Upper Lash", "右眼上睫毛", "face", eye_R_center, 8, 4, None),
        ("eye_L_lashes_upper", eye_L["lashes_upper"] if eye_L else None, 6, "Left Upper Lash", "左眼上睫毛", "face", eye_L_center, 8, 4, None),
        ("eye_R_closed", eye_R_closed, 6, "Right Closed Smile", "右眼微笑闭眼", "face", eye_R_center, 8, 4, None),
        ("eye_L_closed", eye_L_closed, 6, "Left Closed Smile", "左眼微笑闭眼", "face", eye_L_center, 8, 4, None),
        ("mouth_cavity", open_mouth["cavity"] if open_mouth else None, 6, "Mouth Cavity (Mask)", "口腔内壁（蒙版）", "face", mouth_center, 8, 6, None),
        ("mouth_tongue", open_mouth["tongue"] if open_mouth else None, 6, "Mouth Tongue", "舌头", "face", mouth_center, 6, 4, "mouth_cavity"),
        ("mouth_teeth", open_mouth["teeth"] if open_mouth else None, 4, "Upper Teeth", "上排牙齿", "face", mouth_center, 6, 2, "mouth_cavity"),
        ("mouth_lip_open", open_mouth["lip_open"] if open_mouth else None, 6, "Open Lip Outline", "张口唇线", "face", mouth_center, 8, 6, None),
        ("mouth_pout", mouth_pout, 6, "Pout O/U Mouth", "嘟嘴圆唇", "face", mouth_center, 6, 6, None),
        ("mouth_closed", mouth_closed, 6, "Closed Smile Line", "闭口微笑", "face", mouth_center, 8, 4, None),
        ("brow_R", brow_R, 6, "Right Eyebrow", "右眉毛", "face", auto_pivot(brow_R, 0.5, 0.5), 8, 2, None),
        ("brow_L", brow_L, 6, "Left Eyebrow", "左眉毛", "face", auto_pivot(brow_L, 0.5, 0.5), 8, 2, None),
        ("hair_side_R", hair_side_R, 10, "Right Side Hair", "右侧发", "hair", auto_pivot(hair_side_R, 0.72, 0.10), 10, 14, None),
        ("hair_side_L", hair_side_L, 10, "Left Side Hair", "左侧发", "hair", auto_pivot(hair_side_L, 0.28, 0.10), 10, 14, None),
        ("earring_R", earring_R, 6, "Right Dangling Earring", "右垂坠耳环", "accessory", auto_pivot(earring_R, 0.5, 0.08), 4, 6, None),
        ("earring_L", earring_L, 6, "Left Dangling Earring", "左垂坠耳环/流苏", "accessory", auto_pivot(earring_L, 0.5, 0.08), 4, 6, None),
        ("hair_bangs", hair_bangs, 10, "Front Bangs & Crown", "前刘海与发冠", "hair", auto_pivot(hair_bangs, 0.5, 0.12), 14, 12, None),
        ("headgear_front", headgear_front, 10, "Top Headgear / Hat / Halo", "头饰/帽子/光环", "accessory", auto_pivot(headgear_front, 0.5, 0.72), 10, 8, None),
        ("hairpin_R", hairpin_R, 10, "Right Hairpin / Ribbon", "右侧发饰/蝴蝶结", "accessory", auto_pivot(hairpin_R, 0.5, 0.5), 6, 6, None),
        ("hairpin_L", hairpin_L, 10, "Left Hairpin / Ribbon", "左侧发饰/蝴蝶结", "accessory", auto_pivot(hairpin_L, 0.5, 0.5), 6, 6, None),
    ]

    parts = []
    for pid, arr, pad, name, name_zh, group, pivot, cols, rows, clip_by in candidate_parts:
        if not has_content(arr, 4):
            continue
        info = crop_and_save(arr, out_parts_dir, pid, W, H, pad=pad)
        if info is None:
            continue
        entry = {
            "id": pid,
            "name": name,
            "nameZh": name_zh,
            "group": group,
            "zIndex": len(parts),
            "pivot": pivot,
            "meshCols": cols,
            "meshRows": rows,
            "src": f"{src_prefix}/{pid}.png",
            "bounds": info["bounds"],
            "visible": True,
            "opacity": 1,
        }
        if clip_by:
            entry["clipBy"] = clip_by
        parts.append(entry)

    manifest = {
        "modelName": model_name,
        "version": f"2.0.0-universal-{len(parts)}parts",
        "canvasWidth": W,
        "canvasHeight": H,
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": eye_L_center,
        "eyeRCenter": eye_R_center,
        "mouthCenter": mouth_center,
        "parts": parts,
    }

    with open(out_dir / "rig.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Optional Pose-Swap Raised Waving Arms (auto-extracted & shoulder-socket aligned if raw/arms_raised.png exists)
    arms_raised_path = raw_dir / "arms_raised.png"
    if arms_raised_path.exists():
        try:
            test_raised = matte_magenta(arms_raised_path, target_size=None, m_low=26.0, m_high=155.0, edge_radius=5)
            if int((test_raised[:, :, 3] > 24).sum()) >= 500:
                manifest = add_raised_arms_to_model(
                    raw_arms_path=arms_raised_path,
                    model_dir=out_dir,
                    verify_out=(verify_dir / "verify_raised.png") if verify_dir is not None else None,
                )
                parts = manifest["parts"]
                manifest["version"] = f"2.0.0-universal-{len(parts)}parts"
                with open(out_dir / "rig.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"[Rig] Optional arms_raised extraction skipped: {exc}")

    # Universal 3-segment articulated arm joint splitting (arm_X_upper + arm_X_forearm + hand_X + optional hand_X_open)
    if any(p["id"] in ("arm_R", "arm_L") for p in parts):
        try:
            manifest = split_arm_into_joints(
                model_dir=out_dir,
                verify_out=(verify_dir / "verify_arm_joints.png") if verify_dir is not None else None,
                raw_arms_raised_path=arms_raised_path if arms_raised_path.exists() else None,
            )
            parts = manifest["parts"]
            manifest["version"] = f"2.1.0-universal-3seg-{len(parts)}parts"
            with open(out_dir / "rig.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            print(f"[Rig] Warning: 3-segment arm joint splitting failed (keeping whole arms): {exc}")

    if verify_dir is not None:
        verify_dir.mkdir(parents=True, exist_ok=True)
        # Render neutral reassembly vs matted master side-by-side
        p_by_id = {p["id"]: p for p in parts}
        skip_in_neutral = {
            "eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
            "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
            "arm_R_raised", "arm_L_raised", "hand_R_open", "hand_L_open",
        }
        reasm = Image.new("RGBA", (W, H), (22, 26, 38, 255))
        for p in parts:
            if p["id"] in skip_in_neutral:
                continue
            im = Image.open(out_parts_dir / f"{p['id']}.png").convert("RGBA")
            reasm.alpha_composite(im, (p["bounds"]["x"], p["bounds"]["y"]))
        m_panel = Image.new("RGBA", (W, H), (22, 26, 38, 255))
        m_panel.alpha_composite(Image.open(out_dir / "master_front.png").convert("RGBA"), (0, 0))
        comp = Image.new("RGB", (W * 2, H), (16, 20, 30))
        comp.paste(m_panel.convert("RGB"), (0, 0))
        comp.paste(reasm.convert("RGB"), (W, 0))
        draw = ImageDraw.Draw(comp)
        draw.rectangle([12, 12, 260, 42], fill=(10, 14, 24))
        draw.text((20, 20), "Master Front (Matted)", fill=(140, 245, 220))
        draw.rectangle([W + 12, 12, W + 320, 42], fill=(10, 14, 24))
        draw.text((W + 20, 20), f"Universal {len(parts)}-Part Reassembly", fill=(140, 245, 220))
        comp.save(verify_dir / "verify_universal.png")

    print(f"[Rig] Done! Exported {len(parts)} universal Live2D parts to {out_dir}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Universal Live2D chroma-key matting & auto-landmark splitter")
    parser.add_argument("--add-raised-arms", action="store_true", help="Standalone mode: extract & splice raised arms into existing model rig.json")
    parser.add_argument("--split-arm-joints", action="store_true", help="Standalone mode: split arm_R & arm_L into 3-segment articulated joints (upper + forearm + hand + optional hand_open)")
    parser.add_argument("--raw-arms", default=None, help="Path to raw_arms_raised.png (used with --add-raised-arms or --split-arm-joints)")
    parser.add_argument("--model-dir", default=None, help="Existing model directory containing rig.json & parts/ (used with --add-raised-arms or --split-arm-joints)")
    parser.add_argument("--verify-out", default=None, help="Optional output PNG path for verification sheet")
    parser.add_argument("--raw-dir", default=None, help="Directory with NB3 #FF00FF raw PNG layers")
    parser.add_argument("--out-dir", default=None, help="Output model directory (will create parts/ and rig.json)")
    parser.add_argument("--verify-dir", default=None, help="Optional directory to emit verify_universal.png")
    parser.add_argument("--name", default="Custom NB3 Live2D", help="Display name in rig.json")
    parser.add_argument("--src-prefix", default="./model/parts", help="Relative URL prefix for parts in rig.json")
    args = parser.parse_args()

    if args.split_arm_joints:
        if not args.model_dir:
            parser.error("--split-arm-joints requires --model-dir")
        split_arm_into_joints(
            model_dir=Path(args.model_dir),
            verify_out=Path(args.verify_out) if args.verify_out else None,
            raw_arms_raised_path=Path(args.raw_arms) if args.raw_arms else None,
        )
        return

    if args.add_raised_arms:
        if not args.raw_arms or not args.model_dir:
            parser.error("--add-raised-arms requires --raw-arms and --model-dir")
        add_raised_arms_to_model(
            raw_arms_path=Path(args.raw_arms),
            model_dir=Path(args.model_dir),
            verify_out=Path(args.verify_out) if args.verify_out else None,
        )
        return

    if not args.raw_dir or not args.out_dir:
        parser.error("Full rig processing requires --raw-dir and --out-dir")

    process_rig(
        raw_dir=Path(args.raw_dir),
        out_dir=Path(args.out_dir),
        verify_dir=Path(args.verify_dir) if args.verify_dir else None,
        model_name=args.name,
        src_prefix=args.src_prefix,
    )


if __name__ == "__main__":
    main()
