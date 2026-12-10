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
    acc_back = load_optional(raw_dir, ["accessories_back", "tail"], target_size)
    acc_front = load_optional(raw_dir, ["accessories_front"], target_size)
    hip_bag_plush = load_optional(raw_dir, ["hip_bag_plush"], target_size)
    camera_strap = load_optional(raw_dir, ["camera_strap"], target_size)
    headgear = load_optional(raw_dir, ["headgear", "kemono_ears"], target_size)
    ears_human = load_optional(raw_dir, ["ears_human", "ears_human_earring"], target_size)
    hair_bangs = load_optional(raw_dir, ["hair_bangs"], target_size)
    hair_sides = load_optional(raw_dir, ["hair_sides"], target_size)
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
    kemono_ear_R, kemono_ear_L = split_lr(headgear, MID2) if headgear is not None else (None, None)
    hair_side_R, hair_side_L = split_lr(hair_sides, MID2) if hair_sides is not None else (None, None)
    starry_R, starry_L = split_lr(eyes_starry, MID2) if eyes_starry is not None else (None, None)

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

    # Smart headgear z-placement: animal ears extending ABOVE hair_bangs sit behind bangs;
    # hairclips/flowers pinned ON the bangs sit IN FRONT OF hair_bangs!
    bangs_bb = bbox_of(hair_bangs) if hair_bangs is not None else None
    hg_R_bb = bbox_of(kemono_ear_R) if has_content(kemono_ear_R) else None
    hg_L_bb = bbox_of(kemono_ear_L) if has_content(kemono_ear_L) else None
    hg_R_front = bool(bangs_bb and hg_R_bb and hg_R_bb[1] >= bangs_bb[1] + 6)
    hg_L_front = bool(bangs_bb and hg_L_bb and hg_L_bb[1] >= bangs_bb[1] + 6)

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
        ("kemono_ear_R", None if hg_R_front else kemono_ear_R, 10, "Right Headgear / Ear", "右侧头饰/兽耳", "accessory", auto_pivot(kemono_ear_R, 0.55, 0.85), 8, 8, None),
        ("kemono_ear_L", None if hg_L_front else kemono_ear_L, 10, "Left Headgear / Ear", "左侧头饰/兽耳", "accessory", auto_pivot(kemono_ear_L, 0.45, 0.85), 8, 8, None),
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
        ("hairpin_R", kemono_ear_R if hg_R_front else None, 10, "Right Hairpin / Flower", "右侧发饰/发花", "accessory", auto_pivot(kemono_ear_R, 0.5, 0.5), 6, 6, None),
        ("hairpin_L", kemono_ear_L if hg_L_front else None, 10, "Left Hairpin / Flower", "左侧发饰/发花", "accessory", auto_pivot(kemono_ear_L, 0.5, 0.5), 6, 6, None),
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

    if verify_dir is not None:
        verify_dir.mkdir(parents=True, exist_ok=True)
        # Render neutral reassembly vs matted master side-by-side
        p_by_id = {p["id"]: p for p in parts}
        skip_in_neutral = {
            "eye_R_closed", "eye_L_closed", "eye_R_starry", "eye_L_starry",
            "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open", "mouth_pout",
            "arm_R_raised", "arm_L_raised",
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
    parser.add_argument("--raw-arms", default=None, help="Path to raw_arms_raised.png (used with --add-raised-arms)")
    parser.add_argument("--model-dir", default=None, help="Existing model directory containing rig.json & parts/ (used with --add-raised-arms)")
    parser.add_argument("--verify-out", default=None, help="Optional output PNG path for verify_raised.png (used with --add-raised-arms)")
    parser.add_argument("--raw-dir", default=None, help="Directory with NB3 #FF00FF raw PNG layers")
    parser.add_argument("--out-dir", default=None, help="Output model directory (will create parts/ and rig.json)")
    parser.add_argument("--verify-dir", default=None, help="Optional directory to emit verify_universal.png")
    parser.add_argument("--name", default="Custom NB3 Live2D", help="Display name in rig.json")
    parser.add_argument("--src-prefix", default="./model/parts", help="Relative URL prefix for parts in rig.json")
    args = parser.parse_args()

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
