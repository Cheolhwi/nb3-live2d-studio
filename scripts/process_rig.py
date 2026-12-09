#!/usr/bin/env python3
"""
Nano Banana 3 -> Commercial 45-Part Live2D Rig Processor
- Pure magenta (#FF00FF) chroma-key matting with mathematical background color unmixing & edge despill
- Full-resolution (2K) facial micro-part separation (7-layer Jelly Eyes x2 + AI-inpainted complete irises + 6-layer AIUEO/VBridger Mouth + dynamic neck shadow + dangling earring)
- Clean 2x Lanczos downsample onto canonical 876x1168 Live2D rig canvas with padding to prevent WebGL linear-sampling bleed
- Emits public/model/parts/*.png, public/model/rig.json, and visual QA verification composites
"""

import json
import math
import os
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "assets" / "raw"
VERIFY_DIR = ROOT / "assets" / "verify"
OUT_MODEL_DIR = ROOT / "public" / "model"
OUT_PARTS_DIR = OUT_MODEL_DIR / "parts"

SCALE = 2  # 1752x2336 -> 876x1168 canonical canvas


def dilate_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast pure-NumPy 2D binary dilation (square structuring element)."""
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
    """Fast pure-NumPy 2D binary erosion."""
    return ~dilate_bool(~mask, radius)


def close_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return erode_bool(dilate_bool(mask, radius), radius)


def keep_large_components(mask: np.ndarray, min_area: int = 20) -> np.ndarray:
    """Remove isolated tiny noise specs using 8-connected BFS."""
    H, W = mask.shape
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


def matte_magenta(path: Path, m_low: float = 26.0, m_high: float = 195.0, edge_radius: int = 5) -> np.ndarray:
    """
    Convert a #FF00FF chroma-key RGB image to straight-alpha RGBA (uint8 HxWx4)
    using core background detection + edge-band mathematical background color unmixing + magenta despill.
    Preserves pastel pink clothing/hair while cleanly removing magenta fringes around white & dark outlines.
    """
    rgb = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Magenta excess: pure #FF00FF has m=255; pastel pink has m <= 20; white/mint/brown have m <= 5
    m = np.minimum(r, b) - g
    rb_diff = np.abs(r - b)

    core_bg = (m > m_high) & (r > 195.0) & (b > 195.0) & (g < 75.0) & (rb_diff < 55.0)
    edge_zone = dilate_bool(core_bg, edge_radius) & (~core_bg)

    alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    alpha[core_bg] = 0.0

    # Soft alpha estimation strictly within the boundary transition band
    in_ramp = edge_zone & (m > m_low) & (rb_diff < 110.0)
    a_est = 1.0 - np.clip((m[in_ramp] - m_low) / (255.0 - m_low), 0.0, 1.0)
    # Slight smoothstep sharpening to suppress JPEG ringing halos
    a_est = np.where(a_est < 0.06, 0.0, a_est)
    alpha[in_ramp] = a_est

    # Mathematical color unmixing: C_obs = a * C_fg + (1 - a) * (255, 0, 255)
    out_rgb = rgb.copy()
    semi = in_ramp & (alpha > 0.01) & (alpha < 0.995)
    if np.any(semi):
        a_s = alpha[semi]
        inv_a = 1.0 / np.maximum(a_s, 0.12)
        bg_w = 1.0 - a_s
        r_fg = np.clip((r[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)
        g_fg = np.clip((g[semi]) * inv_a, 0.0, 255.0)
        b_fg = np.clip((b[semi] - bg_w * 255.0) * inv_a, 0.0, 255.0)

        # Despill residual magenta tint on boundary pixels without touching true red/pink warmth
        min_rb = np.minimum(r_fg, b_fg)
        excess = np.maximum(0.0, min_rb - g_fg - 14.0)
        r_fg = np.clip(r_fg - excess * 0.65, 0.0, 255.0)
        b_fg = np.clip(b_fg - excess * 0.85, 0.0, 255.0)

        out_rgb[semi, 0] = r_fg
        out_rgb[semi, 1] = g_fg
        out_rgb[semi, 2] = b_fg

    # Also softly despill opaque 1px rim pixels touching edge_zone that caught JPEG chroma bleed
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


def mask_region(rgba: np.ndarray, cond_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgba)
    out[cond_mask] = rgba[cond_mask]
    return out


def split_lr(rgba: np.ndarray, mid_x: int):
    H, W = rgba.shape[:2]
    xs = np.arange(W)[None, :]
    right_part = mask_region(rgba, np.broadcast_to(xs < mid_x, (H, W)))
    left_part = mask_region(rgba, np.broadcast_to(xs >= mid_x, (H, W)))
    return right_part, left_part


def extract_nose_from_diff(master_rgba: np.ndarray, face_rgba: np.ndarray) -> np.ndarray:
    """
    Extract crisp subtle anime nose dot/shadow by comparing master_front vs clean face_base
    in the exact nose window (x in [862..890], y in [538..564]).
    """
    H, W = master_rgba.shape[:2]
    out = np.zeros((H, W, 4), dtype=np.uint8)
    y0, y1, x0, x1 = 538, 565, 862, 890
    m_patch = master_rgba[y0:y1, x0:x1, :3].astype(np.float32)
    f_patch = face_rgba[y0:y1, x0:x1, :3].astype(np.float32)

    m_lum = 0.299 * m_patch[:, :, 0] + 0.587 * m_patch[:, :, 1] + 0.114 * m_patch[:, :, 2]
    f_lum = 0.299 * f_patch[:, :, 0] + 0.587 * f_patch[:, :, 1] + 0.114 * f_patch[:, :, 2]
    # Keep pixels distinctly darker than bare skin (the subtle nose shadow dot)
    darkness = f_lum - m_lum
    mask = darkness > 14.0
    mask = keep_large_components(mask, min_area=4)
    if not np.any(mask):
        # Fallback: tiny crisp soft anime nose dot at (876, 550)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = np.hypot((xx - 876.0) / 3.5, (yy - 550.0) / 4.5)
        a = np.clip((1.0 - d) * 190.0, 0, 255).astype(np.uint8)
        out[y0:y1, x0:x1, 0] = 165
        out[y0:y1, x0:x1, 1] = 112
        out[y0:y1, x0:x1, 2] = 104
        out[y0:y1, x0:x1, 3] = a
        return out

    alpha = np.clip((darkness - 10.0) * 6.5, 0.0, 255.0).astype(np.uint8)
    alpha[~mask] = 0
    out[y0:y1, x0:x1, :3] = master_rgba[y0:y1, x0:x1, :3]
    out[y0:y1, x0:x1, 3] = alpha
    return out


def split_commercial_eye_v2(
    features_rgba: np.ndarray,
    iris_only_rgba: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
):
    """
    Improved 7-layer Eye Jelly splitter at 2K resolution:
    - Uses AI-inpainted complete iris_only_rgba directly for seamless unbroken iris!
    - Extracts main/sub specular highlights from features_rgba inside iris mask
    - Separates eyelid crease by connected-component geometry above upper lash
    - Extracts hole-free upper/lower lashes using luminance + morphological closing
    - Synthesizes clean noise-free sclera Stencil mask spanning between upper and lower lash contours
    """
    H, W = features_rgba.shape[:2]
    f_sub = features_rgba[y0:y1, x0:x1]
    i_sub = iris_only_rgba[y0:y1, x0:x1]
    sh, sw = f_sub.shape[:2]

    fr = f_sub[:, :, 0].astype(np.float32)
    fg = f_sub[:, :, 1].astype(np.float32)
    fb = f_sub[:, :, 2].astype(np.float32)
    fa = f_sub[:, :, 3]
    lum = 0.299 * fr + 0.587 * fg + 0.114 * fb
    sat = np.maximum(np.maximum(fr, fg), fb) - np.minimum(np.minimum(fr, fg), fb)

    iris_mask = i_sub[:, :, 3] > 80
    i_ys, i_xs = np.where(iris_mask)
    cx = float(i_xs.mean()) if len(i_xs) else sw / 2.0
    cy = float(i_ys.mean()) if len(i_ys) else sh / 2.0
    rx = max(18.0, (i_xs.max() - i_xs.min()) * 0.52) if len(i_xs) else 28.0
    ry = max(18.0, (i_ys.max() - i_ys.min()) * 0.52) if len(i_ys) else 28.0

    yy, xx = np.mgrid[0:sh, 0:sw]

    # 1. Highlights extracted from features_rgba strictly inside iris region
    iris_inner = erode_bool(iris_mask, 1)
    # Main specular highlight: bright near-white spots inside iris (typically upper-left & small dot)
    hl_main_mask = iris_inner & (fa > 100) & (lum > 228.0) & (sat < 42.0) & (yy < cy + ry * 0.45)
    # Sub highlight: luminous mint/cream crescent in lower half of iris
    hl_sub_mask = (
        iris_inner & (fa > 100) & (~hl_main_mask) &
        (yy >= cy + ry * 0.12) & (lum > 188.0) & ((fg > 195.0) | (lum > 215.0))
    )

    # 2. Separate eyelashes & eyelid crease from eye interior
    # Iris pixels are teal/mint or inside iris_mask; lashes are dark brown/warm/black outside iris
    iris_eroded = erode_bool(iris_mask, 2)
    is_iris_teal = iris_mask & (lum > 78.0) & ((fg - fr > 4.0) | (fb - fr > 4.0) | (lum > 175.0))
    is_white_sclera = (fa > 80) & (lum > 205.0) & (sat < 42.0) & (~iris_mask)
    is_dark_or_warm_lash = (
        (fa > 35) &
        (~is_white_sclera) &
        (~is_iris_teal) &
        (
            ((lum < 138.0) & (~iris_eroded)) |
            ((lum < 185.0) & (fr > fb + 14.0) & (~iris_mask)) |
            ((yy < cy - ry * 0.62) & (lum < 175.0)) |
            ((yy > cy + ry * 0.72) & (lum < 185.0))
        )
    )
    # Never let upper lash grab dark inner iris/pupil rim below the upper lash arch
    pupil_protect = (np.hypot((xx - cx) / (rx * 0.88), (yy - cy) / (ry * 0.78)) < 1.0) & (yy > cy - ry * 0.62)
    is_dark_or_warm_lash = is_dark_or_warm_lash & (~pupil_protect)
    # Morphologically close tiny 1px highlight gaps inside upper lashes
    lash_closed = close_bool(is_dark_or_warm_lash, 1) & (fa > 25)
    lash_clean = keep_large_components(lash_closed, min_area=12)

    # 3. Separate eyelid crease, upper lash, and lower lash cleanly
    # Thick upper lash spine has lum < 95; double-eyelid crease sits cleanly above it (thinner & lighter/warmer)
    thick_upper_spine = lash_clean & (lum < 102.0) & (yy < cy + ry * 0.15)
    crease_mask = np.zeros((sh, sw), dtype=bool)
    upper_lash_mask = np.zeros((sh, sw), dtype=bool)
    lower_lash_mask = np.zeros((sh, sw), dtype=bool)

    for col in range(sw):
        spine_ys = np.where(thick_upper_spine[:, col])[0]
        if len(spine_ys) > 0:
            # Walk upward from thick lash spine until hitting a transparent gap (fa < 90);
            # any lash_clean pixels above that gap belong to the double eyelid crease!
            y_cur = int(spine_ys.min()) - 1
            while y_cur >= 0 and fa[y_cur, col] >= 90:
                y_cur -= 1
            for row in range(0, max(0, y_cur)):
                if lash_clean[row, col]:
                    crease_mask[row, col] = True

    # Remove tiny specks from crease_mask
    crease_mask = keep_large_components(crease_mask, min_area=10)
    remaining_lash = lash_clean & (~crease_mask)

    for row in range(sh):
        for col in range(sw):
            if not remaining_lash[row, col]:
                continue
            if row >= cy + ry * 0.52 and abs(col - cx) < rx * 1.45:
                lower_lash_mask[row, col] = True
            else:
                upper_lash_mask[row, col] = True
    lower_lash_mask = keep_large_components(lower_lash_mask, min_area=10)
    upper_lash_mask = keep_large_components(upper_lash_mask, min_area=20)

    # 4. Synthesize ultra-clean Sclera (Eye White) Stencil Mask
    # Combine actual white sclera + iris interior, restrict to largest connected component so zero stray dots
    eye_interior = keep_large_components(close_bool(is_white_sclera | iris_mask, 2), min_area=150)
    # Fill vertical columns inside eye_interior, extending 2px under lashes so zero seam between sclera & lash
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
            # Soft cool eyelid shadow along top 38% of sclera
            shadow = max(0.0, 1.0 - t / 0.38)
            sclera_sub[row, col, 0] = int(round(253 - shadow * 26))
            sclera_sub[row, col, 1] = int(round(252 - shadow * 24))
            sclera_sub[row, col, 2] = int(round(255 - shadow * 10))
            sclera_sub[row, col, 3] = 210 if (row == top_y or row == bot_y) else 255

    # Smooth sclera alpha edges slightly for crisp anti-aliased Stencil mask
    sclera_img = Image.fromarray(sclera_sub, "RGBA")
    s_alpha = sclera_img.split()[3].filter(ImageFilter.GaussianBlur(radius=0.6))
    sclera_sub[:, :, 3] = np.array(s_alpha)

    # Assemble full-canvas RGBA layers
    def place(sub_rgba):
        full = np.zeros((H, W, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = sub_rgba
        return full

    def place_from_mask(mask, alpha_scale=1.0):
        sub = np.zeros((sh, sw, 4), dtype=np.uint8)
        sub[mask] = f_sub[mask]
        if alpha_scale != 1.0:
            sub[mask, 3] = np.clip(sub[mask, 3].astype(np.float32) * alpha_scale, 0, 255).astype(np.uint8)
        return place(sub)

    iris_full = np.zeros((H, W, 4), dtype=np.uint8)
    iris_full[y0:y1, x0:x1] = i_sub

    return {
        "sclera": place(sclera_sub),
        "iris": iris_full,
        "highlight_main": place_from_mask(hl_main_mask, 1.0),
        "highlight_sub": place_from_mask(hl_sub_mask, 0.85),
        "lashes_upper": place_from_mask(upper_lash_mask, 1.0),
        "lashes_lower": place_from_mask(lower_lash_mask, 1.0),
        "crease": place_from_mask(crease_mask, 1.0),
        "center": [(x0 + cx) / W, (y0 + cy) / H],
    }


def split_commercial_open_mouth_v2(expr_alt_rgba: np.ndarray, x0: int = 825, x1: int = 928, y0: int = 568, y1: int = 642):
    """
    Improved 4-layer open mouth splitter at 2K resolution:
    - mouth_cavity: filled solid silhouette (zero holes) as Stencil Mask
    - mouth_teeth: upper white teeth band
    - mouth_tongue: lower warm pink tongue
    - mouth_lip_open: continuous outer contour + dark outline pixels (zero broken edges)
    """
    H, W = expr_alt_rgba.shape[:2]
    sub = expr_alt_rgba[y0:y1, x0:x1]
    sh, sw = sub.shape[:2]
    r = sub[:, :, 0].astype(np.float32)
    g = sub[:, :, 1].astype(np.float32)
    b = sub[:, :, 2].astype(np.float32)
    a = sub[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    fg = keep_large_components(a > 40, min_area=50)
    ys, xs = np.where(fg)
    my_min, my_max = int(ys.min()), int(ys.max())
    my_mid = (my_min + my_max) * 0.5

    # Fill vertical interior so cavity is 100% solid Stencil mask
    cavity_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    filled_mask = np.zeros((sh, sw), dtype=bool)
    for col in range(sw):
        c_ys = np.where(fg[:, col])[0]
        if len(c_ys) < 2:
            continue
        filled_mask[int(c_ys.min()):int(c_ys.max()) + 1, col] = True

    # Base deep warm rose-maroon interior for cavity
    cavity_sub[filled_mask, 0] = 166
    cavity_sub[filled_mask, 1] = 74
    cavity_sub[filled_mask, 2] = 88
    cavity_sub[filled_mask, 3] = 255
    # Preserve original smooth anti-aliased alpha along outer edge
    outer_ring = filled_mask & (~erode_bool(filled_mask, 2))
    cavity_sub[outer_ring, 3] = np.maximum(a[outer_ring], 180)

    # Teeth: bright neutral white pixels in upper 42% of mouth
    teeth_mask = fg & (lum > 198.0) & (sat < 52.0) & (np.arange(sh)[:, None] <= my_min + (my_max - my_min) * 0.42)
    teeth_mask = keep_large_components(teeth_mask, min_area=12)

    # Lip outline: strictly crisp 3px outer perimeter border ring + very dark corner outline (never covers teeth!)
    border_ring = filled_mask & (~erode_bool(filled_mask, 3))
    dark_outline = fg & (lum < 112.0) & (~teeth_mask)
    lip_mask = (border_ring | dark_outline) & filled_mask & (~teeth_mask)

    # Tongue: warm lighter pink interior in lower 68% of mouth (excluding outline & teeth)
    tongue_mask = (
        fg & (~lip_mask) & (~teeth_mask) &
        (np.arange(sh)[:, None] >= my_min + (my_max - my_min) * 0.30) &
        (r > 195.0) & (g > 110.0)
    )
    tongue_mask = keep_large_components(close_bool(tongue_mask, 1), min_area=20)

    # Keep original deeper throat shading inside cavity where neither teeth/tongue/lip
    throat_mask = fg & (~lip_mask) & (~teeth_mask) & (~tongue_mask)
    cavity_sub[throat_mask, :3] = sub[throat_mask, :3]

    def place(arr_sub):
        full = np.zeros((H, W, 4), dtype=np.uint8)
        full[y0:y1, x0:x1] = arr_sub
        return full

    teeth_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    teeth_sub[teeth_mask] = sub[teeth_mask]
    teeth_sub[teeth_mask, 0] = np.clip(teeth_sub[teeth_mask, 0].astype(int) + 8, 0, 255)
    teeth_sub[teeth_mask, 1] = np.clip(teeth_sub[teeth_mask, 1].astype(int) + 8, 0, 255)
    teeth_sub[teeth_mask, 2] = np.clip(teeth_sub[teeth_mask, 2].astype(int) + 10, 0, 255)

    tongue_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    tongue_sub[tongue_mask] = sub[tongue_mask]

    lip_sub = np.zeros((sh, sw, 4), dtype=np.uint8)
    lip_sub[lip_mask] = sub[lip_mask]
    # Keep outer lip outline crisp dark warm-brown/rose so it frames the teeth & cavity cleanly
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


def build_neck_shadow(body_inner_rgba: np.ndarray, ncx: int = 876, ncy: int = 678, nrx: int = 68, nry: int = 38) -> np.ndarray:
    """Procedurally generate soft curved jaw shadow clipped onto body_inner neck."""
    H, W = body_inner_rgba.shape[:2]
    out = np.zeros((H, W, 4), dtype=np.uint8)
    y0, y1 = max(0, ncy - nry - 6), min(H, ncy + nry + 6)
    x0, x1 = max(0, ncx - nrx - 6), min(W, ncx + nrx + 6)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot((xx - ncx) / float(nrx), (yy - ncy) / float(nry))
    skin = (body_inner_rgba[y0:y1, x0:x1, 3] > 120) & (body_inner_rgba[y0:y1, x0:x1, 0] > 165)
    valid = skin & (d < 1.0)
    falloff = np.power(np.clip(1.0 - d, 0.0, 1.0), 1.55)
    out[y0:y1, x0:x1, 0] = 138
    out[y0:y1, x0:x1, 1] = 88
    out[y0:y1, x0:x1, 2] = 112
    a = np.round(falloff * 115.0).astype(np.uint8)
    a[~valid] = 0
    out[y0:y1, x0:x1, 3] = a
    return out


def downsample_2x(rgba: np.ndarray) -> np.ndarray:
    """Premultiplied-alpha Lanczos 2x downsample so semi-transparent borders stay 100% fringe-free."""
    H, W = rgba.shape[:2]
    tW, tH = W // SCALE, H // SCALE
    arr = rgba.astype(np.float32)
    a = arr[:, :, 3:4] / 255.0
    pm = np.zeros_like(arr)
    pm[:, :, :3] = arr[:, :, :3] * a
    pm[:, :, 3] = arr[:, :, 3]

    # Downsample each channel cleanly with PIL Lanczos
    out_pm = np.zeros((tH, tW, 4), dtype=np.float32)
    for c in range(4):
        ch_img = Image.fromarray(np.clip(np.round(pm[:, :, c]), 0, 255).astype(np.uint8), "L")
        out_pm[:, :, c] = np.array(ch_img.resize((tW, tH), Image.Resampling.LANCZOS), dtype=np.float32)

    out_a = out_pm[:, :, 3:4] / 255.0
    out = np.zeros((tH, tW, 4), dtype=np.uint8)
    valid = out_a[:, :, 0] > 0.004
    out[valid, :3] = np.clip(np.round(out_pm[valid, :3] / out_a[valid]), 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(np.round(out_pm[:, :, 3]), 0, 255).astype(np.uint8)
    return out


def crop_and_save(rgba_2x: np.ndarray, part_id: str, pad: int = 8):
    """Downsample 2x, find tight alpha bbox, add padding, save PNG, return rig metadata."""
    small = downsample_2x(rgba_2x)
    H, W = small.shape[:2]
    ys, xs = np.where(small[:, :, 3] > 6)
    if len(xs) == 0:
        x0, y0, x1, y1 = 0, 0, 1, 1
        raw_box = {"x": 0, "y": 0, "w": 1, "h": 1}
    else:
        rx0, ry0, rx1, ry1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        raw_box = {"x": rx0, "y": ry0, "w": rx1 - rx0 + 1, "h": ry1 - ry0 + 1}
        x0 = max(0, rx0 - pad)
        y0 = max(0, ry0 - pad)
        x1 = min(W - 1, rx1 + pad)
        y1 = min(H - 1, ry1 + pad)

    crop = small[y0:y1 + 1, x0:x1 + 1]
    out_path = OUT_PARTS_DIR / f"{part_id}.png"
    Image.fromarray(crop, "RGBA").save(out_path, optimize=True)
    return {
        "src": f"./model/parts/{part_id}.png",
        "bounds": {"x": x0, "y": y0, "w": int(crop.shape[1]), "h": int(crop.shape[0])},
        "rawBox": raw_box,
    }


def main():
    OUT_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_PARTS_DIR.glob("*.png"):
        old.unlink()

    print("1/4 Matting all 18 Nano Banana 3 #FF00FF chroma-key layers at native 2K...")
    master = matte_magenta(RAW_DIR / "master_front.png")
    tail = matte_magenta(RAW_DIR / "tail.png")
    back_hair = matte_magenta(RAW_DIR / "back_hair.png")
    arms_sleeves = matte_magenta(RAW_DIR / "arms_sleeves.png")
    body_inner = matte_magenta(RAW_DIR / "body_inner.png")
    jacket_torso = matte_magenta(RAW_DIR / "jacket_torso.png")
    camera_strap = matte_magenta(RAW_DIR / "camera_strap.png")
    hip_bag_plush = matte_magenta(RAW_DIR / "hip_bag_plush.png")
    kemono_ears = matte_magenta(RAW_DIR / "kemono_ears.png")
    ears_human_earring = matte_magenta(RAW_DIR / "ears_human_earring.png")
    face_base = matte_magenta(RAW_DIR / "face_base.png")
    hair_bangs = matte_magenta(RAW_DIR / "hair_bangs.png")
    hair_sides = matte_magenta(RAW_DIR / "hair_sides.png")
    features_neutral = matte_magenta(RAW_DIR / "features_neutral.png", m_low=24.0)
    eyes_iris_only = matte_magenta(RAW_DIR / "eyes_iris_only.png", m_low=24.0)
    expr_alt = matte_magenta(RAW_DIR / "expr_alt.png", m_low=24.0)
    mouth_pout = matte_magenta(RAW_DIR / "mouth_pout.png", m_low=24.0)
    eyes_starry = matte_magenta(RAW_DIR / "eyes_starry.png", m_low=24.0)

    H2, W2 = master.shape[:2]  # 2336, 1752
    MID2 = W2 // 2             # 876
    W, H = W2 // SCALE, H2 // SCALE  # 876, 1168

    # Save clean matted canonical master_front.png at 876x1168
    Image.fromarray(downsample_2x(master), "RGBA").save(OUT_MODEL_DIR / "master_front.png", optimize=True)

    print("2/4 Splitting symmetrical pairs, 7-layer Jelly Eyes, 6-layer AIUEO Mouth & procedural parts...")
    yy2, xx2 = np.mgrid[0:H2, 0:W2]

    arm_R, arm_L = split_lr(arms_sleeves, MID2)
    kemono_ear_R, kemono_ear_L = split_lr(kemono_ears, MID2)
    hair_side_R, hair_side_L = split_lr(hair_sides, MID2)
    starry_R, starry_L = split_lr(eyes_starry, MID2)

    # Human ears (y <= 582) + dangling green heart earring (y > 582 on right side)
    ear_R = mask_region(ears_human_earring, (xx2 < MID2) & (yy2 <= 584))
    ear_L = mask_region(ears_human_earring, (xx2 >= MID2) & (yy2 <= 584))
    earring_R = mask_region(ears_human_earring, (xx2 < MID2) & (yy2 > 584))

    # Eyebrows (y in [410..448])
    brow_R = mask_region(features_neutral, (xx2 < MID2) & (yy2 >= 410) & (yy2 <= 448))
    brow_L = mask_region(features_neutral, (xx2 >= MID2) & (yy2 >= 410) & (yy2 <= 448))

    # Nose from master_front vs face_base diff
    nose = extract_nose_from_diff(master, face_base)

    # Dynamic neck shadow clipped to body_inner
    neck_shadow = build_neck_shadow(body_inner)

    # 7-layer Jelly Eyes (R = viewer's left x<876, L = viewer's right x>=876)
    eye_R = split_commercial_eye_v2(features_neutral, eyes_iris_only, 720, MID2, 452, 540)
    eye_L = split_commercial_eye_v2(features_neutral, eyes_iris_only, MID2, 1032, 452, 540)

    # Closed smile eyes from expr_alt (y in [460..530])
    eye_R_closed = mask_region(expr_alt, (xx2 < MID2) & (yy2 >= 460) & (yy2 <= 530))
    eye_L_closed = mask_region(expr_alt, (xx2 >= MID2) & (yy2 >= 460) & (yy2 <= 530))

    # Closed neutral mouth: combine master_front vs face_base diff so the delicate center smile line is 100% continuous
    mouth_closed = np.zeros_like(features_neutral)
    my0, my1, mx0, mx1 = 588, 616, 840, 912
    m_patch = master[my0:my1, mx0:mx1, :3].astype(np.float32)
    f_patch = face_base[my0:my1, mx0:mx1, :3].astype(np.float32)
    m_lum = 0.299 * m_patch[:, :, 0] + 0.587 * m_patch[:, :, 1] + 0.114 * m_patch[:, :, 2]
    f_lum = 0.299 * f_patch[:, :, 0] + 0.587 * f_patch[:, :, 1] + 0.114 * f_patch[:, :, 2]
    diff_m = f_lum - m_lum
    mc_alpha = np.clip((diff_m - 12.0) * 5.2, 0.0, 255.0).astype(np.uint8)
    mc_mask = keep_large_components(mc_alpha > 20, min_area=6)
    mc_alpha[~mc_mask] = 0
    mouth_closed[my0:my1, mx0:mx1, :3] = master[my0:my1, mx0:mx1, :3]
    mouth_closed[my0:my1, mx0:mx1, 3] = mc_alpha

    # 4-layer open mouth from expr_alt
    open_mouth = split_commercial_open_mouth_v2(expr_alt)

    print("3/4 Cropping, downsampling 2x, and exporting 45 Live2D part textures...")
    raw_parts = [
        ("tail", tail, 12),
        ("back_hair", back_hair, 12),
        ("arm_R", arm_R, 10),
        ("arm_L", arm_L, 10),
        ("body_inner", body_inner, 8),
        ("neck_shadow", neck_shadow, 6),
        ("jacket_torso", jacket_torso, 10),
        ("hip_bag_plush", hip_bag_plush, 10),
        ("camera_strap", camera_strap, 10),
        ("kemono_ear_R", kemono_ear_R, 10),
        ("kemono_ear_L", kemono_ear_L, 10),
        ("ear_R", ear_R, 6),
        ("ear_L", ear_L, 6),
        ("earring_R", earring_R, 6),
        ("face_base", face_base, 10),
        ("nose", nose, 4),
        ("eye_R_sclera", eye_R["sclera"], 6),
        ("eye_L_sclera", eye_L["sclera"], 6),
        ("eye_R_iris", eye_R["iris"], 6),
        ("eye_L_iris", eye_L["iris"], 6),
        ("eye_R_highlight_sub", eye_R["highlight_sub"], 4),
        ("eye_L_highlight_sub", eye_L["highlight_sub"], 4),
        ("eye_R_highlight_main", eye_R["highlight_main"], 4),
        ("eye_L_highlight_main", eye_L["highlight_main"], 4),
        ("eye_R_starry", starry_R, 6),
        ("eye_L_starry", starry_L, 6),
        ("eye_R_lashes_lower", eye_R["lashes_lower"], 4),
        ("eye_L_lashes_lower", eye_L["lashes_lower"], 4),
        ("eye_R_lashes_upper", eye_R["lashes_upper"], 6),
        ("eye_L_lashes_upper", eye_L["lashes_upper"], 6),
        ("eye_R_closed", eye_R_closed, 6),
        ("eye_L_closed", eye_L_closed, 6),
        ("mouth_cavity", open_mouth["cavity"], 6),
        ("mouth_tongue", open_mouth["tongue"], 6),
        ("mouth_teeth", open_mouth["teeth"], 4),
        ("mouth_lip_open", open_mouth["lip_open"], 6),
        ("mouth_pout", mouth_pout, 6),
        ("mouth_closed", mouth_closed, 6),
        ("brow_R", brow_R, 6),
        ("brow_L", brow_L, 6),
        ("hair_side_R", hair_side_R, 10),
        ("hair_side_L", hair_side_L, 10),
        ("hair_bangs", hair_bangs, 10),
    ]

    saved = {}
    for pid, arr, pad in raw_parts:
        saved[pid] = crop_and_save(arr, pid, pad=pad)

    # Key anatomical pivots on canonical 876x1168 canvas
    fb = saved["face_base"]["rawBox"]
    mb = saved["mouth_closed"]["rawBox"]
    mouth_center = [(mb["x"] + mb["w"] / 2.0) / W, (mb["y"] + mb["h"] / 2.0) / H]
    head_pivot = [0.5, (fb["y"] + fb["h"] - 4) / H]  # exact chin/neck junction (~330/1168)
    neck_pivot = [0.5, 385.0 / H]                    # base of neck/collarbone (~385/1168)

    # Helper to compute normalized pivot from 2K pixel coords
    def p2k(px, py):
        return [px / float(W2), py / float(H2)]

    parts_spec = [
        ("tail", "Fluffy Wolf Tail (3-Step)", "蓬松狼尾（三段摆锤）", "accessory", p2k(1050, 1620), 14, 12, None),
        ("back_hair", "Back Hair (3-Step)", "后发（三段摆锤）", "hair", p2k(876, 360), 16, 14, None),
        ("arm_R", "Right Puffy Sleeve & Hand", "右臂与蓬蓬袖", "body", p2k(590, 820), 12, 16, None),
        ("arm_L", "Left Puffy Sleeve & Hand", "左臂与蓬蓬袖", "body", p2k(1162, 820), 12, 16, None),
        ("body_inner", "Inner Crop Tee & Cargo Pants", "内搭躯干与工装裤", "body", neck_pivot, 16, 36, None),
        ("neck_shadow", "Dynamic Chin Shadow", "动态下颌颈影", "body", p2k(876, 678), 6, 4, "body_inner"),
        ("jacket_torso", "Streetwear Hoodie Jacket", "撞色机能连帽外套", "body", p2k(876, 800), 16, 16, None),
        ("hip_bag_plush", "Hip Pouch & Puppy Plush", "腰包与小狗挂件（布料物理）", "accessory", p2k(690, 1420), 10, 16, None),
        ("camera_strap", "Crossbody Strap & Retro Camera", "斜挎肩带与复古相机", "accessory", p2k(755, 760), 12, 16, None),
        ("kemono_ear_R", "Right Fluffy Wolf Ear", "右蓬松狼耳（弹簧物理）", "accessory", p2k(765, 295), 8, 8, None),
        ("kemono_ear_L", "Left Fluffy Wolf Ear", "左蓬松狼耳（弹簧物理）", "accessory", p2k(987, 295), 8, 8, None),
        ("ear_R", "Right Ear (Rear Parallax)", "右耳（反视差景深）", "head", p2k(735, 535), 4, 4, None),
        ("ear_L", "Left Ear (Rear Parallax)", "左耳（反视差景深）", "head", p2k(1018, 535), 4, 4, None),
        ("face_base", "Earless Face (4x4 Bezier)", "无耳脸部底模（四阶贝塞尔）", "head", head_pivot, 14, 14, None),
        ("nose", "Nose (+2.5D Parallax)", "鼻尖（高景深视差）", "face", p2k(876, 550), 2, 2, None),
        ("eye_R_sclera", "Right Sclera (Mask)", "右眼眼白（蒙版）", "face", eye_R["center"], 8, 4, None),
        ("eye_L_sclera", "Left Sclera (Mask)", "左眼眼白（蒙版）", "face", eye_L["center"], 8, 4, None),
        ("eye_R_iris", "Right Iris (Complete Oval)", "右眼完整虹膜（果冻物理）", "face", eye_R["center"], 6, 6, "eye_R_sclera"),
        ("eye_L_iris", "Left Iris (Complete Oval)", "左眼完整虹膜（果冻物理）", "face", eye_L["center"], 6, 6, "eye_L_sclera"),
        ("eye_R_highlight_sub", "Right Sub-Sparkle", "右眼薄荷次高光", "face", eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_sub", "Left Sub-Sparkle", "左眼薄荷次高光", "face", eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_highlight_main", "Right Jelly Highlight", "右眼果冻主高光", "face", eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_main", "Left Jelly Highlight", "左眼果冻主高光", "face", eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_starry", "Right Starry Overlay", "右眼星芒（星星眼）", "face", eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_starry", "Left Starry Overlay", "左眼星芒（星星眼）", "face", eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_lashes_lower", "Right Lower Lash", "右眼下睫毛", "face", eye_R["center"], 6, 2, None),
        ("eye_L_lashes_lower", "Left Lower Lash", "左眼下睫毛", "face", eye_L["center"], 6, 2, None),
        ("eye_R_lashes_upper", "Right Upper Lash & Fold", "右眼上睫毛与眼褶（路径变形）", "face", eye_R["center"], 8, 4, None),
        ("eye_L_lashes_upper", "Left Upper Lash & Fold", "左眼上睫毛与眼褶（路径变形）", "face", eye_L["center"], 8, 4, None),
        ("eye_R_closed", "Right Closed Smile", "右眼微笑闭眼", "face", eye_R["center"], 8, 4, None),
        ("eye_L_closed", "Left Closed Smile", "左眼微笑闭眼", "face", eye_L["center"], 8, 4, None),
        ("mouth_cavity", "Mouth Cavity (Mask)", "口腔内壁（蒙版）", "face", mouth_center, 8, 6, None),
        ("mouth_tongue", "Mouth Tongue", "舌头（蒙版裁剪）", "face", mouth_center, 6, 4, "mouth_cavity"),
        ("mouth_teeth", "Upper Teeth", "上排牙齿（蒙版裁剪）", "face", mouth_center, 6, 2, "mouth_cavity"),
        ("mouth_lip_open", "Open Lip Outline", "张口唇线（A/I/E）", "face", mouth_center, 8, 6, None),
        ("mouth_pout", "Rounded Pout O/U", "嘟嘴圆唇（O/U 专用）", "face", mouth_center, 6, 6, None),
        ("mouth_closed", "Closed Lip Line", "闭口微笑唇线", "face", mouth_center, 8, 4, None),
        ("brow_R", "Right Eyebrow (Path)", "右眉毛（三点曲线）", "face", p2k(792, 428), 8, 2, None),
        ("brow_L", "Left Eyebrow (Path)", "左眉毛（三点曲线）", "face", p2k(960, 428), 8, 2, None),
        ("hair_side_R", "Right Side Hair & Tuft", "右侧发与扎发（三段摆）", "hair", p2k(745, 290), 10, 14, None),
        ("hair_side_L", "Left Side Hair & Tuft", "左侧发与扎发（三段摆）", "hair", p2k(1008, 290), 10, 14, None),
        ("earring_R", "Heart Earring (Pendulum)", "爱心耳环（微摆物理）", "accessory", p2k(744, 592), 4, 6, None),
        ("hair_bangs", "Center Bangs & Crown", "中刘海与头顶发冠", "hair", p2k(876, 240), 14, 12, None),
    ]

    parts = []
    for z_idx, (pid, name, name_zh, group, pivot, cols, rows, clip_by) in enumerate(parts_spec):
        info = saved[pid]
        entry = {
            "id": pid,
            "name": name,
            "nameZh": name_zh,
            "group": group,
            "zIndex": z_idx,
            "pivot": pivot,
            "meshCols": cols,
            "meshRows": rows,
            "src": info["src"],
            "bounds": info["bounds"],
            "visible": True,
            "opacity": 1,
        }
        if clip_by:
            entry["clipBy"] = clip_by
        parts.append(entry)

    manifest = {
        "modelName": "Mint Kemono · NB3 Live2D Studio",
        "version": "1.0.0-nb3-43parts",
        "canvasWidth": W,
        "canvasHeight": H,
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": eye_L["center"],
        "eyeRCenter": eye_R["center"],
        "mouthCenter": mouth_center,
        "parts": parts,
    }

    with open(OUT_MODEL_DIR / "rig.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"4/4 Saved {len(parts)} Live2D parts & rig.json. Generating QA verification sheets...")
    build_verification_sheets(manifest, W, H)
    print("Done!")


def build_verification_sheets(manifest, W, H):
    parts_by_id = {p["id"]: p for p in manifest["parts"]}

    def render_combo(ids, shifts=None):
        shifts = shifts or {}
        canvas = Image.new("RGBA", (W, H), (24, 28, 42, 255))
        for pid in ids:
            p = parts_by_id[pid]
            im = Image.open(OUT_PARTS_DIR / f"{pid}.png").convert("RGBA")
            dx, dy = shifts.get(pid, (0, 0))
            canvas.alpha_composite(im, (p["bounds"]["x"] + dx, p["bounds"]["y"] + dy))
        return canvas

    neutral_ids = [
        "tail", "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "jacket_torso", "hip_bag_plush", "camera_strap",
        "kemono_ear_R", "kemono_ear_L", "ear_R", "ear_L",
        "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_highlight_sub", "eye_L_highlight_sub", "eye_R_highlight_main", "eye_L_highlight_main",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "mouth_closed", "brow_R", "brow_L",
        "hair_side_R", "hair_side_L", "earring_R", "hair_bangs",
    ]

    starry_open_ids = [
        "tail", "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "jacket_torso", "hip_bag_plush", "camera_strap",
        "kemono_ear_R", "kemono_ear_L", "ear_R", "ear_L",
        "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_starry", "eye_L_starry",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open",
        "brow_R", "brow_L", "hair_side_R", "hair_side_L", "earring_R", "hair_bangs",
    ]

    closed_pout_ids = [
        "tail", "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "jacket_torso", "hip_bag_plush", "camera_strap",
        "kemono_ear_R", "kemono_ear_L", "ear_R", "ear_L",
        "face_base", "nose",
        "eye_R_closed", "eye_L_closed", "mouth_pout",
        "brow_R", "brow_L", "hair_side_R", "hair_side_L", "earring_R", "hair_bangs",
    ]

    master_panel = Image.new("RGBA", (W, H), (24, 28, 42, 255))
    master_im = Image.open(OUT_MODEL_DIR / "master_front.png").convert("RGBA")
    master_panel.alpha_composite(master_im, (0, 0))

    p1 = render_combo(neutral_ids)
    p2 = render_combo(starry_open_ids, shifts={"tail": (18, -10), "hip_bag_plush": (-12, 4), "camera_strap": (8, 4)})
    p3 = render_combo(closed_pout_ids, shifts={"hair_side_R": (-8, 0), "hair_side_L": (8, 0)})

    # 2x2 grid scaled down nicely for fast visual inspection
    gw, gh = W // 2, H // 2
    grid = Image.new("RGB", (gw * 2, gh * 2), (16, 20, 30))
    panels = [
        (master_panel, 0, 0, "1. Master Front (Matted)"),
        (p1, gw, 0, "2. Neutral 45-Part Reassembly"),
        (p2, 0, gh, "3. Starry + Open Mouth + Shift"),
        (p3, gw, gh, "4. Closed Smile + Pout O"),
    ]
    draw = ImageDraw.Draw(grid)
    for im, ox, oy, label in panels:
        grid.paste(im.convert("RGB").resize((gw, gh), Image.Resampling.LANCZOS), (ox, oy))
        draw.rectangle([ox + 8, oy + 8, ox + 280, oy + 32], fill=(10, 14, 24))
        draw.text((ox + 14, oy + 14), label, fill=(140, 245, 220))
    grid.save(VERIFY_DIR / "verify_assembly.png")

    # Micro-parts zoomed grid
    micro_ids = [
        "eye_R_sclera", "eye_R_iris", "eye_R_highlight_main", "eye_R_highlight_sub",
        "eye_R_lashes_upper", "eye_R_lashes_lower", "eye_R_closed", "eye_R_starry",
        "brow_R", "nose", "ear_R", "earring_R",
        "mouth_cavity", "mouth_teeth", "mouth_tongue", "mouth_lip_open",
        "mouth_pout", "mouth_closed", "kemono_ear_R", "neck_shadow",
    ]
    cols_g, rows_g = 5, 4
    cell = 200
    mgrid = Image.new("RGB", (cols_g * cell, rows_g * cell), (28, 32, 46))
    mdraw = ImageDraw.Draw(mgrid)
    for idx, pid in enumerate(micro_ids):
        r_i, c_i = divmod(idx, cols_g)
        ox, oy = c_i * cell, r_i * cell
        # Checkerboard cell
        for cy in range(oy, oy + cell, 16):
            for cx in range(ox, ox + cell, 16):
                col_c = (44, 48, 64) if ((cx // 16 + cy // 16) % 2 == 0) else (32, 36, 50)
                mdraw.rectangle([cx, cy, min(cx + 15, ox + cell - 1), min(cy + 15, oy + cell - 1)], fill=col_c)
        im = Image.open(OUT_PARTS_DIR / f"{pid}.png").convert("RGBA")
        # Fit nicely inside 160x145
        scale = min(160.0 / max(1, im.width), 145.0 / max(1, im.height))
        nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
        im_r = im.resize((nw, nh), Image.Resampling.NEAREST if scale > 2.5 else Image.Resampling.LANCZOS)
        tmp = mgrid.crop((ox, oy, ox + cell, oy + cell)).convert("RGBA")
        tmp.alpha_composite(im_r, ((cell - nw) // 2, 26 + (160 - nh) // 2))
        mgrid.paste(tmp.convert("RGB"), (ox, oy))
        mdraw.rectangle([ox, oy, ox + cell, oy + 22], fill=(14, 18, 28))
        mdraw.text((ox + 6, oy + 5), f"{pid} ({im.width}x{im.height})", fill=(210, 240, 255))
    mgrid.save(VERIFY_DIR / "verify_micro_parts.png")


if __name__ == "__main__":
    main()
