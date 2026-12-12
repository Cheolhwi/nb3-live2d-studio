"""Apple M5 Pro optimized Kimodo SOMA-RP-v1.1 motion denoiser and vectorized decoder.

Lossless architectural optimizations over stock kimodo_mlx.motion.MotionModel:
  - Mantra 1: batch=2 CFG ([text, uncond]) for unconstrained generation (33% fewer FLOPs)
    and unconstrained input_linear weight slicing (skips 369 zero constraint columns).
  - Mantra 2: Load-time precomputation of sinusoidal encodings, pre-transposed/pre-packed
    weights with persistent atomic .safetensors snapshot cache, precomputed heading token,
    per-step-count cached timestep embeddings + DDIM schedule tables, and once-per-request
    embed_text (single non-zero token 0 + broadcast bias).
  - Mantra 7: Metal fused LayerNorm (mx.fast.layer_norm), fused SDPA
    (mx.fast.scaled_dot_product_attention), @mx.compile fused erf-GELU + residual,
    100% GPU global_root_to_local_root / CFG / DDIM loop with zero GPU<->CPU syncs.
  - Vectorized NumPy post-decode replacing 2,700-iteration Python 6D->3x3 loops.
  - Precision abstraction ready for Phase 3 (fp32, bf16, q8, q4, mxfp4) via
    KIMODO_DENOISER_PRECISION env var or explicit constructor arg.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Literal, Optional

import mlx.core as mx
import numpy as np
from numpy.typing import NDArray

PrecisionMode = Literal["fp32", "bf16", "q8", "q4", "mxfp4"]
VALID_PRECISIONS: tuple[PrecisionMode, ...] = ("fp32", "bf16", "q8", "q4", "mxfp4")
DEFAULT_DENOISER_PRECISION: PrecisionMode = "q8"

TEXT_TOKENS = 50
HIDDEN = 1024
HEADS = 8
HEAD_DIM = HIDDEN // HEADS
LAYERS = 16
BASE_DIFFUSION_STEPS = 1000
INV_SQRT2 = 1.0 / math.sqrt(2.0)
ATTN_SCALE = 1.0 / math.sqrt(float(HEAD_DIM))

SOMA_PARENTS: tuple[int, ...] = (
    -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28,
)

_SNAPSHOT_FORMAT = "kimodo_m5_soma_denoiser_v1"

_SIMD_RES_BIAS_LN_SRC = """
uint row = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint sg = thread_index_in_simdgroup;
uint sid = simdgroup_index_in_threadgroup;
uint base = row * 1024;
uint idx0 = tid * 4;
float v0 = float(h[base + idx0])     + float(x[base + idx0])     + float(xb[idx0]);
float v1 = float(h[base + idx0 + 1]) + float(x[base + idx0 + 1]) + float(xb[idx0 + 1]);
float v2 = float(h[base + idx0 + 2]) + float(x[base + idx0 + 2]) + float(xb[idx0 + 2]);
float v3 = float(h[base + idx0 + 3]) + float(x[base + idx0 + 3]) + float(xb[idx0 + 3]);
float s = simd_sum(v0 + v1 + v2 + v3);
float sq = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
threadgroup float sg_s[8];
threadgroup float sg_sq[8];
if (sg == 0) {
    sg_s[sid] = s;
    sg_sq[sid] = sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sid == 0) {
    float ps = (sg < 8) ? sg_s[sg] : 0.0f;
    float psq = (sg < 8) ? sg_sq[sg] : 0.0f;
    float tot_s = simd_sum(ps);
    float tot_sq = simd_sum(psq);
    if (sg == 0) {
        float mean = tot_s * (1.0f / 1024.0f);
        float var = tot_sq * (1.0f / 1024.0f) - mean * mean;
        sg_s[0] = mean;
        sg_sq[0] = rsqrt(max(var, 0.0f) + 1e-5f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float mean = sg_s[0];
float inv = sg_sq[0];
out[base + idx0]     = T((v0 - mean) * inv * float(nw[idx0])     + float(nb[idx0]));
out[base + idx0 + 1] = T((v1 - mean) * inv * float(nw[idx0 + 1]) + float(nb[idx0 + 1]));
out[base + idx0 + 2] = T((v2 - mean) * inv * float(nw[idx0 + 2]) + float(nb[idx0 + 2]));
out[base + idx0 + 3] = T((v3 - mean) * inv * float(nw[idx0 + 3]) + float(nb[idx0 + 3]));
"""

_FUSED_QKV_SPLIT_SRC = """
uint gid = thread_position_in_grid.x;
uint total = B * S * 1024;
if (gid >= total) return;
uint d = gid & 127;
uint h_idx = (gid >> 7) & 7;
uint bs = gid >> 10;
uint s = bs % S;
uint b = bs / S;
uint c = (h_idx << 7) | d;
uint in_row = bs * 3072;
uint out_idx = (((b * 8 + h_idx) * S) + s) * 128 + d;
q_out[out_idx] = T(float(qkv[in_row + c])        + float(bias[c]));
k_out[out_idx] = T(float(qkv[in_row + 1024 + c]) + float(bias[1024 + c]));
v_out[out_idx] = T(float(qkv[in_row + 2048 + c]) + float(bias[2048 + c]));
"""

_FUSED_KV_SPLIT_SRC = """
uint gid = thread_position_in_grid.x;
uint total = B * S * 1024;
if (gid >= total) return;
uint d = gid & 127;
uint h_idx = (gid >> 7) & 7;
uint bs = gid >> 10;
uint s = bs % S;
uint b = bs / S;
uint c = (h_idx << 7) | d;
uint in_row = bs * 2048;
uint out_idx = (((b * 8 + h_idx) * S) + s) * 128 + d;
k_out[out_idx] = T(float(kv[in_row + c])        + float(bias[c]));
v_out[out_idx] = T(float(kv[in_row + 1024 + c]) + float(bias[1024 + c]));
"""

_FUSED_Q_TRANSPOSE_SRC = """
uint gid = thread_position_in_grid.x;
uint total = B * S * 1024;
if (gid >= total) return;
uint d = gid & 127;
uint h_idx = (gid >> 7) & 7;
uint bs = gid >> 10;
uint s = bs % S;
uint b = bs / S;
uint c = (h_idx << 7) | d;
uint out_idx = (((b * 8 + h_idx) * S) + s) * 128 + d;
q_out[out_idx] = T(float(q_in[bs * 1024 + c]) + float(bias[c]));
"""

_FUSED_BIAS_GELU_VEC4_SRC = """
uint tid = thread_position_in_grid.x;
uint base = tid * 4;
uint col = base % D;
#pragma unroll
for (uint k = 0; k < 4; ++k) {
    float v = float(x[base + k]) + float(b[col + k]);
    float ax = fabs(v) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_ax = 1.0f - poly * exp(-ax * ax);
    float erf_x = (v >= 0.0f) ? erf_ax : -erf_ax;
    out[base + k] = T(0.5f * v * (1.0f + erf_x));
}
"""

_SIMD_RES_BIAS_LN_KERNEL = mx.fast.metal_kernel(
    name="kimodo_simd_res_bias_ln_1024",
    input_names=["h", "x", "xb", "nw", "nb"],
    output_names=["out"],
    source=_SIMD_RES_BIAS_LN_SRC,
)
_FUSED_QKV_SPLIT_KERNEL = mx.fast.metal_kernel(
    name="kimodo_fused_qkv_bias_split_t",
    input_names=["qkv", "bias"],
    output_names=["q_out", "k_out", "v_out"],
    source=_FUSED_QKV_SPLIT_SRC,
)
_FUSED_KV_SPLIT_KERNEL = mx.fast.metal_kernel(
    name="kimodo_fused_kv_bias_split_t",
    input_names=["kv", "bias"],
    output_names=["k_out", "v_out"],
    source=_FUSED_KV_SPLIT_SRC,
)
_FUSED_Q_TRANSPOSE_KERNEL = mx.fast.metal_kernel(
    name="kimodo_fused_q_bias_t",
    input_names=["q_in", "bias"],
    output_names=["q_out"],
    source=_FUSED_Q_TRANSPOSE_SRC,
)
_FUSED_BIAS_GELU_KERNEL = mx.fast.metal_kernel(
    name="kimodo_fused_bias_gelu_vec4",
    input_names=["x", "b"],
    output_names=["out"],
    source=_FUSED_BIAS_GELU_VEC4_SRC,
)


def _fused_res_bias_ln(h: mx.array, x: mx.array, xb: mx.array, nw: mx.array, nb: mx.array) -> mx.array:
    rows = h.size // HIDDEN
    return _SIMD_RES_BIAS_LN_KERNEL(
        inputs=[h, x, xb, nw, nb],
        template=[("T", h.dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[h.dtype],
    )[0]


def _fused_qkv_bias_split(qkv: mx.array, bias: mx.array, b_sz: int, seq_len: int) -> tuple[mx.array, mx.array, mx.array]:
    total = b_sz * seq_len * HIDDEN
    q, k, v = _FUSED_QKV_SPLIT_KERNEL(
        inputs=[qkv, bias],
        template=[("T", qkv.dtype), ("B", b_sz), ("S", seq_len)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_sz, HEADS, seq_len, HEAD_DIM)] * 3,
        output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype],
    )
    return q, k, v


def _fused_kv_bias_split(kv: mx.array, bias: mx.array, b_sz: int, seq_len: int) -> tuple[mx.array, mx.array]:
    total = b_sz * seq_len * HIDDEN
    k, v = _FUSED_KV_SPLIT_KERNEL(
        inputs=[kv, bias],
        template=[("T", kv.dtype), ("B", b_sz), ("S", seq_len)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_sz, HEADS, seq_len, HEAD_DIM)] * 2,
        output_dtypes=[kv.dtype, kv.dtype],
    )
    return k, v


def _fused_q_bias_transpose(q_in: mx.array, bias: mx.array, b_sz: int, seq_len: int) -> mx.array:
    total = b_sz * seq_len * HIDDEN
    return _FUSED_Q_TRANSPOSE_KERNEL(
        inputs=[q_in, bias],
        template=[("T", q_in.dtype), ("B", b_sz), ("S", seq_len)],
        grid=(total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_sz, HEADS, seq_len, HEAD_DIM)],
        output_dtypes=[q_in.dtype],
    )[0]


def _fused_bias_gelu(x: mx.array, b: mx.array) -> mx.array:
    ff_dim = int(x.shape[-1])
    return _FUSED_BIAS_GELU_KERNEL(
        inputs=[x, b],
        template=[("T", x.dtype), ("D", ff_dim)],
        grid=(x.size // 4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@dataclass(frozen=True, slots=True)
class _PrecisionSpec:
    name: PrecisionMode
    compute_dtype: Any
    quant_mode: Optional[str] = None
    bits: Optional[int] = None
    group_size: Optional[int] = None
    has_q_bias: bool = False


_PRECISION_SPECS: dict[PrecisionMode, _PrecisionSpec] = {
    "fp32": _PrecisionSpec(name="fp32", compute_dtype=mx.float32),
    "bf16": _PrecisionSpec(name="bf16", compute_dtype=mx.bfloat16),
    "q8": _PrecisionSpec(
        name="q8", compute_dtype=mx.bfloat16, quant_mode="affine", bits=8, group_size=64, has_q_bias=True
    ),
    "q4": _PrecisionSpec(
        name="q4", compute_dtype=mx.bfloat16, quant_mode="affine", bits=4, group_size=64, has_q_bias=True
    ),
    "mxfp4": _PrecisionSpec(
        name="mxfp4", compute_dtype=mx.bfloat16, quant_mode="mxfp4", bits=4, group_size=32, has_q_bias=False
    ),
}


def resolve_denoiser_precision(raw: Optional[str] = None) -> PrecisionMode:
    """Validate and narrow denoiser precision from explicit argument or KIMODO_DENOISER_PRECISION."""
    val = (
        raw if raw is not None else os.environ.get("KIMODO_DENOISER_PRECISION", DEFAULT_DENOISER_PRECISION)
    ).strip().lower()
    if val not in _PRECISION_SPECS:
        raise ValueError(
            f"Unsupported KIMODO_DENOISER_PRECISION={val!r}; expected one of {VALID_PRECISIONS}."
        )
    return val  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class FastMotionResult:
    """Drop-in compatible decoded output matching kimodo_mlx.motion.MotionResult."""

    motion: NDArray[np.float32]
    local_rotations_xyzw: NDArray[np.float32]
    root_positions: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class _StageWeights:
    embed_text_wt: mx.array      # [4096, 1024] float32
    embed_text_b: mx.array       # [1024] float32
    time_w0_t: mx.array          # [1024, 1024] float32
    time_b0: mx.array            # [1024] float32
    time_w2_t: mx.array          # [1024, 1024] float32
    time_b2: mx.array            # [1024] float32
    heading_pe_b2: mx.array      # [2, 1, 1024] compute_dtype
    input_wt: mx.array           # [active_in_dim, 1024] compute_dtype
    input_b: mx.array            # [1024] compute_dtype
    output_wt: mx.array          # [1024, out_dim] compute_dtype
    output_b: mx.array           # [out_dim] compute_dtype
    layers: tuple[tuple[Any, ...], ...]
    last_layer: tuple[Any, ...]  # (q_w, q_b, kv_w, kv_b, o_w, o_b, n1_w, n1_b, f1_w, f1_b, f2_w, f2_b, n2_w, n2_b)


def _compute_sinusoidal_encoding_np(length: int, width: int) -> NDArray[np.float32]:
    """Exact match to kimodo_mlx.layers.sinusoidal_encoding."""
    position = np.arange(length, dtype=np.float32)[:, None]
    div_term = np.power(10000.0, -np.arange(0, width, 2, dtype=np.float32) / width)
    encoded = np.zeros((length, width), dtype=np.float32)
    encoded[:, 0::2] = np.sin(position * div_term)
    encoded[:, 1::2] = np.cos(position * div_term)
    return encoded


def _make_cosine_schedule_np(base_steps: int, sample_steps: int) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float32]]:
    """Exact match to kimodo_mlx.diffusion.make_cosine_schedule."""
    if base_steps < 2 or sample_steps < 1 or sample_steps > base_steps:
        raise ValueError("invalid diffusion schedule step count")

    def alpha_bar(step: float) -> float:
        return math.cos((step + 0.008) / 1.008 * math.pi / 2.0) ** 2

    base_alpha = np.empty(base_steps, dtype=np.float32)
    cumulative = 1.0
    for index in range(base_steps):
        beta = min(
            1.0 - alpha_bar((index + 1) / base_steps) / alpha_bar(index / base_steps),
            0.999,
        )
        cumulative *= 1.0 - beta
        base_alpha[index] = cumulative

    stride = (base_steps - 1) / max(1, sample_steps - 1)
    use_timesteps = np.empty(sample_steps, dtype=np.int32)
    alpha_cumprod = np.empty(sample_steps, dtype=np.float32)
    alpha_cumprod_prev = np.empty(sample_steps, dtype=np.float32)
    previous = 1.0
    for index in range(sample_steps):
        timestep = min(int(math.floor(index * stride + 0.5)), base_steps - 1)
        alpha = max(float(base_alpha[timestep]), 1e-9)
        use_timesteps[index] = timestep
        alpha_cumprod[index] = alpha
        alpha_cumprod_prev[index] = previous
        previous = alpha
    return use_timesteps, alpha_cumprod, alpha_cumprod_prev


def _sixd_to_matrix_batch(r6: NDArray[np.float32]) -> NDArray[np.float32]:
    """Vectorized 6D -> 3x3 orthonormal rotation matrix conversion matching _sixd_to_matrix."""
    v1 = r6[..., :3]
    v2 = r6[..., 3:6]
    a = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    z = np.cross(a, v2)
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    b = np.cross(z, a)
    return np.stack((a, b, z), axis=-1).astype(np.float32, copy=False)


def _matrix_to_xyzw_batch(mats: NDArray[np.float32]) -> NDArray[np.float32]:
    """Vectorized 3x3 rotation matrix -> XYZW quaternion conversion matching _matrix_to_xyzw."""
    m00, m01, m02 = mats[..., 0, 0], mats[..., 0, 1], mats[..., 0, 2]
    m10, m11, m12 = mats[..., 1, 0], mats[..., 1, 1], mats[..., 1, 2]
    m20, m21, m22 = mats[..., 2, 0], mats[..., 2, 1], mats[..., 2, 2]

    trace = m00 + m11 + m22
    cond0 = trace > 0.0
    cond1 = (~cond0) & (m00 > m11) & (m00 > m22)
    cond2 = (~cond0) & (~cond1) & (m11 > m22)

    q = np.empty(mats.shape[:-2] + (4,), dtype=np.float32)

    if np.any(cond0):
        s = 2.0 * np.sqrt(trace[cond0] + 1.0)
        q[cond0, 0] = (m21[cond0] - m12[cond0]) / s
        q[cond0, 1] = (m02[cond0] - m20[cond0]) / s
        q[cond0, 2] = (m10[cond0] - m01[cond0]) / s
        q[cond0, 3] = 0.25 * s

    if np.any(cond1):
        s = 2.0 * np.sqrt(1.0 + m00[cond1] - m11[cond1] - m22[cond1])
        q[cond1, 0] = 0.25 * s
        q[cond1, 1] = (m01[cond1] + m10[cond1]) / s
        q[cond1, 2] = (m02[cond1] + m20[cond1]) / s
        q[cond1, 3] = (m21[cond1] - m12[cond1]) / s

    if np.any(cond2):
        s = 2.0 * np.sqrt(1.0 + m11[cond2] - m00[cond2] - m22[cond2])
        q[cond2, 0] = (m01[cond2] + m10[cond2]) / s
        q[cond2, 1] = 0.25 * s
        q[cond2, 2] = (m12[cond2] + m21[cond2]) / s
        q[cond2, 3] = (m02[cond2] - m20[cond2]) / s

    cond3 = (~cond0) & (~cond1) & (~cond2)
    if np.any(cond3):
        s = 2.0 * np.sqrt(1.0 + m22[cond3] - m00[cond3] - m11[cond3])
        q[cond3, 0] = (m02[cond3] + m20[cond3]) / s
        q[cond3, 1] = (m12[cond3] + m21[cond3]) / s
        q[cond3, 2] = 0.25 * s
        q[cond3, 3] = (m10[cond3] - m01[cond3]) / s

    return q


def decode_soma30_batch_vectorized(
    motion_raw: NDArray[np.float32],
    g_mean: NDArray[np.float32],
    g_scale: NDArray[np.float32],
    b_mean: NDArray[np.float32],
    b_scale: NDArray[np.float32],
    joints_count: Optional[int] = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized SOMA post-decode: [T, D] -> posed_joints [T, J, 3], global_rot_mats [T, J, 3, 3].

    Matches kimodo_server.py's per-frame/per-joint decode loop bit-accurately while replacing
    2,700 Python iterations with pure vectorized NumPy operations.
    """
    motion_f32 = np.asarray(motion_raw, dtype=np.float32)
    frames, dim = motion_f32.shape
    joints = joints_count if joints_count is not None else (dim - 9) // 12

    feat_g = motion_f32[:, :5] * g_scale + g_mean
    feat_b = motion_f32[:, 5:] * b_scale + b_mean

    j_pos = feat_b[:, : 3 * joints].reshape(frames, joints, 3)
    posed_joints = j_pos.astype(np.float64, copy=True)
    posed_joints[:, :, 0] += feat_g[:, 0:1].astype(np.float64)
    posed_joints[:, :, 2] += feat_g[:, 2:3].astype(np.float64)

    r6 = feat_b[:, 3 * joints : 9 * joints].reshape(frames, joints, 6)
    global_rot_mats = _sixd_to_matrix_batch(r6).astype(np.float64)
    return posed_joints, global_rot_mats


def decode_motion_vectorized(
    motion_raw: NDArray[np.float32],
    joints: int,
    g_mean: NDArray[np.float32],
    g_scale: NDArray[np.float32],
    b_mean: NDArray[np.float32],
    b_scale: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Vectorized drop-in replacement for kimodo_mlx.motion.decode_motion."""
    motion_f32 = np.asarray(motion_raw, dtype=np.float32)
    frames = motion_f32.shape[0]
    feat_g = motion_f32[:, :5] * g_scale + g_mean
    feat_b = motion_f32[:, 5:] * b_scale + b_mean

    roots = np.empty((frames, 3), dtype=np.float32)
    roots[:, 0] = feat_g[:, 0] + feat_b[:, 0]
    roots[:, 1] = feat_b[:, 1]
    roots[:, 2] = feat_g[:, 2] + feat_b[:, 2]

    r6 = feat_b[:, 3 * joints : 9 * joints].reshape(frames, joints, 6)
    global_mats = _sixd_to_matrix_batch(r6)  # [T, J, 3, 3]

    parents = np.asarray(SOMA_PARENTS[:joints], dtype=np.int32)
    local_mats = global_mats.copy()
    child_idx = np.nonzero(parents >= 0)[0]
    parent_idx = parents[child_idx]
    local_mats[:, child_idx] = np.matmul(
        np.swapaxes(global_mats[:, parent_idx], -1, -2),
        global_mats[:, child_idx],
    )
    rotations = _matrix_to_xyzw_batch(local_mats)
    return rotations, roots


def _find_stats_files(motion_dir: Path) -> Optional[dict[str, Path]]:
    nested = motion_dir / "stats" / "motion"
    if (nested / "global_root" / "mean.npy").is_file():
        return {
            f"stats.{g}.{s}": nested / g / f"{s}.npy"
            for g in ("global_root", "local_root", "body")
            for s in ("mean", "std")
        }
    flat = motion_dir / "stats"
    if (flat / "global_root_mean.npy").is_file():
        return {
            f"stats.{g}.{s}": flat / f"{g}_{s}.npy"
            for g in ("global_root", "local_root", "body")
            for s in ("mean", "std")
        }
    return None


def _compute_snapshot_fingerprint(motion_dir: Path, precision: PrecisionMode) -> str:
    model_file = motion_dir / "model.safetensors"
    st = model_file.stat()
    parts = [
        _SNAPSHOT_FORMAT,
        precision,
        model_file.name,
        str(st.st_size),
        str(st.st_mtime_ns),
    ]
    stats_files = _find_stats_files(motion_dir)
    if stats_files is not None:
        for key in sorted(stats_files):
            sst = stats_files[key].stat()
            parts.append(f"{key}:{sst.st_size}:{sst.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _pack_stage_arrays(
    raw: dict[str, mx.array],
    stage: str,
    spec: _PrecisionSpec,
    sin_enc_51: mx.array,
    active_in_dim: int,
    out_arrays: dict[str, mx.array],
) -> None:
    """Pack one transformer stage (root_model or body_model) into snapshot arrays."""
    pfx = f"{stage}."
    cdtype = spec.compute_dtype

    def get_f32(name: str) -> mx.array:
        return mx.astype(raw[pfx + name], mx.float32)

    # Conditioning MLPs stay fp32 (run once per prompt / per step-count)
    out_arrays[pfx + "embed_text.wt"] = mx.transpose(get_f32("embed_text.weight"))
    out_arrays[pfx + "embed_text.b"] = get_f32("embed_text.bias")
    out_arrays[pfx + "time.w0_t"] = mx.transpose(get_f32("embed_timestep.time_embed.0.weight"))
    out_arrays[pfx + "time.b0"] = get_f32("embed_timestep.time_embed.0.bias")
    out_arrays[pfx + "time.w2_t"] = mx.transpose(get_f32("embed_timestep.time_embed.2.weight"))
    out_arrays[pfx + "time.b2"] = get_f32("embed_timestep.time_embed.2.bias")

    # Collapse constant heading=[1.0, 0.0] projection + pos_enc[51] at pack time
    head_w = get_f32("linear_first_heading_angle.weight")
    head_b = get_f32("linear_first_heading_angle.bias")
    heading_pe = head_w[:, 0] + head_b + sin_enc_51
    out_arrays[pfx + "heading_pe"] = mx.astype(heading_pe, cdtype)

    # Unconstrained active half of input_linear and small output_linear stay dense in cdtype
    in_w = get_f32("input_linear.weight")[:, :active_in_dim]
    out_arrays[pfx + "input.wt"] = mx.astype(mx.transpose(in_w), cdtype)
    out_arrays[pfx + "input.b"] = mx.astype(get_f32("input_linear.bias"), cdtype)
    out_arrays[pfx + "output.wt"] = mx.astype(mx.transpose(get_f32("output_linear.weight")), cdtype)
    out_arrays[pfx + "output.b"] = mx.astype(get_f32("output_linear.bias"), cdtype)

    for layer_idx in range(LAYERS):
        lp = f"{pfx}seqTransEncoder.layers.{layer_idx}."
        sp = f"{pfx}layers.{layer_idx:02d}."

        out_arrays[sp + "norm1.w"] = mx.astype(get_f32(f"seqTransEncoder.layers.{layer_idx}.norm1.weight"), cdtype)
        out_arrays[sp + "norm1.b"] = mx.astype(get_f32(f"seqTransEncoder.layers.{layer_idx}.norm1.bias"), cdtype)
        out_arrays[sp + "norm2.w"] = mx.astype(get_f32(f"seqTransEncoder.layers.{layer_idx}.norm2.weight"), cdtype)
        out_arrays[sp + "norm2.b"] = mx.astype(get_f32(f"seqTransEncoder.layers.{layer_idx}.norm2.bias"), cdtype)

        proj_pairs = (
            ("in_proj", lp + "self_attn.in_proj_weight", lp + "self_attn.in_proj_bias"),
            ("out_proj", lp + "self_attn.out_proj.weight", lp + "self_attn.out_proj.bias"),
            ("linear1", lp + "linear1.weight", lp + "linear1.bias"),
            ("linear2", lp + "linear2.weight", lp + "linear2.bias"),
        )
        for short, w_key, b_key in proj_pairs:
            w = mx.astype(raw[w_key], cdtype)
            b = mx.astype(raw[b_key], cdtype)
            out_arrays[sp + f"{short}.b"] = b
            if spec.quant_mode is None:
                out_arrays[sp + f"{short}.wt"] = mx.transpose(w)
            else:
                assert spec.group_size is not None and spec.bits is not None
                q_res = mx.quantize(w, group_size=spec.group_size, bits=spec.bits, mode=spec.quant_mode)
                out_arrays[sp + f"{short}.wq"] = q_res[0]
                out_arrays[sp + f"{short}.sc"] = q_res[1]
                if spec.has_q_bias:
                    out_arrays[sp + f"{short}.zb"] = q_res[2]


def _unpack_stage_weights(loaded: dict[str, mx.array], stage: str, spec: _PrecisionSpec) -> _StageWeights:
    pfx = f"{stage}."
    heading_pe_vec = loaded[pfx + "heading_pe"]
    heading_pe_b2 = mx.broadcast_to(heading_pe_vec.reshape((1, 1, HIDDEN)), (2, 1, HIDDEN))
    heading_pe_b2 = mx.array(heading_pe_b2)  # contiguous [2, 1, 1024]

    layers: list[tuple[Any, ...]] = []
    for layer_idx in range(LAYERS):
        sp = f"{pfx}layers.{layer_idx:02d}."
        if spec.quant_mode is None:
            layers.append((
                loaded[sp + "in_proj.wt"],
                loaded[sp + "in_proj.b"],
                loaded[sp + "out_proj.wt"],
                loaded[sp + "out_proj.b"],
                loaded[sp + "norm1.w"],
                loaded[sp + "norm1.b"],
                loaded[sp + "linear1.wt"],
                loaded[sp + "linear1.b"],
                loaded[sp + "linear2.wt"],
                loaded[sp + "linear2.b"],
                loaded[sp + "norm2.w"],
                loaded[sp + "norm2.b"],
            ))
        elif spec.has_q_bias:
            layers.append((
                (loaded[sp + "in_proj.wq"], loaded[sp + "in_proj.sc"], loaded[sp + "in_proj.zb"]),
                loaded[sp + "in_proj.b"],
                (loaded[sp + "out_proj.wq"], loaded[sp + "out_proj.sc"], loaded[sp + "out_proj.zb"]),
                loaded[sp + "out_proj.b"],
                loaded[sp + "norm1.w"],
                loaded[sp + "norm1.b"],
                (loaded[sp + "linear1.wq"], loaded[sp + "linear1.sc"], loaded[sp + "linear1.zb"]),
                loaded[sp + "linear1.b"],
                (loaded[sp + "linear2.wq"], loaded[sp + "linear2.sc"], loaded[sp + "linear2.zb"]),
                loaded[sp + "linear2.b"],
                loaded[sp + "norm2.w"],
                loaded[sp + "norm2.b"],
            ))
        else:
            layers.append((
                (loaded[sp + "in_proj.wq"], loaded[sp + "in_proj.sc"]),
                loaded[sp + "in_proj.b"],
                (loaded[sp + "out_proj.wq"], loaded[sp + "out_proj.sc"]),
                loaded[sp + "out_proj.b"],
                loaded[sp + "norm1.w"],
                loaded[sp + "norm1.b"],
                (loaded[sp + "linear1.wq"], loaded[sp + "linear1.sc"]),
                loaded[sp + "linear1.b"],
                (loaded[sp + "linear2.wq"], loaded[sp + "linear2.sc"]),
                loaded[sp + "linear2.b"],
                loaded[sp + "norm2.w"],
                loaded[sp + "norm2.b"],
            ))

    # Split final layer's in_proj into Q [1024] and KV [2048] for lossless motion-tail slicing
    last_qkv_w, last_qkv_b, *last_rest = layers[-1]
    if spec.quant_mode is None:
        last_q_w: Any = mx.array(last_qkv_w[:, :HIDDEN])
        last_kv_w: Any = mx.array(last_qkv_w[:, HIDDEN:])
    elif spec.has_q_bias:
        last_q_w = (mx.array(last_qkv_w[0][:HIDDEN]), mx.array(last_qkv_w[1][:HIDDEN]), mx.array(last_qkv_w[2][:HIDDEN]))
        last_kv_w = (mx.array(last_qkv_w[0][HIDDEN:]), mx.array(last_qkv_w[1][HIDDEN:]), mx.array(last_qkv_w[2][HIDDEN:]))
    else:
        last_q_w = (mx.array(last_qkv_w[0][:HIDDEN]), mx.array(last_qkv_w[1][:HIDDEN]))
        last_kv_w = (mx.array(last_qkv_w[0][HIDDEN:]), mx.array(last_qkv_w[1][HIDDEN:]))
    last_q_b = mx.array(last_qkv_b[:HIDDEN])
    last_kv_b = mx.array(last_qkv_b[HIDDEN:])
    last_layer = (last_q_w, last_q_b, last_kv_w, last_kv_b, *last_rest)

    return _StageWeights(
        embed_text_wt=loaded[pfx + "embed_text.wt"],
        embed_text_b=loaded[pfx + "embed_text.b"],
        time_w0_t=loaded[pfx + "time.w0_t"],
        time_b0=loaded[pfx + "time.b0"],
        time_w2_t=loaded[pfx + "time.w2_t"],
        time_b2=loaded[pfx + "time.b2"],
        heading_pe_b2=heading_pe_b2,
        input_wt=loaded[pfx + "input.wt"],
        input_b=loaded[pfx + "input.b"],
        output_wt=loaded[pfx + "output.wt"],
        output_b=loaded[pfx + "output.b"],
        layers=tuple(layers[:-1]),
        last_layer=last_layer,
    )


def _save_snapshot_atomic(snapshot_path: Path, arrays: dict[str, mx.array], metadata: dict[str, str]) -> None:
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{snapshot_path.stem}.",
        suffix=".tmp.safetensors",
        dir=str(snapshot_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        mx.save_safetensors(str(tmp_path), arrays, metadata=metadata)
        os.replace(tmp_path, snapshot_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class M5FastMotionModel:
    """Lossless / multi-precision compiled Kimodo SOMA-RP-v1.1 denoiser on Apple Silicon."""

    def __init__(
        self,
        packed_arrays: dict[str, mx.array],
        precision: PrecisionMode = "fp32",
        motion_dim: int = 369,
        body_dim: int = 364,
        fps: float = 30.0,
        snapshot_path: Optional[Path] = None,
    ) -> None:
        self.precision: PrecisionMode = resolve_denoiser_precision(precision)
        self._spec: _PrecisionSpec = _PRECISION_SPECS[self.precision]
        self.motion_dim = int(motion_dim)
        self.body_dim = int(body_dim)
        self.joints = (self.motion_dim - 9) // 12
        self.fps = float(fps)
        self.snapshot_path = snapshot_path

        self._root = _unpack_stage_weights(packed_arrays, "root_model", self._spec)
        self._body = _unpack_stage_weights(packed_arrays, "body_model", self._spec)
        self._sin_enc_1000 = mx.astype(packed_arrays["sin_enc_1000"], mx.float32)

        # Stats on GPU (fp32) and lightweight CPU copies for vectorized post-decode
        self._g_mean_mx = mx.astype(packed_arrays["stats.global_root.mean"], mx.float32)
        self._g_std_mx = mx.astype(packed_arrays["stats.global_root.std"], mx.float32)
        self._g_scale_mx = mx.sqrt(self._g_std_mx * self._g_std_mx + 1e-5)

        self._l_mean_mx = mx.astype(packed_arrays["stats.local_root.mean"], mx.float32)
        self._l_std_mx = mx.astype(packed_arrays["stats.local_root.std"], mx.float32)
        self._l_scale_mx = mx.sqrt(self._l_std_mx * self._l_std_mx + 1e-5)

        self._b_mean_mx = mx.astype(packed_arrays["stats.body.mean"], mx.float32)
        self._b_std_mx = mx.astype(packed_arrays["stats.body.std"], mx.float32)
        self._b_scale_mx = mx.sqrt(self._b_std_mx * self._b_std_mx + 1e-5)

        self._fps_mx = mx.array(self.fps, dtype=mx.float32)
        self._text_pos_enc_mx = self._sin_enc_1000[:TEXT_TOKENS]  # [50, 1024] fp32
        self._time_pos_enc_mx = self._sin_enc_1000[TEXT_TOKENS : TEXT_TOKENS + 1]  # [1, 1024] fp32

        mx.eval(
            self._root.heading_pe_b2,
            self._body.heading_pe_b2,
            self._root.last_layer[:4],
            self._body.last_layer[:4],
            self._g_scale_mx,
            self._l_scale_mx,
            self._b_scale_mx,
            self._fps_mx,
            self._sin_enc_1000,
        )

        # Lightweight CPU stats only (~3 KB total; avoids holding 1.13 GB duplicate numpy weights)
        self.g_mean_np = np.asarray(self._g_mean_mx, dtype=np.float32)
        self.g_scale_np = np.asarray(self._g_scale_mx, dtype=np.float32)
        self.l_mean_np = np.asarray(self._l_mean_mx, dtype=np.float32)
        self.l_scale_np = np.asarray(self._l_scale_mx, dtype=np.float32)
        self.b_mean_np = np.asarray(self._b_mean_mx, dtype=np.float32)
        self.b_scale_np = np.asarray(self._b_scale_mx, dtype=np.float32)
        self.numpy_tensors: dict[str, NDArray[np.float32]] = {
            "stats.global_root.mean": self.g_mean_np,
            "stats.global_root.std": np.asarray(self._g_std_mx, dtype=np.float32),
            "stats.local_root.mean": self.l_mean_np,
            "stats.local_root.std": np.asarray(self._l_std_mx, dtype=np.float32),
            "stats.body.mean": self.b_mean_np,
            "stats.body.std": np.asarray(self._b_std_mx, dtype=np.float32),
        }

        self._motion_pos_enc_cache: dict[int, mx.array] = {}
        self._schedule_cache: dict[int, tuple[list[mx.array], list[mx.array], list[mx.array], list[mx.array], list[mx.array], list[mx.array]]] = {}
        self._compiled_step_fn = self._build_compiled_ddim_step()
        self._compiled_step_fn_f1 = self._build_compiled_ddim_step(single_frame=True)

    @classmethod
    def load(
        cls,
        motion_dir: str | Path,
        precision: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> "M5FastMotionModel":
        """Load SOMA-RP-v1.1 weights using persistent pre-packed MLX safetensors snapshot cache."""
        mdir = Path(motion_dir)
        model_file = mdir / "model.safetensors"
        if not model_file.is_file():
            raise FileNotFoundError(f"Missing SOMA checkpoint: {model_file}")

        prec = resolve_denoiser_precision(precision)
        spec = _PRECISION_SPECS[prec]
        fp = _compute_snapshot_fingerprint(mdir, prec)

        snapshot_path: Optional[Path] = None
        if cache_dir is not None:
            snapshot_path = Path(cache_dir) / f"m5_soma_denoiser_{prec}_{fp}.safetensors"
            if snapshot_path.is_file():
                try:
                    loaded, meta = mx.load(str(snapshot_path), return_metadata=True)
                    if (
                        isinstance(loaded, dict)
                        and isinstance(meta, dict)
                        and meta.get("format") == _SNAPSHOT_FORMAT
                        and meta.get("precision") == prec
                        and meta.get("fingerprint") == fp
                    ):
                        mx.eval(*loaded.values())
                        return cls(
                            packed_arrays=loaded,
                            precision=prec,
                            motion_dim=int(meta.get("motion_dim", "369")),
                            body_dim=int(meta.get("body_dim", "364")),
                            fps=float(meta.get("fps", "30")),
                            snapshot_path=snapshot_path,
                        )
                except Exception:
                    snapshot_path.unlink(missing_ok=True)

        # Cold pack directly via mx.load into unified memory (zero full-checkpoint NumPy duplicate)
        raw_loaded = mx.load(str(model_file))
        if not isinstance(raw_loaded, dict):
            raise RuntimeError(f"Unexpected safetensors payload from {model_file}")
        raw: dict[str, mx.array] = {
            k.removeprefix("denoiser.backbone."): v for k, v in raw_loaded.items()
        }

        sin_enc_1000_mx = mx.array(_compute_sinusoidal_encoding_np(BASE_DIFFUSION_STEPS, HIDDEN), dtype=mx.float32)
        sin_enc_51 = sin_enc_1000_mx[TEXT_TOKENS + 1]

        motion_dim = 369
        body_dim = 364
        fps = 30.0
        packed: dict[str, mx.array] = {"sin_enc_1000": sin_enc_1000_mx}

        _pack_stage_arrays(raw, "root_model", spec, sin_enc_51, active_in_dim=motion_dim, out_arrays=packed)
        _pack_stage_arrays(raw, "body_model", spec, sin_enc_51, active_in_dim=4 + body_dim, out_arrays=packed)

        stats_files = _find_stats_files(mdir)
        for group in ("global_root", "local_root", "body"):
            for stat in ("mean", "std"):
                skey = f"stats.{group}.{stat}"
                if stats_files is not None and skey in stats_files:
                    packed[skey] = mx.array(np.asarray(np.load(stats_files[skey]), dtype=np.float32))
                elif skey in raw:
                    packed[skey] = mx.astype(raw[skey], mx.float32)
                else:
                    raise FileNotFoundError(f"Missing motion stat {skey} in {mdir}")

        mx.eval(*packed.values())
        del raw, raw_loaded

        if snapshot_path is not None:
            meta = {
                "format": _SNAPSHOT_FORMAT,
                "precision": prec,
                "fingerprint": fp,
                "motion_dim": str(motion_dim),
                "body_dim": str(body_dim),
                "fps": str(int(fps)),
                "layers": str(LAYERS),
                "heads": str(HEADS),
                "hidden": str(HIDDEN),
            }
            _save_snapshot_atomic(snapshot_path, packed, meta)
            mx.clear_cache()

        return cls(
            packed_arrays=packed,
            precision=prec,
            motion_dim=motion_dim,
            body_dim=body_dim,
            fps=fps,
            snapshot_path=snapshot_path,
        )

    def _get_motion_pos_enc(self, frames: int) -> mx.array:
        cached = self._motion_pos_enc_cache.get(frames)
        if cached is not None:
            return cached
        sl = self._sin_enc_1000[TEXT_TOKENS + 2 : TEXT_TOKENS + 2 + frames]
        arr = mx.astype(sl.reshape((1, frames, HIDDEN)), self._spec.compute_dtype)
        mx.eval(arr)
        self._motion_pos_enc_cache[frames] = arr
        return arr

    def _encode_stage_text_pe(self, stage: _StageWeights, emb_f32: mx.array) -> mx.array:
        """Compute [2, 50, 1024] text tokens + pos_enc[:50] with a single [1, 4096] matmul."""
        cond_tok0 = mx.matmul(emb_f32.reshape((1, 4096)), stage.embed_text_wt) + stage.embed_text_b
        bias_row = stage.embed_text_b.reshape((1, HIDDEN))
        zeros_tail = mx.broadcast_to(bias_row, (TEXT_TOKENS - 1, HIDDEN))
        cond_seq = mx.concatenate([cond_tok0, zeros_tail], axis=0)
        uncond_seq = mx.broadcast_to(bias_row, (TEXT_TOKENS, HIDDEN))
        encoded = mx.stack([cond_seq, uncond_seq], axis=0) + self._text_pos_enc_mx
        return mx.astype(encoded, self._spec.compute_dtype)

    def _get_schedule_tables(
        self, steps: int
    ) -> tuple[list[mx.array], list[mx.array], list[mx.array], list[mx.array], list[mx.array], list[mx.array]]:
        cached = self._schedule_cache.get(steps)
        if cached is not None:
            return cached

        use_timesteps, alpha_cumprod, alpha_cumprod_prev = _make_cosine_schedule_np(BASE_DIFFUSION_STEPS, steps)
        ts_mx = mx.array(use_timesteps, dtype=mx.int32)
        t_sin = mx.take(self._sin_enc_1000, ts_mx, axis=0)  # [steps, 1024] fp32

        def embed_stage_times(stage: _StageWeights) -> list[mx.array]:
            h = mx.matmul(t_sin, stage.time_w0_t) + stage.time_b0
            h = h * mx.sigmoid(h)  # SiLU
            h = mx.matmul(h, stage.time_w2_t) + stage.time_b2
            h = mx.astype(h + self._time_pos_enc_mx, self._spec.compute_dtype)  # [steps, 1024]
            # Pre-broadcast to [2, 1, 1024] per step so the compiled step does zero broadcast work
            out = [mx.array(mx.broadcast_to(h[i : i + 1].reshape((1, 1, HIDDEN)), (2, 1, HIDDEN))) for i in range(steps)]
            mx.eval(*out)
            return out

        root_times = embed_stage_times(self._root)
        body_times = embed_stage_times(self._body)

        reciprocals: list[mx.array] = []
        inv_reciprocal_m1s: list[mx.array] = []
        sqrt_prevs: list[mx.array] = []
        sqrt_one_minus_prevs: list[mx.array] = []
        for idx in range(steps):
            alpha = float(alpha_cumprod[idx])
            prev = float(alpha_cumprod_prev[idx])
            recip = 1.0 / math.sqrt(alpha)
            recip_m1 = math.sqrt((1.0 - alpha) / alpha)
            reciprocals.append(mx.array(recip, dtype=mx.float32))
            inv_reciprocal_m1s.append(mx.array(1.0 / recip_m1, dtype=mx.float32))
            sqrt_prevs.append(mx.array(math.sqrt(prev), dtype=mx.float32))
            sqrt_one_minus_prevs.append(mx.array(math.sqrt(1.0 - prev), dtype=mx.float32))
        mx.eval(*reciprocals, *inv_reciprocal_m1s, *sqrt_prevs, *sqrt_one_minus_prevs)

        tables = (root_times, body_times, reciprocals, inv_reciprocal_m1s, sqrt_prevs, sqrt_one_minus_prevs)
        self._schedule_cache[steps] = tables
        return tables

    def _build_compiled_ddim_step(self, single_frame: bool = False) -> Any:
        spec = self._spec
        cdtype = spec.compute_dtype
        q_mode = spec.quant_mode
        q_bits = spec.bits
        q_gs = spec.group_size
        has_q_bias = spec.has_q_bias

        root = self._root
        body = self._body
        g_mean = self._g_mean_mx
        g_scale = self._g_scale_mx
        l_mean = self._l_mean_mx
        l_scale = self._l_scale_mx
        fps_mx = self._fps_mx

        def proj_nobias(x: mx.array, w: Any) -> mx.array:
            if q_mode is None:
                return mx.matmul(x, w)
            if has_q_bias:
                return mx.quantized_matmul(
                    x, w[0], w[1], w[2], transpose=True, group_size=q_gs, bits=q_bits, mode=q_mode
                )
            return mx.quantized_matmul(
                x, w[0], w[1], transpose=True, group_size=q_gs, bits=q_bits, mode=q_mode
            )

        def run_layers(tokens: mx.array, stage: _StageWeights) -> mx.array:
            b_sz, seq_len, _ = tokens.shape
            h = tokens
            for qkv_w, qkv_b, o_w, o_b, n1_w, n1_b, f1_w, f1_b, f2_w, f2_b, n2_w, n2_b in stage.layers:
                qkv = proj_nobias(h, qkv_w)
                q, k, v = _fused_qkv_bias_split(qkv, qkv_b, b_sz, seq_len)
                ctx = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTN_SCALE)
                joined = ctx.transpose((0, 2, 1, 3)).reshape((b_sz, seq_len, HIDDEN))
                h = _fused_res_bias_ln(h, proj_nobias(joined, o_w), o_b, n1_w, n1_b)
                ff = _fused_bias_gelu(proj_nobias(h, f1_w), f1_b)
                h = _fused_res_bias_ln(h, proj_nobias(ff, f2_w), f2_b, n2_w, n2_b)

            # Final layer: prefix tokens (0..51) are discarded immediately after; compute Q, SDPA, O, FFN on motion tail only
            q_w, q_b, kv_w, kv_b, o_w, o_b, n1_w, n1_b, f1_w, f1_b, f2_w, f2_b, n2_w, n2_b = stage.last_layer
            tail_start = TEXT_TOKENS + 2
            tail_len = seq_len - tail_start
            h_tail = h[:, tail_start:, :]
            q = _fused_q_bias_transpose(proj_nobias(h_tail, q_w), q_b, b_sz, tail_len)
            k, v = _fused_kv_bias_split(proj_nobias(h, kv_w), kv_b, b_sz, seq_len)
            ctx = mx.fast.scaled_dot_product_attention(q, k, v, scale=ATTN_SCALE)
            joined = ctx.transpose((0, 2, 1, 3)).reshape((b_sz, tail_len, HIDDEN))
            h_out = _fused_res_bias_ln(h_tail, proj_nobias(joined, o_w), o_b, n1_w, n1_b)
            ff = _fused_bias_gelu(proj_nobias(h_out, f1_w), f1_b)
            return _fused_res_bias_ln(h_out, proj_nobias(ff, f2_w), f2_b, n2_w, n2_b)

        def ddim_step_compiled(
            motion: mx.array,
            root_text_pe: mx.array,
            body_text_pe: mx.array,
            root_time_pe: mx.array,
            body_time_pe: mx.array,
            motion_pe: mx.array,
            text_cfg: mx.array,
            reciprocal: mx.array,
            inv_reciprocal_m1: mx.array,
            sqrt_prev: mx.array,
            sqrt_one_minus_prev: mx.array,
        ) -> mx.array:
            # Stage 1: root_model (batch=2, unconstrained input half [T, 369])
            m_in = mx.astype(motion, cdtype)
            root_mh_1 = mx.matmul(m_in, root.input_wt) + root.input_b + motion_pe[0]
            root_mh = mx.stack([root_mh_1, root_mh_1], axis=0)
            root_tokens = mx.concatenate([root_text_pe, root_time_pe, root.heading_pe_b2, root_mh], axis=1)
            root_out_tokens = run_layers(root_tokens, root)
            root_pred = mx.astype(mx.matmul(root_out_tokens, root.output_wt) + root.output_b, mx.float32)

            # GPU global_root_to_local_root (fp32, zero CPU round-trip)
            rx = root_pred[:, :, 0] * g_scale[0] + g_mean[0]
            ry = root_pred[:, :, 1] * g_scale[1] + g_mean[1]
            rz = root_pred[:, :, 2] * g_scale[2] + g_mean[2]
            angle = mx.arctan2(
                root_pred[:, :, 4] * g_scale[4] + g_mean[4],
                root_pred[:, :, 3] * g_scale[3] + g_mean[3],
            )
            if single_frame:
                zeros_f = mx.zeros_like(rx)
                d_angle, dx, dz = zeros_f, zeros_f, zeros_f
            else:
                cos_a = mx.cos(angle)
                sin_a = mx.sin(angle)
                cos_diff_0 = cos_a[:, 1:] * cos_a[:, :-1] + sin_a[:, 1:] * sin_a[:, :-1]
                sin_diff_0 = sin_a[:, 1:] * cos_a[:, :-1] - cos_a[:, 1:] * sin_a[:, :-1]
                d_angle_0 = mx.arctan2(sin_diff_0, cos_diff_0)
                dx_0 = rx[:, 1:] - rx[:, :-1]
                dz_0 = rz[:, 1:] - rz[:, :-1]
                d_angle = mx.concatenate([d_angle_0, d_angle_0[:, -1:]], axis=1)
                dx = mx.concatenate([dx_0, dx_0[:, -1:]], axis=1)
                dz = mx.concatenate([dz_0, dz_0[:, -1:]], axis=1)
            local_raw = mx.stack([fps_mx * d_angle, fps_mx * dx, fps_mx * dz, ry], axis=-1)
            local_root = mx.astype((local_raw - l_mean) / l_scale, cdtype)

            # Stage 2: body_model (batch=2, unconstrained input [local_root(4), body(364)])
            m_body_1 = m_in[:, 5:]
            m_body_2 = mx.stack([m_body_1, m_body_1], axis=0)
            body_in = mx.concatenate([local_root, m_body_2], axis=-1)
            body_mh = mx.matmul(body_in, body.input_wt) + body.input_b + motion_pe
            body_tokens = mx.concatenate([body_text_pe, body_time_pe, body.heading_pe_b2, body_mh], axis=1)
            body_out_tokens = run_layers(body_tokens, body)
            body_pred = mx.astype(mx.matmul(body_out_tokens, body.output_wt) + body.output_b, mx.float32)

            # Separated CFG (batch=2 unconstrained: constraint == uncond -> drops 3rd branch) + DDIM step
            preds = mx.concatenate([root_pred, body_pred], axis=-1)
            pred = preds[1] + text_cfg * (preds[0] - preds[1])
            epsilon = (reciprocal * motion - pred) * inv_reciprocal_m1
            return pred * sqrt_prev + sqrt_one_minus_prev * epsilon

        return mx.compile(ddim_step_compiled)

    def warmup(self, frame_counts: tuple[int, ...] = (60, 90)) -> None:
        """Compile Metal shaders & shape-specialized graphs during initialize() with 1 tiny step each."""
        emb = mx.zeros((4096,), dtype=mx.float32)
        root_text_pe = self._encode_stage_text_pe(self._root, emb)
        body_text_pe = self._encode_stage_text_pe(self._body, emb)
        root_times, body_times, recips, inv_m1s, sqrt_p, sqrt_1mp = self._get_schedule_tables(10)
        text_cfg_mx = mx.array(2.0, dtype=mx.float32)
        outs: list[mx.array] = []
        for frames in frame_counts:
            motion = mx.zeros((frames, self.motion_dim), dtype=mx.float32)
            motion_pe = self._get_motion_pos_enc(frames)
            out = self._compiled_step_fn(
                motion,
                root_text_pe,
                body_text_pe,
                root_times[0],
                body_times[0],
                motion_pe,
                text_cfg_mx,
                recips[0],
                inv_m1s[0],
                sqrt_p[0],
                sqrt_1mp[0],
            )
            outs.append(out)
        mx.eval(*outs)

    def sample_raw(
        self,
        embedding: NDArray[np.float32],
        frames: int,
        steps: int,
        seed: int,
        initial_noise: Optional[NDArray[np.float32]] = None,
        text_cfg: float = 2.0,
        constraint_cfg: float = 2.0,
        async_pipeline: bool = True,
    ) -> NDArray[np.float32]:
        """Run compiled batch=2 GPU DDIM sampling and return raw normalized motion [T, 369]."""
        del constraint_cfg  # Unconstrained path: constraint branch equals uncond branch
        if frames < 1 or frames > 300:
            raise ValueError("frames must be in 1..300")

        if initial_noise is not None:
            noise_np = np.ascontiguousarray(initial_noise, dtype=np.float32)
        else:
            rng = np.random.default_rng(seed)
            noise_np = rng.standard_normal((frames, self.motion_dim), dtype=np.float32)

        emb_mx = mx.array(np.ascontiguousarray(embedding, dtype=np.float32), dtype=mx.float32)
        root_text_pe = self._encode_stage_text_pe(self._root, emb_mx)
        body_text_pe = self._encode_stage_text_pe(self._body, emb_mx)
        motion_pe = self._get_motion_pos_enc(frames)
        root_times, body_times, recips, inv_m1s, sqrt_p, sqrt_1mp = self._get_schedule_tables(steps)

        motion = mx.array(noise_np, dtype=mx.float32)
        text_cfg_mx = mx.array(float(text_cfg), dtype=mx.float32)
        step_fn = self._compiled_step_fn_f1 if frames == 1 else self._compiled_step_fn

        for index in range(steps - 1, -1, -1):
            motion = step_fn(
                motion,
                root_text_pe,
                body_text_pe,
                root_times[index],
                body_times[index],
                motion_pe,
                text_cfg_mx,
                recips[index],
                inv_m1s[index],
                sqrt_p[index],
                sqrt_1mp[index],
            )
            if async_pipeline:
                mx.async_eval(motion)

        mx.eval(motion)
        return np.asarray(motion, dtype=np.float32)

    def sample(
        self,
        embedding: NDArray[np.float32],
        frames: int,
        steps: int,
        seed: int,
        initial_noise: Optional[NDArray[np.float32]] = None,
        text_cfg: float = 2.0,
        constraint_cfg: float = 2.0,
    ) -> FastMotionResult:
        """Drop-in replacement for MotionModel.sample using vectorized decode."""
        motion_raw = self.sample_raw(
            embedding=embedding,
            frames=frames,
            steps=steps,
            seed=seed,
            initial_noise=initial_noise,
            text_cfg=text_cfg,
            constraint_cfg=constraint_cfg,
        )
        rotations, roots = decode_motion_vectorized(
            motion_raw,
            self.joints,
            self.g_mean_np,
            self.g_scale_np,
            self.b_mean_np,
            self.b_scale_np,
        )
        return FastMotionResult(
            motion=motion_raw,
            local_rotations_xyzw=rotations,
            root_positions=roots,
        )
