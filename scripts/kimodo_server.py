#!/usr/bin/env python3
"""
Local Kimodo MLX Motion Generation Server for NB3 Live2D Studio.

Zero third-party web framework dependencies (Python stdlib HTTP server only),
designed to run cleanly under both `.kimodo/venv/bin/python` and
`/Users/cheolhwi/.omlx/bin/omlx-cluster-python`.

Apple Silicon (M5 Pro 64GB) runtime optimizations modeled on oMLX + Splash:
  - Hardware & NAX detection via `mx.device_info()`
  - Wired unified memory cap (`mx.set_wired_limit`) & cache cap (`mx.set_cache_limit`)
  - Soft (0.85) / Hard (0.95) memory pressure guard
  - BF16 activation pinning (`--activations bf16|fp16|fp32`) + `mx.compile()` + boot warmup
  - GPU keep-warm daemon (64x64 bf16 matmul every 0.5s for 300s, idle cache flush)
  - 2-tier RAM LRU + persistent SSD `.safetensors` prompt embedding cache
  - Parent-PID watchdog that releases wired memory and exits when parent dies
  - Honest `weights_missing` state in default `auto` mode; opt-in `benchmark-mlx` mode
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import inspect
import json
import marshal
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Literal, Optional

import numpy as np

try:
    import mlx.core as mx  # type: ignore[import-not-found]
except Exception as exc:  # pragma: no cover - surfaced in EngineState.ERROR
    mx = None
    MLX_IMPORT_ERROR: Optional[str] = str(exc)
else:
    MLX_IMPORT_ERROR = None

try:
    from safetensors.numpy import load_file as safetensors_load_file  # type: ignore[import-not-found]
    from safetensors.numpy import save_file as safetensors_save_file  # type: ignore[import-not-found]

    HAS_SAFETENSORS = True
except Exception:
    safetensors_load_file = None
    safetensors_save_file = None
    HAS_SAFETENSORS = False

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:
    from kimodo_m5_fast import (  # type: ignore[import-not-found]
        DEFAULT_DENOISER_PRECISION,
        M5FastMotionModel,
        decode_soma30_batch_vectorized,
        resolve_denoiser_precision,
    )
except Exception:
    DEFAULT_DENOISER_PRECISION = "q8"  # type: ignore[assignment]
    M5FastMotionModel = None  # type: ignore[assignment]
    decode_soma30_batch_vectorized = None  # type: ignore[assignment]
    resolve_denoiser_precision = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Canonical SOMA-30 & SOMA-77 Skeleton Definitions
# Matches src/engine/skeletonRetargeter.ts exactly.
# ---------------------------------------------------------------------------

SkeletonId = Literal["somaskel30", "somaskel77"]
EngineModeArg = Literal["auto", "mlx", "benchmark-mlx"]
EngineModePublic = Literal["mlx", "benchmark-mlx", "offline"]
ActivationFlag = Literal["bf16", "fp16", "fp32"]
ActivationPublic = Literal["bfloat16", "float16", "float32"]
CacheTier = Literal["ram", "ssd", "miss"]

SOMASKEL30_JOINT_NAMES: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "Jaw",
    "LeftEye",
    "RightEye",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumbEnd",
    "LeftHandMiddleEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumbEnd",
    "RightHandMiddleEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)

SOMASKEL30_PARENTS: tuple[int, ...] = (
    -1,  # 0 Hips
    0,   # 1 Spine1
    1,   # 2 Spine2
    2,   # 3 Chest
    3,   # 4 Neck1
    4,   # 5 Neck2
    5,   # 6 Head
    6,   # 7 Jaw
    6,   # 8 LeftEye
    6,   # 9 RightEye
    3,   # 10 LeftShoulder
    10,  # 11 LeftArm
    11,  # 12 LeftForeArm
    12,  # 13 LeftHand
    13,  # 14 LeftHandThumbEnd
    13,  # 15 LeftHandMiddleEnd
    3,   # 16 RightShoulder
    16,  # 17 RightArm
    17,  # 18 RightForeArm
    18,  # 19 RightHand
    19,  # 20 RightHandThumbEnd
    19,  # 21 RightHandMiddleEnd
    0,   # 22 LeftLeg
    22,  # 23 LeftShin
    23,  # 24 LeftFoot
    24,  # 25 LeftToeBase
    0,   # 26 RightLeg
    26,  # 27 RightShin
    27,  # 28 RightFoot
    28,  # 29 RightToeBase
)

_SOMA_HAND_FINGERS: tuple[str, ...] = (
    "Thumb1", "Thumb2", "Thumb3", "ThumbEnd",
    "IndexMeta", "Index1", "Index2", "Index3", "IndexEnd",
    "MiddleMeta", "Middle1", "Middle2", "Middle3", "MiddleEnd",
    "RingMeta", "Ring1", "Ring2", "Ring3", "RingEnd",
    "PinkyMeta", "Pinky1", "Pinky2", "Pinky3", "PinkyEnd",
)


def _build_somaskel77() -> tuple[tuple[str, ...], tuple[int, ...]]:
    names: list[str] = [
        "Hips",
        "Spine1",
        "Spine2",
        "Chest",
        "Neck1",
        "Neck2",
        "Head",
        "HeadEnd",
        "Jaw",
        "LeftEye",
        "RightEye",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        *[f"LeftHand{f}" for f in _SOMA_HAND_FINGERS],
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
        *[f"RightHand{f}" for f in _SOMA_HAND_FINGERS],
        "LeftLeg",
        "LeftShin",
        "LeftFoot",
        "LeftToeBase",
        "LeftToeEnd",
        "RightLeg",
        "RightShin",
        "RightFoot",
        "RightToeBase",
        "RightToeEnd",
    ]
    parents: list[int] = [
        -1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 6,  # 0..10 Hips..RightEye
        3, 11, 12, 13,  # 11..14 LeftShoulder..LeftHand
    ]

    def push_fingers(hand_idx: int) -> None:
        t0 = len(parents)
        parents.extend((hand_idx, t0, t0 + 1, t0 + 2))
        for _ in range(4):
            f0 = len(parents)
            parents.extend((hand_idx, f0, f0 + 1, f0 + 2, f0 + 3))

    push_fingers(14)  # 15..38
    r_sh = len(parents)  # 39
    parents.extend((3, r_sh, r_sh + 1, r_sh + 2))  # 39..42
    push_fingers(r_sh + 3)  # 43..66
    l_leg = len(parents)  # 67
    parents.extend((0, l_leg, l_leg + 1, l_leg + 2, l_leg + 3))  # 67..71
    r_leg = len(parents)  # 72
    parents.extend((0, r_leg, r_leg + 1, r_leg + 2, r_leg + 3))  # 72..76
    assert len(names) == 77 and len(parents) == 77
    return tuple(names), tuple(parents)


SOMASKEL77_JOINT_NAMES, SOMASKEL77_PARENTS = _build_somaskel77()

INSTALL_COMMAND = "bash scripts/install_kimodo_m5.sh"
START_COMMAND = "npm run kimodo:server"
DEFAULT_MODEL_ID = "Fendercorp/Kimodo-MLX"
BYTES_PER_GB = float(1024 ** 3)


# ---------------------------------------------------------------------------
# Domain State Machine & Typed Models
# ---------------------------------------------------------------------------

class EngineState(str, Enum):
    BOOTING = "booting"
    WEIGHTS_MISSING = "weights_missing"
    READY = "ready"
    GENERATING = "generating"
    BENCHMARK_MLX = "benchmark_mlx"
    ERROR = "error"


@dataclass(frozen=True)
class M5RuntimeConfig:
    host: str = "127.0.0.1"
    port: int = 8788
    engine_mode: EngineModeArg = "auto"
    activations: ActivationFlag = "bf16"
    wired_limit_gb: Optional[float] = None
    cache_limit_gb: Optional[float] = None
    soft_memory_threshold: float = 0.85
    hard_memory_threshold: float = 0.95
    keep_warm_interval: float = 0.5
    keep_warm_window: float = 300.0
    idle_release: bool = True
    ram_cache_entries: int = 64
    parent_pid: Optional[int] = None
    kimodo_root: Path = Path(".kimodo")
    kimodo_mlx_dir: Path = Path(".kimodo/kimodo-mlx")
    model_dir: Path = Path(".kimodo/weights")
    cache_dir: Path = Path(".kimodo/cache/embeddings")
    motions_dir: Path = Path(".kimodo/motions")
    default_skeleton: SkeletonId = "somaskel30"
    model_id: str = DEFAULT_MODEL_ID


@dataclass
class CacheStats:
    ramHits: int = 0
    ssdHits: int = 0
    misses: int = 0
    ramEntries: int = 0
    ssdEntries: int = 0
    ssdBytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "ramHits": self.ramHits,
            "ssdHits": self.ssdHits,
            "misses": self.misses,
            "ramEntries": self.ramEntries,
            "ssdEntries": self.ssdEntries,
            "ssdBytes": self.ssdBytes,
        }


@dataclass(frozen=True)
class GenerateParams:
    prompt: str
    duration: float = 4.0
    seed: int = 42
    skeleton: SkeletonId = "somaskel30"
    frontal_lock: bool = True
    num_steps: int = 25
    name: Optional[str] = None

    @classmethod
    def from_payload(cls, raw: Any, default_skeleton: SkeletonId = "somaskel30") -> "GenerateParams":
        if not isinstance(raw, dict):
            raise ValidationError("Request body must be a JSON object.")

        prompt_val = raw.get("prompt")
        if not isinstance(prompt_val, str) or not prompt_val.strip():
            raise ValidationError("`prompt` must be a non-empty string.")
        prompt = prompt_val.strip()
        if len(prompt) > 2000:
            raise ValidationError("`prompt` exceeds maximum length of 2000 characters.")

        raw_duration = raw.get("duration", 4.0)
        if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            raise ValidationError("`duration` must be a number between 1.0 and 10.0.")
        duration = float(raw_duration)
        if not math.isfinite(duration) or duration < 1.0 or duration > 10.0:
            raise ValidationError("`duration` must be between 1.0 and 10.0 seconds.")

        raw_seed = raw.get("seed")
        if raw_seed is None:
            seed = random.randint(1, 2_147_483_647)
        elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
            raise ValidationError("`seed` must be an integer.")
        else:
            seed = int(raw_seed) & 0x7FFFFFFF

        raw_skeleton = raw.get("skeleton", default_skeleton)
        if raw_skeleton not in ("somaskel30", "somaskel77"):
            raise ValidationError("`skeleton` must be 'somaskel30' or 'somaskel77'.")
        skeleton: SkeletonId = raw_skeleton

        raw_frontal = raw.get("frontalLock", True)
        if not isinstance(raw_frontal, bool):
            raise ValidationError("`frontalLock` must be a boolean.")
        frontal_lock = raw_frontal

        raw_steps = raw.get("numSteps", 25)
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, int):
            raise ValidationError("`numSteps` must be an integer between 8 and 100.")
        if raw_steps < 8 or raw_steps > 100:
            raise ValidationError("`numSteps` must be between 8 and 100.")
        num_steps = int(raw_steps)

        raw_name = raw.get("name")
        if raw_name is not None:
            if not isinstance(raw_name, str):
                raise ValidationError("`name` must be a string if provided.")
            name = raw_name.strip()[:120] or None
        else:
            name = None

        return cls(
            prompt=prompt,
            duration=duration,
            seed=seed,
            skeleton=skeleton,
            frontal_lock=frontal_lock,
            num_steps=num_steps,
            name=name,
        )


class ValidationError(ValueError):
    """Raised when incoming boundary JSON fails schema validation."""


class MemoryPressureError(RuntimeError):
    """Raised when active unified memory exceeds the hard threshold."""


class EngineUnavailableError(RuntimeError):
    """Raised when generation is requested while weights are missing or engine errored."""

    def __init__(self, message: str, state: EngineState, hint: str = "") -> None:
        super().__init__(message)
        self.state = state
        self.hint = hint


# ---------------------------------------------------------------------------
# Activation Dtype Mapping
# ---------------------------------------------------------------------------

def resolve_activation_dtype(flag: ActivationFlag) -> tuple[Any, ActivationPublic]:
    if mx is None:
        fallback_map: dict[ActivationFlag, ActivationPublic] = {
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32",
        }
        return None, fallback_map[flag]
    if flag == "bf16":
        return mx.bfloat16, "bfloat16"
    if flag == "fp16":
        return mx.float16, "float16"
    return mx.float32, "float32"


# ---------------------------------------------------------------------------
# 2-Tier Prompt Embedding Cache (RAM LRU + Persistent SSD Safetensors)
# ---------------------------------------------------------------------------

class PromptEmbeddingCache:
    """oMLX/Splash-style 2-tier cache: Tier 1 RAM LRU + Tier 2 SSD safetensors (.npz fallback)."""

    def __init__(self, cache_dir: Path, max_ram_entries: int = 64) -> None:
        self._cache_dir = cache_dir
        self._max_ram_entries = max(1, int(max_ram_entries))
        self._ram: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()
        self._stats = CacheStats()
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._rescan_ssd_stats_locked()

    @staticmethod
    def make_key(prompt: str, model_tag: str, activation_dtype: str) -> str:
        normalized = " ".join(prompt.strip().lower().split())
        raw = f"{model_tag}|{activation_dtype}|{normalized}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _entry_paths(self, key: str) -> tuple[Path, Path]:
        return (
            self._cache_dir / f"{key}.safetensors",
            self._cache_dir / f"{key}.npz",
        )

    def _rescan_ssd_stats_locked(self) -> None:
        count = 0
        total_bytes = 0
        if self._cache_dir.exists():
            for entry in self._cache_dir.iterdir():
                if entry.is_file() and entry.suffix in (".safetensors", ".npz"):
                    count += 1
                    try:
                        total_bytes += entry.stat().st_size
                    except OSError:
                        pass
        self._stats.ssdEntries = count
        self._stats.ssdBytes = total_bytes
        self._stats.ramEntries = len(self._ram)

    def _put_ram_locked(self, key: str, arr: Any) -> None:
        if key in self._ram:
            self._ram.move_to_end(key)
        self._ram[key] = arr
        while len(self._ram) > self._max_ram_entries:
            self._ram.popitem(last=False)
        self._stats.ramEntries = len(self._ram)

    def _save_ssd(self, key: str, np_arr: np.ndarray) -> None:
        st_path, npz_path = self._entry_paths(key)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        np_f32 = np.ascontiguousarray(np_arr, dtype=np.float32)

        if HAS_SAFETENSORS and safetensors_save_file is not None:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".safetensors.tmp", dir=str(self._cache_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                safetensors_save_file({"embedding": np_f32}, str(tmp_path))
                os.replace(tmp_path, st_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        else:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".npz.tmp", dir=str(self._cache_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                with open(tmp_path, "wb") as fh:
                    np.savez(fh, embedding=np_f32)
                os.replace(tmp_path, npz_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

    def _load_ssd(self, key: str) -> Optional[np.ndarray]:
        st_path, npz_path = self._entry_paths(key)
        if HAS_SAFETENSORS and safetensors_load_file is not None and st_path.is_file():
            try:
                tensors = safetensors_load_file(str(st_path))
                arr = tensors.get("embedding")
                if arr is not None:
                    return np.asarray(arr, dtype=np.float32)
            except Exception:
                st_path.unlink(missing_ok=True)
        if npz_path.is_file():
            try:
                with np.load(npz_path) as data:
                    if "embedding" in data:
                        return np.asarray(data["embedding"], dtype=np.float32)
            except Exception:
                npz_path.unlink(missing_ok=True)
        return None

    def get_or_compute(
        self,
        key: str,
        mx_dtype: Any,
        compute_fn: Any,
    ) -> tuple[Any, CacheTier]:
        with self._lock:
            cached = self._ram.get(key)
            if cached is not None:
                self._ram.move_to_end(key)
                self._stats.ramHits += 1
                self._stats.ramEntries = len(self._ram)
                return cached, "ram"

        ssd_np = self._load_ssd(key)
        if ssd_np is not None:
            arr = mx.array(ssd_np, dtype=mx_dtype) if mx is not None else ssd_np
            if mx is not None:
                mx.eval(arr)
            with self._lock:
                self._put_ram_locked(key, arr)
                self._stats.ssdHits += 1
                self._rescan_ssd_stats_locked()
            return arr, "ssd"

        computed = compute_fn()
        if mx is not None:
            mx.eval(computed)
            np_arr = np.asarray(computed.astype(mx.float32))
        else:
            np_arr = np.asarray(computed, dtype=np.float32)

        self._save_ssd(key, np_arr)
        with self._lock:
            self._put_ram_locked(key, computed)
            self._stats.misses += 1
            self._rescan_ssd_stats_locked()
        return computed, "miss"

    def clear_ram(self, include_ssd: bool = False) -> tuple[int, int]:
        with self._lock:
            ram_cleared = len(self._ram)
            self._ram.clear()
            ssd_cleared = 0
            if include_ssd and self._cache_dir.exists():
                for entry in self._cache_dir.iterdir():
                    if entry.is_file() and entry.suffix in (".safetensors", ".npz"):
                        try:
                            entry.unlink()
                            ssd_cleared += 1
                        except OSError:
                            pass
            self._rescan_ssd_stats_locked()
            return ram_cleared, ssd_cleared

    def snapshot_stats(self) -> CacheStats:
        with self._lock:
            self._rescan_ssd_stats_locked()
            return CacheStats(
                ramHits=self._stats.ramHits,
                ssdHits=self._stats.ssdHits,
                misses=self._stats.misses,
                ramEntries=self._stats.ramEntries,
                ssdEntries=self._stats.ssdEntries,
                ssdBytes=self._stats.ssdBytes,
            )


# ---------------------------------------------------------------------------
# Pure Forward Kinematics for SOMA-30 & SOMA-77 (Y-up, Facing +Z)
# Character's Left = +X (Viewer's Right), Up = +Y, Forward = +Z
# ---------------------------------------------------------------------------

def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([o, z, z], axis=-1),
        np.stack([z, c, -s], axis=-1),
        np.stack([z, s, c], axis=-1),
    ], axis=-2)


def _rot_y(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([z, o, z], axis=-1),
        np.stack([-s, z, c], axis=-1),
    ], axis=-2)


def _rot_z(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, -s, z], axis=-1),
        np.stack([s, c, z], axis=-1),
        np.stack([z, z, o], axis=-1),
    ], axis=-2)


def _euler_xyz(rx: np.ndarray, ry: np.ndarray, rz: np.ndarray) -> np.ndarray:
    return _rot_z(rz) @ _rot_y(ry) @ _rot_x(rx)


# Local bone offsets from parent in meters (SOMA-30, Y-up, facing +Z, Left=+X)
_SOMA30_OFFSETS = np.array([
    [0.00, 0.95, 0.00],    # 0 Hips (root world base)
    [0.00, 0.12, 0.00],    # 1 Spine1
    [0.00, 0.13, 0.00],    # 2 Spine2
    [0.00, 0.14, 0.00],    # 3 Chest
    [0.00, 0.10, 0.00],    # 4 Neck1
    [0.00, 0.06, 0.00],    # 5 Neck2
    [0.00, 0.08, 0.00],    # 6 Head
    [0.00, -0.04, 0.06],   # 7 Jaw
    [0.032, 0.04, 0.08],   # 8 LeftEye
    [-0.032, 0.04, 0.08],  # 9 RightEye
    [0.07, 0.05, 0.00],    # 10 LeftShoulder (collar)
    [0.11, -0.01, 0.00],   # 11 LeftArm (upper arm start)
    [0.03, -0.27, 0.00],   # 12 LeftForeArm (elbow)
    [0.02, -0.25, 0.01],   # 13 LeftHand (wrist)
    [-0.01, -0.07, 0.05],  # 14 LeftHandThumbEnd
    [0.00, -0.12, 0.00],   # 15 LeftHandMiddleEnd
    [-0.07, 0.05, 0.00],   # 16 RightShoulder (collar)
    [-0.11, -0.01, 0.00],  # 17 RightArm (upper arm start)
    [-0.03, -0.27, 0.00],  # 18 RightForeArm (elbow)
    [-0.02, -0.25, 0.01],  # 19 RightHand (wrist)
    [0.01, -0.07, 0.05],   # 20 RightHandThumbEnd
    [0.00, -0.12, 0.00],   # 21 RightHandMiddleEnd
    [0.10, -0.05, 0.00],   # 22 LeftLeg
    [0.00, -0.42, 0.00],   # 23 LeftShin
    [0.00, -0.41, 0.00],   # 24 LeftFoot
    [0.00, -0.05, 0.14],   # 25 LeftToeBase
    [-0.10, -0.05, 0.00],  # 26 RightLeg
    [0.00, -0.42, 0.00],   # 27 RightShin
    [0.00, -0.41, 0.00],   # 28 RightFoot
    [0.00, -0.05, 0.14],   # 29 RightToeBase
], dtype=np.float64)


def _classify_prompt_archetype(prompt: str) -> str:
    p = prompt.lower()
    if any(k in p for k in ("wave", "waving", "waved", "hello", "greet", "bye", "farewell", "salute", "saluting", "挥手", "招手", "打招呼", "再见")):
        return "wave"
    if any(k in p for k in ("cheer", "celebrat", "happy", "happily", "clap", "applau", "yay", "victory", "excit", "jump", "hooray", "开心", "高兴", "鼓掌", "欢呼", "庆祝", "跳跃")):
        return "cheer"
    if any(k in p for k in ("bow", "curtsy", "thank", "鞠躬", "感谢", "行礼")):
        return "bow"
    if any(k in p for k in ("nod", "agree", "yes", "affirm", "点头", "同意")):
        return "nod"
    if any(k in p for k in ("shake", "shaking", "shook", "disagree", "deny", "refus", "摇头", "拒绝")):
        return "shake"
    if any(k in p for k in ("think", "ponder", "wonder", "chin", "curious", "思考", "沉思", "疑惑", "托腮")):
        return "think"
    if any(k in p for k in ("talk", "speak", "explain", "present", "chat", "说话", "讲解", "聊天", "介绍")):
        return "talk"
    return "idle"


def _synthesize_soma30_fk(
    latent_traj: np.ndarray,
    prompt: str,
    fps: int,
    frontal_lock: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Produce anatomically valid SOMA-30 world joint positions [T, 30, 3] and
    orthonormal rotation matrices [T, 30, 3, 3] driven by the MLX-denoised
    latent trajectory and prompt kinematics.
    """
    frames = latent_traj.shape[0]
    t = np.arange(frames, dtype=np.float64) / float(fps)
    duration = max(float(frames) / float(fps), 1e-3)
    phase = t / duration
    envelope = np.sin(np.clip(phase, 0.0, 1.0) * math.pi)
    smooth_env = np.power(envelope, 0.65)

    # Smooth normalized MLX latent channels for organic per-seed modulation
    def lat(ch: int, scale: float) -> np.ndarray:
        raw = latent_traj[:, ch % latent_traj.shape[1]].astype(np.float64)
        # Moving-average smooth so MLX denoised latent adds natural motion variance
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
        padded = np.pad(raw, (2, 2), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
        return np.tanh(smoothed) * scale

    archetype = _classify_prompt_archetype(prompt)
    two_hand = any(k in prompt.lower() for k in ("both", "two hands", "double"))

    # Local joint Euler angles (rx=pitch, ry=yaw, rz=roll) for 30 joints
    rx = np.zeros((frames, 30), dtype=np.float64)
    ry = np.zeros((frames, 30), dtype=np.float64)
    rz = np.zeros((frames, 30), dtype=np.float64)

    # Subtle universal breathing + MLX organic sway
    breath = np.sin(2.0 * math.pi * 0.32 * t)
    sway = np.sin(2.0 * math.pi * 0.25 * t)
    yaw_scale = 0.25 if frontal_lock else 1.0

    # Root translation (gentle breathing bounce / weight shift)
    root_shift = np.zeros((frames, 3), dtype=np.float64)
    root_shift[:, 0] = 0.015 * sway + lat(0, 0.008)
    root_shift[:, 1] = 0.008 * breath + lat(1, 0.004)
    root_shift[:, 2] = lat(2, 0.006) * yaw_scale

    # Spine & Chest baseline
    rx[:, 1] = 0.015 * breath + lat(3, 0.015)
    rz[:, 1] = 0.02 * sway + lat(4, 0.012)
    rx[:, 2] = 0.02 * breath + lat(5, 0.015)
    rx[:, 3] = 0.025 * breath + lat(6, 0.015)
    ry[:, 3] = (0.04 * sway + lat(7, 0.03)) * yaw_scale

    # Head / Neck baseline
    rx[:, 4] = 0.02 * np.sin(2.0 * math.pi * 0.45 * t) + lat(8, 0.02)
    ry[:, 5] = (0.05 * np.sin(2.0 * math.pi * 0.35 * t) + lat(9, 0.03)) * yaw_scale
    rz[:, 6] = 0.03 * np.sin(2.0 * math.pi * 0.3 * t + 0.5) + lat(10, 0.02)

    # Relaxed arms baseline (slightly away from torso, gentle elbow flexion)
    rz[:, 11] = 0.14 + 0.03 * breath + lat(11, 0.03)   # LeftArm outward (+Z rotates -Y toward +X)
    rx[:, 12] = -0.18 + lat(12, 0.03)                  # LeftForeArm gentle forward bend
    rz[:, 17] = -0.14 - 0.03 * breath + lat(13, 0.03)  # RightArm outward (-Z rotates -Y toward -X)
    rx[:, 18] = -0.18 + lat(14, 0.03)                  # RightForeArm gentle forward bend

    if archetype == "wave":
        # Raise right arm high & wave forearm/wrist smoothly
        wave_osc = np.sin(2.0 * math.pi * 2.2 * t)
        rz[:, 16] = -0.18 * smooth_env                                      # RightShoulder lift
        rz[:, 17] = -0.14 - (2.15 + lat(15, 0.08)) * smooth_env             # RightArm raised high
        rx[:, 17] = -0.22 * smooth_env                                      # slight forward angle
        rz[:, 18] = (-0.55 + 0.42 * wave_osc) * smooth_env                  # RightForeArm wave
        rx[:, 18] = -0.30 * smooth_env
        rz[:, 19] = 0.25 * wave_osc * smooth_env                            # RightHand follow-through
        rz[:, 6] += 0.14 * smooth_env + 0.04 * wave_osc * smooth_env        # cheerful head tilt
        ry[:, 6] += 0.06 * smooth_env * yaw_scale
        rz[:, 3] += 0.06 * smooth_env
        if two_hand:
            rz[:, 10] = 0.18 * smooth_env
            rz[:, 11] = 0.14 + (2.10 + lat(16, 0.08)) * smooth_env
            rx[:, 11] = -0.22 * smooth_env
            rz[:, 12] = (0.55 - 0.42 * wave_osc) * smooth_env
            rx[:, 12] = -0.30 * smooth_env
            rz[:, 13] = -0.25 * wave_osc * smooth_env

    elif archetype == "cheer":
        pump = 0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * t)
        root_shift[:, 1] += 0.045 * pump * smooth_env
        rx[:, 3] -= 0.08 * smooth_env  # chest lifted
        # Both arms raised in celebratory V with rhythmic pump
        rz[:, 10] = 0.22 * smooth_env
        rz[:, 11] = 0.14 + (2.35 + 0.22 * pump + lat(15, 0.06)) * smooth_env
        rx[:, 11] = -0.20 * smooth_env
        rz[:, 12] = (-0.20 - 0.25 * (1.0 - pump)) * smooth_env
        rx[:, 12] = -0.28 * smooth_env

        rz[:, 16] = -0.22 * smooth_env
        rz[:, 17] = -0.14 - (2.35 + 0.22 * pump + lat(16, 0.06)) * smooth_env
        rx[:, 17] = -0.20 * smooth_env
        rz[:, 18] = (0.20 + 0.25 * (1.0 - pump)) * smooth_env
        rx[:, 18] = -0.28 * smooth_env

        rx[:, 6] -= 0.10 * pump * smooth_env  # joyful upward chin
        rz[:, 6] += 0.08 * np.sin(2.0 * math.pi * 1.0 * t) * smooth_env

    elif archetype == "nod":
        nod_wave = np.sin(2.0 * math.pi * 1.35 * t)
        rx[:, 4] += 0.14 * nod_wave * smooth_env
        rx[:, 6] += 0.28 * nod_wave * smooth_env
        rx[:, 3] += 0.04 * nod_wave * smooth_env

    elif archetype == "bow":
        rx[:, 1] += 0.22 * smooth_env
        rx[:, 2] += 0.24 * smooth_env
        rx[:, 3] += 0.18 * smooth_env
        rx[:, 4] += 0.16 * smooth_env
        rx[:, 6] += 0.20 * smooth_env
        rx[:, 11] += 0.12 * smooth_env
        rx[:, 17] += 0.12 * smooth_env

    elif archetype == "shake":
        shake_wave = np.sin(2.0 * math.pi * 1.6 * t)
        ry[:, 5] += 0.18 * shake_wave * smooth_env
        ry[:, 6] += 0.34 * shake_wave * smooth_env
        rz[:, 6] += 0.05 * shake_wave * smooth_env

    elif archetype == "think":
        # Right hand lifted toward chin, head tilted thoughtfully
        rz[:, 17] = -0.14 - 0.55 * smooth_env
        rx[:, 17] = -0.85 * smooth_env
        rx[:, 18] = -1.35 * smooth_env
        rz[:, 18] = 0.45 * smooth_env
        rz[:, 6] += 0.18 * smooth_env
        rx[:, 6] += 0.08 * smooth_env
        ry[:, 6] -= 0.12 * smooth_env * yaw_scale

    elif archetype == "talk":
        g1 = np.sin(2.0 * math.pi * 0.9 * t)
        g2 = np.cos(2.0 * math.pi * 0.65 * t)
        rx[:, 11] = -0.45 * smooth_env + 0.14 * g1 * smooth_env
        rx[:, 12] = -0.95 * smooth_env + 0.18 * g2 * smooth_env
        rz[:, 11] = 0.22 + 0.12 * g1 * smooth_env
        rx[:, 17] = -0.42 * smooth_env - 0.14 * g2 * smooth_env
        rx[:, 18] = -0.90 * smooth_env + 0.18 * g1 * smooth_env
        rz[:, 17] = -0.22 - 0.12 * g2 * smooth_env
        rx[:, 6] += 0.08 * g1 * smooth_env
        ry[:, 6] += 0.10 * g2 * smooth_env * yaw_scale
        rx[:, 7] += 0.10 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.5 * t)) * smooth_env  # Jaw speech

    # Forward Kinematics traversal (parents always < child index)
    positions = np.zeros((frames, 30, 3), dtype=np.float64)
    global_rots = np.zeros((frames, 30, 3, 3), dtype=np.float64)

    for j in range(30):
        local_r = _euler_xyz(rx[:, j], ry[:, j], rz[:, j])  # [T, 3, 3]
        parent = SOMASKEL30_PARENTS[j]
        if parent < 0:
            global_rots[:, j] = local_r
            positions[:, j] = _SOMA30_OFFSETS[j] + root_shift
        else:
            p_rot = global_rots[:, parent]  # [T, 3, 3]
            global_rots[:, j] = p_rot @ local_r
            offset_world = np.einsum("tij,j->ti", p_rot, _SOMA30_OFFSETS[j])
            positions[:, j] = positions[:, parent] + offset_world

    return positions, global_rots


def _expand_soma30_to_soma77(
    pos30: np.ndarray,
    rot30: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand a 30-joint SOMA-30 pose sequence to full SOMA-77 with exact parent hierarchy."""
    frames = pos30.shape[0]
    pos77 = np.zeros((frames, 77, 3), dtype=np.float64)
    rot77 = np.broadcast_to(np.eye(3, dtype=np.float64), (frames, 77, 3, 3)).copy()

    # Map shared joints by exact joint name
    name_to_idx30 = {n: i for i, n in enumerate(SOMASKEL30_JOINT_NAMES)}
    name_to_idx77 = {n: i for i, n in enumerate(SOMASKEL77_JOINT_NAMES)}

    for j_name, idx30 in name_to_idx30.items():
        if j_name in name_to_idx77:
            idx77 = name_to_idx77[j_name]
            pos77[:, idx77] = pos30[:, idx30]
            rot77[:, idx77] = rot30[:, idx30]

    # HeadEnd (index 7, parent Head = 6)
    head_rot = rot77[:, 6]
    pos77[:, 7] = pos77[:, 6] + np.einsum("tij,j->ti", head_rot, np.array([0.0, 0.14, 0.0]))
    rot77[:, 7] = head_rot

    # Populate 24 finger joints per hand from LeftHand (14) and RightHand (42)
    def fill_hand(hand_idx: int, side_sign: float) -> None:
        h_rot = rot77[:, hand_idx]
        h_pos = pos77[:, hand_idx]
        # Thumb chain: 4 joints
        thumb_base = hand_idx + 1
        thumb_offsets = (
            np.array([-0.025 * side_sign, -0.025, 0.02]),
            np.array([-0.015 * side_sign, -0.020, 0.015]),
            np.array([-0.010 * side_sign, -0.018, 0.012]),
            np.array([-0.008 * side_sign, -0.015, 0.010]),
        )
        prev_pos = h_pos
        for k, off in enumerate(thumb_offsets):
            idx = thumb_base + k
            pos77[:, idx] = prev_pos + np.einsum("tij,j->ti", h_rot, off)
            rot77[:, idx] = h_rot
            prev_pos = pos77[:, idx]

        # 4 fingers (Index, Middle, Ring, Pinky) x 5 joints
        lateral = (0.022, 0.006, -0.010, -0.024)
        for f_i, lat_z in enumerate(lateral):
            f_base = hand_idx + 5 + f_i * 5
            seg_offsets = (
                np.array([0.0, -0.045, lat_z]),
                np.array([0.0, -0.025, 0.0]),
                np.array([0.0, -0.022, 0.0]),
                np.array([0.0, -0.018, 0.0]),
                np.array([0.0, -0.014, 0.0]),
            )
            prev_pos = h_pos
            for k, off in enumerate(seg_offsets):
                idx = f_base + k
                pos77[:, idx] = prev_pos + np.einsum("tij,j->ti", h_rot, off)
                rot77[:, idx] = h_rot
                prev_pos = pos77[:, idx]

    fill_hand(14, 1.0)
    fill_hand(42, -1.0)

    # LeftToeEnd (71, parent 70) and RightToeEnd (76, parent 75)
    for toe_idx, end_idx in ((70, 71), (75, 76)):
        t_rot = rot77[:, toe_idx]
        pos77[:, end_idx] = pos77[:, toe_idx] + np.einsum("tij,j->ti", t_rot, np.array([0.0, 0.0, 0.05]))
        rot77[:, end_idx] = t_rot

    return pos77, rot77


# ---------------------------------------------------------------------------
# Kimodo MLX Engine (M5 Pro 64GB Runtime + Real Loader + Benchmark Pipeline)
# ---------------------------------------------------------------------------

_M5_TEXT_PROJ_SPECS: tuple[tuple[str, str], ...] = (
    ("attn_q", "attn_q_proj"),
    ("attn_k", "attn_k_proj"),
    ("attn_v", "attn_v_proj"),
    ("attn_output", "attn_o_proj"),
    ("ffn_gate", "ffn_gate_proj"),
    ("ffn_up", "ffn_up_proj"),
    ("ffn_down", "ffn_down_proj"),
)
_M5_TEXT_SNAPSHOT_FORMAT = "kimodo_m5_llm2vec_q4_v1"
_M5_TOKENIZER_SNAPSHOT_FORMAT = "kimodo_m5_tokenizer_v1"
_M5_TEXT_Q4_GROUP_SIZE = 64
_M5_TEXT_Q4_BITS = 4
_M5_TEXT_NUM_LAYERS = 32
_FRONTAL_LOCK_PREFIX = "standing in place facing forward, "
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


@dataclass(frozen=True)
class _SomaPromptRule:
    keywords: tuple[str, ...]
    motion_en: str


_SOMA_PROMPT_RULES: tuple[_SomaPromptRule, ...] = (
    _SomaPromptRule(
        ("双手挥手", "再见", "拜拜"),
        "raising both hands and waving cheerfully side to side",
    ),
    _SomaPromptRule(
        ("挥手", "招手", "打招呼", "你好", "嗨"),
        "raising right hand high and waving happily side to side in greeting",
    ),
    _SomaPromptRule(
        ("鼓掌", "拍手"),
        "raising both hands in front of chest and clapping enthusiastically",
    ),
    _SomaPromptRule(
        ("鞠躬", "感谢", "谢谢", "行礼"),
        "bowing upper body politely forward and rising back upright",
    ),
    _SomaPromptRule(
        ("跳舞", "摇摆", "律动"),
        "swaying upper body rhythmically side to side with cheerful arm dance gestures",
    ),
    _SomaPromptRule(
        ("点头", "赞同", "同意", "好的"),
        "nodding head warmly twice in agreement with relaxed shoulders",
    ),
    _SomaPromptRule(
        ("摇头", "拒绝", "不要", "不行"),
        "shaking head gently side to side and waving right hand lightly",
    ),
    _SomaPromptRule(
        ("睡觉", "犯困", "打盹", "打哈欠"),
        "drowsy sleepy upper body swaying slowly and gently with head nodding downward",
    ),
    _SomaPromptRule(
        ("生气", "愤怒", "叉腰", "哼"),
        "placing hands firmly near hips and tilting head sharply in annoyance",
    ),
    _SomaPromptRule(
        ("大笑", "哈哈", "笑"),
        "laughing heartily with upper body bouncing joyfully, head tilting slightly back and hands gesturing cheerfully near chest",
    ),
    _SomaPromptRule(
        ("惊讶", "震惊", "吓"),
        "recoiling slightly back in surprise with both hands raised defensively near shoulders",
    ),
    _SomaPromptRule(
        ("害羞", "不好意思", "脸红"),
        "shyly tilting head down slightly and gently bringing hands together near chest",
    ),
    _SomaPromptRule(
        ("难过", "伤心", "委屈"),
        "slumping shoulders slightly and lowering head gently in sadness",
    ),
    _SomaPromptRule(
        ("欢呼", "开心", "高兴", "庆祝", "耶"),
        "raising both arms happily in celebration with upbeat upper body bounce",
    ),
    _SomaPromptRule(
        ("思考", "沉思", "疑惑", "困惑", "托腮", "想"),
        "tilting head curiously to the side and raising right hand gently toward chin in thought",
    ),
)


def _translate_prompt_for_soma(prompt: str, frontal_lock: bool = True) -> str:
    cleaned = prompt.strip()
    if not cleaned:
        return ""
    for rule in _SOMA_PROMPT_RULES:
        if any(kw in cleaned for kw in rule.keywords):
            return f"{_FRONTAL_LOCK_PREFIX}{rule.motion_en}" if frontal_lock else rule.motion_en
    if _CJK_CHAR_RE.search(cleaned):
        return (
            f"{_FRONTAL_LOCK_PREFIX}expressive upper body gesture: {cleaned}"
            if frontal_lock
            else f"expressive upper body gesture: {cleaned}"
        )
    if frontal_lock and "facing forward" not in cleaned.lower():
        return f"{_FRONTAL_LOCK_PREFIX}{cleaned}"
    return cleaned


class KimodoM5Engine:
    """Manages MLX runtime tuning, memory guard, keep-warm, 2-tier cache, and generation."""

    def __init__(self, config: M5RuntimeConfig) -> None:
        self.config = config
        self._state_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._stop_event = threading.Event()

        self._state: EngineState = EngineState.BOOTING
        self._engine_mode: EngineModePublic = "offline"
        self._status_message: str = "Booting Kimodo MLX runtime..."
        self._model_id: Optional[str] = config.model_id

        # Hardware & memory runtime metadata
        self._device_name: str = "Unknown"
        self._architecture: str = "unknown"
        self._mlx_version: str = getattr(mx, "__version__", "unavailable") if mx is not None else "unavailable"
        self._memory_total_bytes: int = 0
        self._max_rec_bytes: int = 0
        self._wired_limit_bytes: int = 0
        self._cache_limit_bytes: int = 0
        self._nax_enabled: bool = False
        self._activation_mx_dtype: Any = None
        self._activation_public: ActivationPublic = "bfloat16"

        # GPU keep-warm state
        self._last_activity_ts: float = time.monotonic()
        self._keep_warm_active: bool = False
        self._keep_warm_ticks: int = 0
        self._keep_warm_thread: Optional[threading.Thread] = None
        self._keep_warm_a: Any = None
        self._keep_warm_b: Any = None

        # Compiled MLX benchmark kernels & weights
        self._compiled_keep_warm: Any = None
        self._compiled_prompt_encode: Any = None
        self._compiled_denoise_step: Any = None
        self._enc_w1: Any = None
        self._enc_w2: Any = None
        self._den_w1: Any = None
        self._den_w2: Any = None
        self._den_cond: Any = None

        # Real kimodo_mlx adapter handles (when installed & weights present)
        self._real_kimodo_module: Any = None
        self._real_kimodo_model: Any = None
        self._real_text_encoder: Any = None
        self._real_m5_merged_layers: Optional[list[dict[str, Any]]] = None
        self._compiled_m5_text_forward: Any = None
        self._real_weights_path: Optional[Path] = None
        self._real_text_path: Optional[Path] = None

        # 2-tier prompt embedding cache
        self.cache = PromptEmbeddingCache(config.cache_dir, max_ram_entries=config.ram_cache_entries)

        # Ensure motions directory exists so health count never crashes
        config.motions_dir.mkdir(parents=True, exist_ok=True)

    # ---- Initialization & Hardware Tuning ----

    def initialize(self) -> None:
        if mx is None:
            self._set_state(
                EngineState.ERROR,
                "offline",
                f"MLX import failed: {MLX_IMPORT_ERROR}. Run `{INSTALL_COMMAND}`.",
            )
            return

        try:
            self._detect_and_configure_hardware()
            self._init_compiled_kernels()
            self._warmup_metal_shaders()
            self._resolve_engine_backend()
            self._start_keep_warm_thread()
        except Exception as exc:
            self._set_state(EngineState.ERROR, "offline", f"Initialization error: {exc}")

    def _detect_and_configure_hardware(self) -> None:
        assert mx is not None
        info = mx.device_info()
        self._device_name = str(info.get("device_name", "Apple Silicon"))
        self._architecture = str(info.get("architecture", "unknown"))
        self._memory_total_bytes = int(info.get("memory_size", 0))
        self._max_rec_bytes = int(info.get("max_recommended_working_set_size", self._memory_total_bytes))
        self._nax_enabled = (
            "g17" in self._architecture.lower() or "m5" in self._device_name.lower()
        )

        # Splash-style BF16 activation pinning (bf16 default on M5)
        self._activation_mx_dtype, self._activation_public = resolve_activation_dtype(self.config.activations)

        # oMLX-style wired unified memory limit (88% of max recommended on >=48GB)
        if self.config.wired_limit_gb is not None:
            desired_wired = int(max(0.5, self.config.wired_limit_gb) * BYTES_PER_GB)
            self._wired_limit_bytes = min(desired_wired, self._max_rec_bytes) if self._max_rec_bytes > 0 else desired_wired
        elif self._memory_total_bytes >= int(48 * BYTES_PER_GB):
            self._wired_limit_bytes = int(self._max_rec_bytes * 0.88)
        else:
            self._wired_limit_bytes = int(self._max_rec_bytes * 0.78)

        if self._wired_limit_bytes > 0 and hasattr(mx, "set_wired_limit"):
            mx.set_wired_limit(self._wired_limit_bytes)

        # Cache limit cap to prevent runaway Metal buffer cache growth
        if self.config.cache_limit_gb is not None:
            self._cache_limit_bytes = int(max(0.25, self.config.cache_limit_gb) * BYTES_PER_GB)
        else:
            self._cache_limit_bytes = min(int(self._wired_limit_bytes * 0.25), int(8 * BYTES_PER_GB))
        if self._cache_limit_bytes > 0 and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(self._cache_limit_bytes)

    def _init_compiled_kernels(self) -> None:
        assert mx is not None
        dtype = self._activation_mx_dtype

        # Tiny deterministic keep-warm buffers (64x64 bf16)
        keep_warm_dtype = mx.bfloat16 if hasattr(mx, "bfloat16") else dtype
        rng = np.random.default_rng(20260501)
        self._keep_warm_a = mx.array(rng.standard_normal((64, 64), dtype=np.float32) * 0.05, dtype=keep_warm_dtype)
        self._keep_warm_b = mx.array(rng.standard_normal((64, 64), dtype=np.float32) * 0.05, dtype=keep_warm_dtype)

        # Deterministic projection weights for benchmark-mlx encoder & diffusion denoiser
        self._enc_w1 = mx.array(rng.standard_normal((128, 256), dtype=np.float32) * 0.08, dtype=dtype)
        self._enc_w2 = mx.array(rng.standard_normal((256, 256), dtype=np.float32) * 0.06, dtype=dtype)
        self._den_w1 = mx.array(rng.standard_normal((64, 256), dtype=np.float32) * 0.07, dtype=dtype)
        self._den_w2 = mx.array(rng.standard_normal((256, 64), dtype=np.float32) * 0.07, dtype=dtype)
        self._den_cond = mx.array(rng.standard_normal((256, 64), dtype=np.float32) * 0.05, dtype=dtype)

        def keep_warm_fn(a: Any, b: Any) -> Any:
            return mx.matmul(a, b)

        def prompt_encode_fn(tok_feats: Any, w1: Any, w2: Any) -> Any:
            h = mx.matmul(tok_feats, w1)
            h = h * mx.sigmoid(h)  # SiLU in pinned activation dtype
            out = mx.matmul(h, w2)
            norm = mx.sqrt(mx.mean(out * out, axis=-1, keepdims=True) + mx.array(1e-5, dtype=out.dtype))
            return out / norm

        def denoise_step_fn(
            x: Any,
            cond_vec: Any,
            step_scale: Any,
            w1: Any,
            w2: Any,
            w_cond: Any,
        ) -> Any:
            proj = mx.matmul(x, w1)
            h = proj * mx.sigmoid(proj)
            pred_eps = mx.matmul(h, w2) + mx.matmul(cond_vec, w_cond)
            return x - step_scale * (pred_eps * mx.array(0.15, dtype=x.dtype) + x * mx.array(0.08, dtype=x.dtype))

        self._compiled_keep_warm = mx.compile(keep_warm_fn)
        self._compiled_prompt_encode = mx.compile(prompt_encode_fn)
        self._compiled_denoise_step = mx.compile(denoise_step_fn)

    def _warmup_metal_shaders(self) -> None:
        assert mx is not None
        dtype = self._activation_mx_dtype
        kw_out = self._compiled_keep_warm(self._keep_warm_a, self._keep_warm_b)
        dummy_tok = mx.zeros((16, 128), dtype=dtype)
        enc_out = self._compiled_prompt_encode(dummy_tok, self._enc_w1, self._enc_w2)
        dummy_x = mx.zeros((30, 64), dtype=dtype)
        dummy_cond = mx.mean(enc_out, axis=0, keepdims=True)
        step_out = self._compiled_denoise_step(
            dummy_x,
            dummy_cond,
            mx.array(0.04, dtype=dtype),
            self._den_w1,
            self._den_w2,
            self._den_cond,
        )
        mx.eval(kw_out, enc_out, step_out)
        self._last_activity_ts = time.monotonic()

    def _find_motion_weights_path(self) -> Optional[Path]:
        candidates = [
            self.config.model_dir / "Kimodo-MLX" / "soma-rp-v1.1",
            self.config.model_dir / "nvidia-soma-rp-v1.1",
            self.config.model_dir / "Kimodo-MLX",
            self.config.model_dir,
            self.config.kimodo_mlx_dir / "models" / "nvidia-soma-rp-v1.1",
            self.config.kimodo_mlx_dir / "weights",
        ]
        for cand in candidates:
            if not cand.exists() or not cand.is_dir():
                continue
            model_file = cand / "model.safetensors"
            if model_file.is_file() and model_file.stat().st_size > 1_000_000:
                return cand
        return None

    def _find_text_bundle_path(self) -> Optional[Path]:
        candidates = [
            self.config.model_dir / "llm2vec-text-bundle",
            self.config.model_dir / "llm2vec-text-bundle" / "generated" / "llm2vec-text-bundle",
            self.config.kimodo_mlx_dir / "models" / "llm2vec-text-bundle",
            self.config.kimodo_mlx_dir / "models" / "llm2vec-text-bundle" / "generated" / "llm2vec-text-bundle",
        ]
        preferred_ggufs = (
            "Llama-3-Kimodo-Q4_K_M.gguf",
            "Llama-3-Kimodo-Q4_K.gguf",
            "Llama-3-Kimodo-Q5_K.gguf",
            "Llama-3-Kimodo-Q6_K.gguf",
            "Llama-3-Kimodo-Q8_0.gguf",
            "Llama-3-Kimodo-BF16.gguf",
        )
        for cand in candidates:
            if not cand.is_dir() or not (cand / "tokenizer.gguf").is_file():
                continue
            for preferred in preferred_ggufs:
                fp = cand / preferred
                if fp.is_file() and fp.stat().st_size > 1_000_000_000:
                    return cand
            for gg in sorted(cand.glob("*.gguf")):
                if gg.name != "tokenizer.gguf" and gg.stat().st_size > 1_000_000_000:
                    return cand
            if (
                (cand / "embedding.gguf").is_file()
                and (cand / "final-norm.gguf").is_file()
                and (cand / "layer-00.gguf").is_file()
                and (cand / "layer-31.gguf").is_file()
            ):
                return cand
        return None

    @staticmethod
    def _decode_gguf_tensor_bf16(tensor: Any, to_bf16: bool = True) -> Any:
        assert mx is not None
        shape = tuple(reversed(tuple(int(x) for x in tensor.shape)))
        ttype = int(tensor.tensor_type)
        if ttype == 30:  # GGML_TYPE_BF16 -> zero-copy uint16 view
            raw_u16 = np.asarray(tensor.data, dtype=np.uint8).view(np.uint16)
            arr = mx.array(raw_u16).view(mx.bfloat16).reshape(shape)
            return arr if to_bf16 else mx.astype(arr, mx.float32)
        if ttype == 1:  # GGML_TYPE_F16
            arr = mx.array(np.asarray(tensor.data, dtype=np.uint8).view(np.float16).reshape(shape))
            return mx.astype(arr, mx.bfloat16) if to_bf16 else mx.astype(arr, mx.float32)
        if ttype == 0:  # GGML_TYPE_F32
            arr = mx.array(np.asarray(tensor.data, dtype=np.float32).reshape(shape))
            return mx.astype(arr, mx.bfloat16) if to_bf16 else arr
        # Quantized GGML types (Q4_K, Q5_K, Q6_K, Q8_0, etc.) via gguf.quants.dequantize
        from gguf import quants as gguf_quants  # type: ignore

        deq = gguf_quants.dequantize(tensor.data, tensor.tensor_type)
        arr = mx.array(np.asarray(deq, dtype=np.float32).reshape(shape), dtype=mx.bfloat16 if to_bf16 else mx.float32)
        return arr

    def _snapshot_cache_dir(self) -> Path:
        cache_dir = self.config.cache_dir
        if cache_dir.parent.name == "cache":
            return cache_dir.parent
        if self.config.model_dir.name == "weights":
            return self.config.model_dir.parent / "cache"
        return self.config.kimodo_root / "cache"

    def _build_monolithic_layer(
        self,
        by_name: dict[str, Any],
        layer_idx: int,
        use_q4_mlx: bool,
    ) -> dict[str, Any]:
        assert mx is not None

        def get_mono(*cands: str) -> Any:
            for nm in cands:
                if nm in by_name:
                    return self._decode_gguf_tensor_bf16(by_name[nm], to_bf16=True)
            raise KeyError(f"Layer {layer_idx} missing tensor among {cands}")

        def get_proj(gguf_stem: str, legacy_stem: str) -> Any:
            w_bf16 = None
            direct_cands = (
                f"blk.{layer_idx}.{gguf_stem}.weight",
                f"layer.{layer_idx:02d}.{legacy_stem}.weight",
                f"layer.{layer_idx}.{legacy_stem}.weight",
                f"layers.{layer_idx}.{legacy_stem}.weight",
            )
            for nm in direct_cands:
                if nm in by_name:
                    w_bf16 = self._decode_gguf_tensor_bf16(by_name[nm], to_bf16=True)
                    break
            if w_bf16 is None:
                base_cands = (
                    f"layer.{layer_idx:02d}.{legacy_stem}_base.weight",
                    f"layer.{layer_idx}.{legacy_stem}_base.weight",
                    f"blk.{layer_idx}.{gguf_stem}_base.weight",
                )
                for base_nm in base_cands:
                    if base_nm in by_name:
                        prefix = base_nm[: -len("_base.weight")]
                        w_b0 = self._decode_gguf_tensor_bf16(by_name[base_nm], to_bf16=False)
                        w_a = self._decode_gguf_tensor_bf16(by_name[prefix + "_lora_a.weight"], to_bf16=False)
                        w_b = self._decode_gguf_tensor_bf16(by_name[prefix + "_lora_b.weight"], to_bf16=False)
                        w_bf16 = mx.astype(w_b0 + 2.0 * mx.matmul(w_b, w_a), mx.bfloat16)
                        break
            if w_bf16 is None:
                raise KeyError(f"Layer {layer_idx} missing projection {gguf_stem} / {legacy_stem}")
            if use_q4_mlx:
                wq, sc, bi = mx.quantize(w_bf16, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS)
                mx.eval(wq, sc, bi)
                return (wq, sc, bi)
            wt = w_bf16.T
            mx.eval(wt)
            return wt

        merged: dict[str, Any] = {
            "attn_norm": get_mono(
                f"layer.{layer_idx:02d}.attn_norm.weight",
                f"blk.{layer_idx}.attn_norm.weight",
                f"layer.{layer_idx}.attn_norm.weight",
            ),
            "ffn_norm": get_mono(
                f"layer.{layer_idx:02d}.ffn_norm.weight",
                f"blk.{layer_idx}.ffn_norm.weight",
                f"layer.{layer_idx}.ffn_norm.weight",
            ),
        }
        for gguf_stem, legacy_stem in _M5_TEXT_PROJ_SPECS:
            merged[legacy_stem] = get_proj(gguf_stem, legacy_stem)
        mx.eval(merged["attn_norm"], merged["ffn_norm"])
        if use_q4_mlx:
            mx.clear_cache()
        return merged

    @staticmethod
    def _try_load_q4_text_snapshot(
        snapshot_path: Path,
        expected_fingerprint: str,
    ) -> Optional[tuple[Any, Any, list[dict[str, Any]]]]:
        assert mx is not None
        if not snapshot_path.is_file():
            return None
        try:
            loaded, meta = mx.load(str(snapshot_path), return_metadata=True)
            if (
                not isinstance(loaded, dict)
                or not isinstance(meta, dict)
                or meta.get("format") != _M5_TEXT_SNAPSHOT_FORMAT
                or meta.get("fingerprint") != expected_fingerprint
                or meta.get("num_layers") != str(_M5_TEXT_NUM_LAYERS)
                or meta.get("group_size") != str(_M5_TEXT_Q4_GROUP_SIZE)
                or meta.get("bits") != str(_M5_TEXT_Q4_BITS)
            ):
                raise ValueError("Snapshot metadata mismatch")

            embedding_store: Any = (
                "q4",
                loaded["embedding.w"],
                loaded["embedding.scales"],
                loaded["embedding.biases"],
            )
            final_norm = loaded["final_norm"]
            layers: list[dict[str, Any]] = []
            for i in range(_M5_TEXT_NUM_LAYERS):
                layer_dict: dict[str, Any] = {
                    "attn_norm": loaded[f"layers.{i:02d}.attn_norm"],
                    "ffn_norm": loaded[f"layers.{i:02d}.ffn_norm"],
                }
                for _, legacy_stem in _M5_TEXT_PROJ_SPECS:
                    prefix = f"layers.{i:02d}.{legacy_stem}"
                    layer_dict[legacy_stem] = (
                        loaded[f"{prefix}.w"],
                        loaded[f"{prefix}.scales"],
                        loaded[f"{prefix}.biases"],
                    )
                layers.append(layer_dict)

            mx.eval(*loaded.values())
            return embedding_store, final_norm, layers
        except Exception:
            snapshot_path.unlink(missing_ok=True)
            return None

    @staticmethod
    def _save_q4_text_snapshot(
        snapshot_path: Path,
        embedding_store: Any,
        final_norm: Any,
        layers: list[dict[str, Any]],
        metadata: dict[str, str],
    ) -> None:
        assert mx is not None
        _, emb_q, emb_sc, emb_bi = embedding_store
        arrays: dict[str, Any] = {
            "embedding.w": emb_q,
            "embedding.scales": emb_sc,
            "embedding.biases": emb_bi,
            "final_norm": final_norm,
        }
        for i, layer in enumerate(layers):
            arrays[f"layers.{i:02d}.attn_norm"] = layer["attn_norm"]
            arrays[f"layers.{i:02d}.ffn_norm"] = layer["ffn_norm"]
            for _, legacy_stem in _M5_TEXT_PROJ_SPECS:
                wq, sc, bi = layer[legacy_stem]
                prefix = f"layers.{i:02d}.{legacy_stem}"
                arrays[f"{prefix}.w"] = wq
                arrays[f"{prefix}.scales"] = sc
                arrays[f"{prefix}.biases"] = bi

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

    def _load_cached_tokenizer(self, text_mod: Any, tok_path: Path) -> Any:
        st = tok_path.stat()
        py_tag = f"py{sys.version_info[0]}{sys.version_info[1]}"
        fp_raw = f"{_M5_TOKENIZER_SNAPSHOT_FORMAT}|{py_tag}|{tok_path.name}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
        sha16 = hashlib.sha256(fp_raw).hexdigest()[:16]
        cache_path = self._snapshot_cache_dir() / f"m5_tokenizer_{sha16}.marshal"

        if cache_path.is_file():
            try:
                payload = marshal.loads(cache_path.read_bytes())
                if (
                    isinstance(payload, tuple)
                    and len(payload) == 5
                    and payload[0] == _M5_TOKENIZER_SNAPSHOT_FORMAT
                    and payload[1] == sha16
                ):
                    tok = object.__new__(text_mod._Tokenizer)
                    tok.tokens = None
                    tok.ids = payload[2]
                    tok.ranks = payload[3]
                    tok.byte_tokens = payload[4]
                    return tok
            except Exception:
                cache_path.unlink(missing_ok=True)

        tok = text_mod._Tokenizer(tok_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_path.stem}.", suffix=".tmp", dir=str(cache_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            blob = marshal.dumps((_M5_TOKENIZER_SNAPSHOT_FORMAT, sha16, tok.ids, tok.ranks, tok.byte_tokens), 4)
            tmp_path.write_bytes(blob)
            os.replace(tmp_path, cache_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
        return tok

    def _load_monolithic_gguf_encoder(self, text_mod: Any, text_dir: Path) -> dict[str, Any]:
        gguf_path: Optional[Path] = None
        preferred_ggufs = (
            "Llama-3-Kimodo-Q4_K_M.gguf",
            "Llama-3-Kimodo-Q4_K.gguf",
            "Llama-3-Kimodo-Q5_K.gguf",
            "Llama-3-Kimodo-Q6_K.gguf",
            "Llama-3-Kimodo-Q8_0.gguf",
            "Llama-3-Kimodo-BF16.gguf",
        )
        for preferred in preferred_ggufs:
            cand = text_dir / preferred
            if cand.is_file() and cand.stat().st_size > 1_000_000_000:
                gguf_path = cand
                break
        if gguf_path is None:
            for gg in sorted(text_dir.glob("*.gguf")):
                if gg.name != "tokenizer.gguf" and gg.stat().st_size > 1_000_000_000:
                    gguf_path = gg
                    break
        if gguf_path is None:
            raise FileNotFoundError(f"No monolithic Llama-3-Kimodo GGUF found in {text_dir}")

        use_q4_mlx = "BF16" not in gguf_path.name.upper()
        tokenizer = self._load_cached_tokenizer(text_mod, text_dir / "tokenizer.gguf")

        if use_q4_mlx:
            st = gguf_path.stat()
            quant_cfg = f"q4_gs{_M5_TEXT_Q4_GROUP_SIZE}_b{_M5_TEXT_Q4_BITS}_bf16_v1"
            fp_raw = f"{gguf_path.name}|{st.st_size}|{st.st_mtime_ns}|{quant_cfg}".encode("utf-8")
            sha16 = hashlib.sha256(fp_raw).hexdigest()[:16]
            snapshot_path = self._snapshot_cache_dir() / f"m5_llm2vec_q4_{sha16}.safetensors"

            loaded_snapshot = self._try_load_q4_text_snapshot(snapshot_path, sha16)
            if loaded_snapshot is not None:
                embedding_store, final_norm, preloaded_layers = loaded_snapshot
                return {
                    "kind": "monolithic",
                    "gguf_path": gguf_path,
                    "use_q4_mlx": True,
                    "tokenizer": tokenizer,
                    "reader": None,
                    "by_name": None,
                    "embedding": embedding_store,
                    "final_norm": final_norm,
                    "preloaded_layers": preloaded_layers,
                    "snapshot_path": snapshot_path,
                }

        from gguf import GGUFReader  # type: ignore

        reader = GGUFReader(str(gguf_path), "r")
        by_name = {t.name: t for t in reader.tensors}

        def pick(*names: str) -> Any:
            for nm in names:
                if nm in by_name:
                    return by_name[nm]
            raise KeyError(f"None of {names} found in {gguf_path.name} (sample keys: {list(by_name.keys())[:8]})")

        emb_bf16 = self._decode_gguf_tensor_bf16(
            pick("token_embd.weight", "token_embedding.weight", "model.embed_tokens.weight"),
            to_bf16=True,
        )
        if use_q4_mlx:
            emb_q, emb_sc, emb_bi = mx.quantize(
                emb_bf16,
                group_size=_M5_TEXT_Q4_GROUP_SIZE,
                bits=_M5_TEXT_Q4_BITS,
            )
            mx.eval(emb_q, emb_sc, emb_bi)
            embedding_store = ("q4", emb_q, emb_sc, emb_bi)
        else:
            mx.eval(emb_bf16)
            embedding_store = ("bf16", emb_bf16)

        final_norm = self._decode_gguf_tensor_bf16(
            pick("output_norm.weight", "final_norm.weight", "model.norm.weight"),
            to_bf16=False,
        )
        mx.eval(final_norm)

        if use_q4_mlx:
            preloaded_layers = [
                self._build_monolithic_layer(by_name, i, use_q4_mlx=True)
                for i in range(_M5_TEXT_NUM_LAYERS)
            ]
            snapshot_meta = {
                "format": _M5_TEXT_SNAPSHOT_FORMAT,
                "gguf_name": gguf_path.name,
                "gguf_size": str(st.st_size),
                "gguf_mtime_ns": str(st.st_mtime_ns),
                "group_size": str(_M5_TEXT_Q4_GROUP_SIZE),
                "bits": str(_M5_TEXT_Q4_BITS),
                "num_layers": str(_M5_TEXT_NUM_LAYERS),
                "fingerprint": sha16,
            }
            self._save_q4_text_snapshot(snapshot_path, embedding_store, final_norm, preloaded_layers, snapshot_meta)
            mx.clear_cache()
            return {
                "kind": "monolithic",
                "gguf_path": gguf_path,
                "use_q4_mlx": True,
                "tokenizer": tokenizer,
                "reader": None,
                "by_name": None,
                "embedding": embedding_store,
                "final_norm": final_norm,
                "preloaded_layers": preloaded_layers,
                "snapshot_path": snapshot_path,
            }

        return {
            "kind": "monolithic",
            "gguf_path": gguf_path,
            "use_q4_mlx": use_q4_mlx,
            "tokenizer": tokenizer,
            "reader": reader,
            "by_name": by_name,
            "embedding": embedding_store,
            "final_norm": final_norm,
        }

    @staticmethod
    def _load_motion_model_compat(motion_mod: Any, motion_dir: Path) -> Any:
        """Load SOMA safetensors supporting both NVIDIA nested stats and Fendercorp flat stats."""
        if (motion_dir / "stats" / "motion" / "global_root" / "mean.npy").is_file():
            return motion_mod.MotionModel.load(motion_dir)
        from safetensors.numpy import load_file as st_load_file  # type: ignore

        raw = st_load_file(str(motion_dir / "model.safetensors"))
        tensors = {
            k.removeprefix("denoiser.backbone."): np.asarray(v, dtype=np.float32)
            for k, v in raw.items()
        }
        for group in ("global_root", "local_root", "body"):
            for stat in ("mean", "std"):
                flat = motion_dir / "stats" / f"{group}_{stat}.npy"
                if not flat.is_file():
                    raise FileNotFoundError(flat)
                tensors[f"stats.{group}.{stat}"] = np.asarray(np.load(flat), dtype=np.float32)
        meta: dict[str, object] = {
            "kimodo.skeleton": "soma30",
            "kimodo.motion_dim": 369,
            "kimodo.body_dim": 364,
            "kimodo.fps": 30,
        }
        return motion_mod.MotionModel(tensors, meta)

    def _try_load_kimodo_mlx(self) -> tuple[bool, str]:
        motion_dir = self._find_motion_weights_path()
        text_dir = self._find_text_bundle_path()
        if motion_dir is None or text_dir is None:
            missing_parts = []
            if motion_dir is None:
                missing_parts.append("soma-rp-v1.1/model.safetensors")
            if text_dir is None:
                missing_parts.append("llm2vec-text-bundle (tokenizer.gguf + Llama-3-Kimodo-Q4_K_M.gguf)")
            return (
                False,
                f"Kimodo MLX assets incomplete in {self.config.model_dir} (missing: {', '.join(missing_parts)}). Run `{INSTALL_COMMAND}`.",
            )

        for path_cand in (self.config.kimodo_mlx_dir, self.config.kimodo_mlx_dir / "src"):
            if path_cand.is_dir():
                p_str = str(path_cand.resolve())
                if p_str not in sys.path:
                    sys.path.insert(0, p_str)

        try:
            motion_mod = importlib.import_module("kimodo_mlx.motion")
            text_mod = importlib.import_module("kimodo_mlx.text_encoder")
        except Exception as exc:
            return (
                False,
                f"Weights found, but `kimodo_mlx` could not be imported ({exc}). Run `{INSTALL_COMMAND}`.",
            )

        try:
            if M5FastMotionModel is not None and resolve_denoiser_precision is not None:
                denoiser_prec = resolve_denoiser_precision(
                    os.environ.get("KIMODO_DENOISER_PRECISION", DEFAULT_DENOISER_PRECISION)
                )
                motion_model = M5FastMotionModel.load(
                    motion_dir,
                    precision=denoiser_prec,
                    cache_dir=self._snapshot_cache_dir(),
                )
            else:
                motion_model = self._load_motion_model_compat(motion_mod, motion_dir)
            if (text_dir / "layer-00.gguf").is_file():
                text_encoder = text_mod.TextEncoder(text_dir)
            else:
                text_encoder = self._load_monolithic_gguf_encoder(text_mod, text_dir)
        except Exception as exc:
            return (
                False,
                f"Failed to initialize `kimodo_mlx` models from {motion_dir} / {text_dir}: {exc}",
            )

        self._real_kimodo_module = motion_mod
        self._real_kimodo_model = motion_model
        self._real_text_encoder = text_encoder
        preloaded_layers = (
            text_encoder.pop("preloaded_layers", None)
            if isinstance(text_encoder, dict)
            else None
        )
        self._real_m5_merged_layers = (
            preloaded_layers if preloaded_layers is not None else [None] * _M5_TEXT_NUM_LAYERS
        )
        self._compiled_m5_text_forward = None
        if preloaded_layers is not None:
            self._warmup_m5_text_encoder()
        if hasattr(motion_model, "warmup"):
            motion_model.warmup(frame_counts=(60, 90))
        self._real_weights_path = motion_dir
        self._real_text_path = text_dir
        denoiser_tag = getattr(motion_model, "precision", "fp32")
        return (
            True,
            f"Kimodo MLX SOMA-RP-v1.1 ready on {self._device_name} ({self._activation_public}, denoiser={denoiser_tag}, NAX={'on' if self._nax_enabled else 'off'}).",
        )

    def _resolve_engine_backend(self) -> None:
        if self.config.engine_mode == "benchmark-mlx":
            self._set_state(
                EngineState.BENCHMARK_MLX,
                "benchmark-mlx",
                f"Opt-in MLX {self._mlx_version} {self._activation_public} hardware benchmark pipeline active on {self._device_name}.",
            )
            return

        loaded, message = self._try_load_kimodo_mlx()
        if loaded:
            self._set_state(EngineState.READY, "mlx", message)
        else:
            # Stay honestly in weights_missing; never silently fake real Kimodo output
            self._set_state(EngineState.WEIGHTS_MISSING, "mlx", message)

    def _set_state(self, state: EngineState, mode: EngineModePublic, message: str) -> None:
        with self._state_lock:
            self._state = state
            self._engine_mode = mode
            self._status_message = message

    # ---- GPU Keep-Warm Thread (oMLX 0.5s / 300s + Splash Idle Release) ----

    def _start_keep_warm_thread(self) -> None:
        if self.config.keep_warm_interval <= 0 or self.config.keep_warm_window <= 0:
            return
        self._keep_warm_active = True
        self._keep_warm_thread = threading.Thread(
            target=self._keep_warm_loop,
            name="kimodo-gpu-keepwarm",
            daemon=True,
        )
        self._keep_warm_thread.start()

    def _keep_warm_loop(self) -> None:
        assert mx is not None
        interval = max(0.05, float(self.config.keep_warm_interval))
        window = float(self.config.keep_warm_window)

        while not self._stop_event.wait(interval):
            elapsed = time.monotonic() - self._last_activity_ts
            if elapsed <= window:
                self._keep_warm_active = True
                # Skip tick cleanly if inference already holds the Metal queue
                if self._infer_lock.acquire(blocking=False):
                    try:
                        out = self._compiled_keep_warm(self._keep_warm_a, self._keep_warm_b)
                        mx.eval(out)
                        self._keep_warm_ticks += 1
                    except Exception:
                        pass
                    finally:
                        self._infer_lock.release()
            else:
                if self._keep_warm_active:
                    self._keep_warm_active = False
                    if self.config.idle_release and self._infer_lock.acquire(blocking=False):
                        try:
                            mx.clear_cache()
                        except Exception:
                            pass
                        finally:
                            self._infer_lock.release()

    # ---- Memory Guard (oMLX 0.85 soft / 0.95 hard) ----

    def check_memory_guard(self) -> tuple[float, float]:
        """Returns (active_gb, cache_gb); clears cache at soft threshold and rejects above hard threshold."""
        if mx is None:
            return 0.0, 0.0

        limit = self._wired_limit_bytes or self._max_rec_bytes or self._memory_total_bytes
        active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        cache = int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0

        if limit > 0:
            if (active + cache) / limit >= self.config.soft_memory_threshold:
                mx.clear_cache()
                active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
                cache = int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0

            if active / limit >= self.config.hard_memory_threshold:
                raise MemoryPressureError(
                    f"Active MLX memory ({active / BYTES_PER_GB:.2f} GB) exceeds hard threshold "
                    f"({self.config.hard_memory_threshold * 100:.0f}% of {limit / BYTES_PER_GB:.2f} GB wired limit)."
                )

        return active / BYTES_PER_GB, cache / BYTES_PER_GB

    # ---- Telemetry & Health ----

    def _count_saved_motions(self) -> int:
        if not self.config.motions_dir.is_dir():
            return 0
        meta_count = sum(1 for p in self.config.motions_dir.iterdir() if p.is_file() and p.name.endswith(".meta.json"))
        if meta_count > 0:
            return meta_count
        return sum(1 for p in self.config.motions_dir.iterdir() if p.is_file() and p.name.endswith(".kimodo.json"))

    def device_telemetry(self) -> Optional[dict[str, Any]]:
        if mx is None:
            return None
        active = int(mx.get_active_memory()) if hasattr(mx, "get_active_memory") else 0
        cache = int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0
        return {
            "deviceName": self._device_name,
            "architecture": self._architecture,
            "mlxVersion": self._mlx_version,
            "memoryTotalGb": round(self._memory_total_bytes / BYTES_PER_GB, 2),
            "wiredLimitGb": round(self._wired_limit_bytes / BYTES_PER_GB, 2),
            "activeMemoryGb": round(active / BYTES_PER_GB, 4),
            "cacheMemoryGb": round(cache / BYTES_PER_GB, 4),
            "activationDtype": self._activation_public,
            "naxEnabled": self._nax_enabled,
            "keepWarmActive": self._keep_warm_active,
        }

    def health_response(self) -> dict[str, Any]:
        with self._state_lock:
            state = self._state
            mode = self._engine_mode
            message = self._status_message
        ready = state in (EngineState.READY, EngineState.BENCHMARK_MLX, EngineState.GENERATING)
        return {
            "ok": state != EngineState.ERROR,
            "state": state.value,
            "ready": ready,
            "engineMode": mode,
            "modelId": self._model_id,
            "skeleton": self.config.default_skeleton,
            "installCommand": INSTALL_COMMAND,
            "startCommand": START_COMMAND,
            "message": message,
            "device": self.device_telemetry(),
            "cache": self.cache.snapshot_stats().to_dict(),
            "savedMotionCount": self._count_saved_motions(),
        }

    def clear_caches(self, include_ssd: bool = False) -> dict[str, Any]:
        ram_cleared, ssd_cleared = self.cache.clear_ram(include_ssd=include_ssd)
        if mx is not None:
            with self._infer_lock:
                mx.clear_cache()
        return {
            "ok": True,
            "clearedRamEntries": ram_cleared,
            "clearedSsdEntries": ssd_cleared,
            "cache": self.cache.snapshot_stats().to_dict(),
            "device": self.device_telemetry(),
        }

    # ---- Prompt Encoding & Generation ----

    def _encode_prompt_benchmark(self, prompt: str) -> tuple[Any, CacheTier, float]:
        assert mx is not None
        dtype = self._activation_mx_dtype
        key = self.cache.make_key(prompt, "benchmark-mlx-v1", self._activation_public)
        t0 = time.perf_counter()

        def compute_fn() -> Any:
            tokens = re.findall(r"[a-z0-9]+", prompt.lower()) or ["idle"]
            tok_mat = np.zeros((16, 128), dtype=np.float32)
            for idx in range(16):
                tok = tokens[idx % len(tokens)]
                digest = hashlib.blake2b(f"{idx}:{tok}".encode("utf-8"), digest_size=32).digest()
                vals = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 127.5 - 1.0
                tok_mat[idx, 0:32] = vals
                tok_mat[idx, 32:64] = np.sin(vals * math.pi)
                tok_mat[idx, 64:96] = np.cos(vals * math.pi)
                tok_mat[idx, 96:128] = vals * 0.5
            tok_mx = mx.array(tok_mat, dtype=dtype)
            return self._compiled_prompt_encode(tok_mx, self._enc_w1, self._enc_w2)

        emb, tier = self.cache.get_or_compute(key, dtype, compute_fn)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        return emb, tier, encode_ms

    def _build_m5_text_forward_compiled(self) -> Any:
        assert mx is not None
        assert self._real_text_encoder is not None
        assert self._real_m5_merged_layers is not None
        layers = self._real_m5_merged_layers
        enc = self._real_text_encoder
        final_norm_raw = enc["final_norm"] if isinstance(enc, dict) else enc._final_norm
        final_norm_f32 = mx.astype(final_norm_raw, mx.float32)
        mx.eval(final_norm_f32)
        attn_scale = 1.0 / math.sqrt(128.0)
        is_q4 = isinstance(layers[0]["attn_q_proj"], tuple)

        if is_q4:
            flat_q4 = tuple(
                (
                    m["attn_norm"],
                    m["ffn_norm"],
                    *m["attn_q_proj"],
                    *m["attn_k_proj"],
                    *m["attn_v_proj"],
                    *m["attn_o_proj"],
                    *m["ffn_gate_proj"],
                    *m["ffn_up_proj"],
                    *m["ffn_down_proj"],
                )
                for m in layers
            )

            def forward_q4(x: Any) -> Any:
                for (
                    an, fn,
                    qw, qs, qb,
                    kw, ks, kb,
                    vw, vs, vb,
                    ow, os_, ob,
                    gw, gs, gb,
                    uw, us, ub,
                    dw, ds, db,
                ) in flat_q4:
                    n = mx.fast.rms_norm(x, an, 1e-5)
                    q = mx.quantized_matmul(
                        n, qw, qs, qb, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    ).reshape((1, -1, 32, 128)).transpose((0, 2, 1, 3))
                    k = mx.quantized_matmul(
                        n, kw, ks, kb, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    ).reshape((1, -1, 8, 128)).transpose((0, 2, 1, 3))
                    v = mx.quantized_matmul(
                        n, vw, vs, vb, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    ).reshape((1, -1, 8, 128)).transpose((0, 2, 1, 3))
                    q = mx.fast.rope(q, 128, traditional=False, base=500000.0, scale=1.0, offset=0)
                    k = mx.fast.rope(k, 128, traditional=False, base=500000.0, scale=1.0, offset=0)
                    attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn_scale)
                    attended = attended.transpose((0, 2, 1, 3)).reshape((-1, 4096))
                    x = x + mx.quantized_matmul(
                        attended, ow, os_, ob, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    )
                    n2 = mx.fast.rms_norm(x, fn, 1e-5)
                    gate = mx.quantized_matmul(
                        n2, gw, gs, gb, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    )
                    gate = gate * mx.sigmoid(gate)
                    up = mx.quantized_matmul(
                        n2, uw, us, ub, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    )
                    x = x + mx.quantized_matmul(
                        gate * up, dw, ds, db, transpose=True, group_size=_M5_TEXT_Q4_GROUP_SIZE, bits=_M5_TEXT_Q4_BITS
                    )
                return mx.fast.rms_norm(mx.astype(x, mx.float32), final_norm_f32, 1e-5)

            return mx.compile(forward_q4, shapeless=True)

        flat_bf16 = tuple(
            (
                m["attn_norm"],
                m["ffn_norm"],
                m["attn_q_proj"],
                m["attn_k_proj"],
                m["attn_v_proj"],
                m["attn_o_proj"],
                m["ffn_gate_proj"],
                m["ffn_up_proj"],
                m["ffn_down_proj"],
            )
            for m in layers
        )

        def forward_bf16(x: Any) -> Any:
            for an, fn, qw, kw, vw, ow, gw, uw, dw in flat_bf16:
                n = mx.fast.rms_norm(x, an, 1e-5)
                q = mx.matmul(n, qw).reshape((1, -1, 32, 128)).transpose((0, 2, 1, 3))
                k = mx.matmul(n, kw).reshape((1, -1, 8, 128)).transpose((0, 2, 1, 3))
                v = mx.matmul(n, vw).reshape((1, -1, 8, 128)).transpose((0, 2, 1, 3))
                q = mx.fast.rope(q, 128, traditional=False, base=500000.0, scale=1.0, offset=0)
                k = mx.fast.rope(k, 128, traditional=False, base=500000.0, scale=1.0, offset=0)
                attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn_scale)
                attended = attended.transpose((0, 2, 1, 3)).reshape((-1, 4096))
                x = x + mx.matmul(attended, ow)
                n2 = mx.fast.rms_norm(x, fn, 1e-5)
                gate = mx.matmul(n2, gw)
                gate = gate * mx.sigmoid(gate)
                up = mx.matmul(n2, uw)
                x = x + mx.matmul(gate * up, dw)
            return mx.fast.rms_norm(mx.astype(x, mx.float32), final_norm_f32, 1e-5)

        return mx.compile(forward_bf16, shapeless=True)

    def _warmup_m5_text_encoder(self) -> None:
        assert mx is not None
        enc = self._real_text_encoder
        if enc is None or self._real_m5_merged_layers is None:
            return
        if not all(layer is not None for layer in self._real_m5_merged_layers):
            return
        self._compiled_m5_text_forward = self._build_m5_text_forward_compiled()
        ids_mx = mx.array([1, 2, 3, 4], dtype=mx.int32)
        if isinstance(enc, dict) and enc.get("kind") == "monolithic":
            emb_store = enc["embedding"]
            if emb_store[0] == "q4":
                _, emb_q, emb_sc, emb_bi = emb_store
                x = mx.dequantize(
                    emb_q[ids_mx],
                    emb_sc[ids_mx],
                    emb_bi[ids_mx],
                    group_size=_M5_TEXT_Q4_GROUP_SIZE,
                    bits=_M5_TEXT_Q4_BITS,
                )
                x = mx.astype(x, mx.bfloat16)
            else:
                x = mx.astype(emb_store[1][ids_mx], mx.bfloat16)
        else:
            x = mx.astype(enc._embedding[ids_mx], mx.bfloat16)
        x_f32 = self._compiled_m5_text_forward(x)
        pooled = mx.mean(x_f32[1:], axis=0)
        mx.eval(pooled)

    def _encode_prompt_real_m5(self, prompt_text: str) -> tuple[np.ndarray, CacheTier, float]:
        """Encode prompt via resident LLM2Vec with 2-tier RAM+SSD cache and M5 BF16 LoRA pre-merge."""
        assert mx is not None
        assert self._real_text_encoder is not None
        t0 = time.perf_counter()
        encoder_tag = f"llm2vec-soma-{self._activation_public}-nax{int(self._nax_enabled)}"
        key = self.cache.make_key(prompt_text, encoder_tag, self._activation_public)

        def compute_fn() -> Any:
            enc = self._real_text_encoder
            is_monolithic = isinstance(enc, dict) and enc.get("kind") == "monolithic"
            use_q4_mlx = bool(is_monolithic and enc.get("use_q4_mlx"))
            if not is_monolithic and (self._activation_mx_dtype != mx.bfloat16 or not self._nax_enabled):
                emb_np = enc.encode(prompt_text)
                return mx.array(emb_np, dtype=mx.float32)

            ids = enc["tokenizer"].encode(prompt_text) if is_monolithic else enc.tokenize(prompt_text)
            if len(ids) < 2 or len(ids) > 512:
                raise ValidationError("Prompt token count must be between 1 and 511.")
            ids_mx = mx.array(ids, dtype=mx.int32)
            if is_monolithic:
                emb_store = enc["embedding"]
                if emb_store[0] == "q4":
                    _, emb_q, emb_sc, emb_bi = emb_store
                    x = mx.dequantize(
                        emb_q[ids_mx],
                        emb_sc[ids_mx],
                        emb_bi[ids_mx],
                        group_size=_M5_TEXT_Q4_GROUP_SIZE,
                        bits=_M5_TEXT_Q4_BITS,
                    )
                    x = mx.astype(x, mx.bfloat16)
                else:
                    x = mx.astype(emb_store[1][ids_mx], mx.bfloat16)
            else:
                x = mx.astype(enc._embedding[ids_mx], mx.bfloat16)
            assert self._real_m5_merged_layers is not None

            if self._compiled_m5_text_forward is None:
                text_mod = None if is_monolithic else importlib.import_module("kimodo_mlx.text_encoder")
                for i in range(_M5_TEXT_NUM_LAYERS):
                    if self._real_m5_merged_layers[i] is None:
                        if is_monolithic:
                            self._real_m5_merged_layers[i] = self._build_monolithic_layer(
                                enc["by_name"], i, use_q4_mlx=use_q4_mlx
                            )
                        else:
                            assert text_mod is not None
                            raw = enc._layers[i]
                            if raw is None:
                                path = enc.bundle_dir / f"layer-{i:02d}.gguf"
                                names = ["attn_norm.weight", "ffn_norm.weight"]
                                for _, stem in _M5_TEXT_PROJ_SPECS:
                                    names += [stem + "_base.weight", stem + "_lora_a.weight", stem + "_lora_b.weight"]
                                raw = {name: text_mod._tensor(path, name) for name in names}
                            merged = {
                                "attn_norm": mx.astype(raw["attn_norm.weight"], mx.bfloat16),
                                "ffn_norm": mx.astype(raw["ffn_norm.weight"], mx.bfloat16),
                            }
                            for _, stem in _M5_TEXT_PROJ_SPECS:
                                w_base = mx.astype(raw[stem + "_base.weight"], mx.float32)
                                w_a = mx.astype(raw[stem + "_lora_a.weight"], mx.float32)
                                w_b = mx.astype(raw[stem + "_lora_b.weight"], mx.float32)
                                w_merged = mx.astype(w_base + 2.0 * mx.matmul(w_b, w_a), mx.bfloat16)
                                merged[stem] = w_merged.T
                            mx.eval(*merged.values())
                            self._real_m5_merged_layers[i] = merged
                            enc._layers[i] = None
                self._compiled_m5_text_forward = self._build_m5_text_forward_compiled()

            x_f32 = self._compiled_m5_text_forward(x)
            pooled = mx.mean(x_f32[1:], axis=0)
            mx.eval(pooled)
            return pooled

        emb_mx, tier = self.cache.get_or_compute(key, mx.float32, compute_fn)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(emb_mx.astype(mx.float32), dtype=np.float32), tier, encode_ms

    def _run_real_kimodo(self, params: GenerateParams) -> tuple[np.ndarray, np.ndarray, CacheTier, float, float]:
        """Run real kimodo_mlx TextEncoder + MotionModel and decode exact SOMA-30/77 joints & rot mats."""
        assert self._real_kimodo_module is not None
        assert self._real_kimodo_model is not None

        prompt_for_model = _translate_prompt_for_soma(params.prompt, params.frontal_lock)

        emb_np, cache_tier, encode_ms = self._encode_prompt_real_m5(prompt_for_model)

        model = self._real_kimodo_model
        fps = int(round(model.fps)) if getattr(model, "fps", 0) > 0 else 30
        frames = max(16, min(300, int(round(params.duration * fps))))

        t_den = time.perf_counter()
        if hasattr(model, "sample_raw"):
            motion_raw = model.sample_raw(
                emb_np,
                frames=frames,
                steps=params.num_steps,
                seed=params.seed,
            )
        else:
            result = model.sample(
                emb_np,
                frames=frames,
                steps=params.num_steps,
                seed=params.seed,
            )
            motion_raw = np.asarray(result.motion, dtype=np.float32)
        denoise_ms = (time.perf_counter() - t_den) * 1000.0

        # Decode exact unnormalized global joint positions [T, 30, 3] and 3x3 global rot mats [T, 30, 3, 3]
        assert decode_soma30_batch_vectorized is not None
        joints_count = int(model.joints)
        if hasattr(model, "g_scale_np"):
            g_mean, g_scale = model.g_mean_np, model.g_scale_np
            b_mean, b_scale = model.b_mean_np, model.b_scale_np
        else:
            g_mean = model.numpy_tensors["stats.global_root.mean"]
            g_scale = np.sqrt(model.numpy_tensors["stats.global_root.std"] ** 2 + 1e-5).astype(np.float32)
            b_mean = model.numpy_tensors["stats.body.mean"]
            b_scale = np.sqrt(model.numpy_tensors["stats.body.std"] ** 2 + 1e-5).astype(np.float32)
        posed_joints, global_rot_mats = decode_soma30_batch_vectorized(
            motion_raw,
            g_mean,
            g_scale,
            b_mean,
            b_scale,
            joints_count=joints_count,
        )

        if params.skeleton == "somaskel77" and joints_count == 30:
            posed_joints, global_rot_mats = _expand_soma30_to_soma77(posed_joints, global_rot_mats)

        return posed_joints, global_rot_mats, cache_tier, encode_ms, denoise_ms

    def _run_benchmark_mlx(
        self,
        params: GenerateParams,
        fps: int = 30,
    ) -> tuple[np.ndarray, np.ndarray, CacheTier, float, float]:
        assert mx is not None
        dtype = self._activation_mx_dtype
        frames = max(fps, int(round(params.duration * fps)))

        emb, cache_tier, encode_ms = self._encode_prompt_benchmark(params.prompt)

        t_den = time.perf_counter()
        cond_vec = mx.mean(emb, axis=0, keepdims=True)  # [1, 256]
        rng = np.random.default_rng(params.seed)
        x = mx.array(rng.standard_normal((frames, 64), dtype=np.float32) * 0.6, dtype=dtype)
        step_scale = mx.array(1.0 / float(params.num_steps), dtype=dtype)

        for _ in range(params.num_steps):
            x = self._compiled_denoise_step(
                x,
                cond_vec,
                step_scale,
                self._den_w1,
                self._den_w2,
                self._den_cond,
            )
        mx.eval(x)
        latent_np = np.asarray(x.astype(mx.float32))
        denoise_ms = (time.perf_counter() - t_den) * 1000.0

        pos30, rot30 = _synthesize_soma30_fk(
            latent_traj=latent_np,
            prompt=params.prompt,
            fps=fps,
            frontal_lock=params.frontal_lock,
        )
        if params.skeleton == "somaskel77":
            pos_out, rot_out = _expand_soma30_to_soma77(pos30, rot30)
        else:
            pos_out, rot_out = pos30, rot30

        return pos_out, rot_out, cache_tier, encode_ms, denoise_ms

    def generate(self, params: GenerateParams) -> dict[str, Any]:
        with self._state_lock:
            current_state = self._state
            mode = self._engine_mode

        if current_state == EngineState.WEIGHTS_MISSING:
            raise EngineUnavailableError(
                "Kimodo MLX weights are not installed.",
                EngineState.WEIGHTS_MISSING,
                f"Run `{INSTALL_COMMAND}` to install kimodo-mlx and download weights, "
                "or restart with `--engine-mode benchmark-mlx` for M5 Metal pipeline verification.",
            )
        if current_state in (EngineState.BOOTING, EngineState.ERROR):
            raise EngineUnavailableError(
                f"Engine is not ready (state={current_state.value}). {self._status_message}",
                current_state,
                f"Check `/health` or run `{INSTALL_COMMAND}`.",
            )

        t_total_start = time.perf_counter()
        self._last_activity_ts = time.monotonic()

        with self._infer_lock:
            self.check_memory_guard()
            prev_state = current_state
            with self._state_lock:
                self._state = EngineState.GENERATING
            try:
                fps = 30
                if mode == "benchmark-mlx":
                    joints_arr, rots_arr, cache_tier, encode_ms, denoise_ms = self._run_benchmark_mlx(
                        params, fps=fps
                    )
                    engine_mode_out: Literal["mlx", "benchmark-mlx"] = "benchmark-mlx"
                else:
                    joints_arr, rots_arr, cache_tier, encode_ms, denoise_ms = self._run_real_kimodo(params)
                    engine_mode_out = "mlx"
            finally:
                with self._state_lock:
                    self._state = prev_state
                self._last_activity_ts = time.monotonic()

        active_gb, _ = self.check_memory_guard()
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        joint_names = (
            list(SOMASKEL77_JOINT_NAMES)
            if params.skeleton == "somaskel77"
            else list(SOMASKEL30_JOINT_NAMES)
        )
        parents = (
            list(SOMASKEL77_PARENTS)
            if params.skeleton == "somaskel77"
            else list(SOMASKEL30_PARENTS)
        )
        motion_name = params.name or params.prompt.strip()[:48]

        posed_joints_list = np.round(joints_arr, 5).tolist()
        global_rot_list = np.round(rots_arr, 5).tolist()

        return {
            "ok": True,
            "motion": {
                "name": motion_name,
                "skeleton": params.skeleton,
                "fps": 30,
                "joint_names": joint_names,
                "parents": parents,
                "posed_joints": posed_joints_list,
                "global_rot_mats": global_rot_list,
                "prompt": params.prompt,
                "seed": params.seed,
                "engineMode": engine_mode_out,
            },
            "metrics": {
                "encodeMs": round(encode_ms, 3),
                "denoiseMs": round(denoise_ms, 3),
                "totalMs": round(total_ms, 3),
                "cacheTier": cache_tier,
                "frames": int(joints_arr.shape[0]),
                "joints": int(joints_arr.shape[1]),
                "activeMemoryGb": round(active_gb, 4),
                "wiredLimitGb": round(self._wired_limit_bytes / BYTES_PER_GB, 2),
                "activationDtype": self._activation_public,
            },
        }

    # ---- Graceful Cleanup ----

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._keep_warm_thread is not None and self._keep_warm_thread.is_alive():
            self._keep_warm_thread.join(timeout=1.5)
        self._keep_warm_active = False
        if mx is not None:
            try:
                mx.clear_cache()
            except Exception:
                pass
            try:
                if hasattr(mx, "set_wired_limit"):
                    mx.set_wired_limit(0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Parent-PID Watchdog (oMLX-style orphan prevention)
# ---------------------------------------------------------------------------

def start_parent_watchdog(
    parent_pid: Optional[int],
    on_parent_exit: Any,
    stop_event: threading.Event,
) -> Optional[threading.Thread]:
    if parent_pid is None or parent_pid <= 0:
        return None

    def _watch() -> None:
        while not stop_event.wait(1.0):
            alive = True
            try:
                os.kill(parent_pid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            except OSError:
                alive = False
            if not alive:
                sys.stderr.write(
                    f"[kimodo-server] Parent PID {parent_pid} exited; releasing Metal wired memory and shutting down.\n"
                )
                sys.stderr.flush()
                on_parent_exit()
                return

    thread = threading.Thread(target=_watch, name="kimodo-parent-watchdog", daemon=True)
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Stdlib HTTP Server Layer (Thin Boundary Adapter)
# ---------------------------------------------------------------------------

MAX_REQUEST_BYTES = 2 * 1024 * 1024  # 2 MB JSON limit


def create_http_handler(engine: KimodoM5Engine) -> type[BaseHTTPRequestHandler]:
    class KimodoRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[kimodo-http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self, allow_empty: bool = False) -> Any:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError as exc:
                raise ValidationError("Invalid Content-Length header.") from exc
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise ValidationError(f"Request body too large (max {MAX_REQUEST_BYTES} bytes).")
            if length == 0:
                return {} if allow_empty else None
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValidationError(f"Malformed JSON body: {exc}") from exc

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, engine.health_response())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: GET {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/generate":
                try:
                    raw = self._read_json_body(allow_empty=False)
                    params = GenerateParams.from_payload(raw, default_skeleton=engine.config.default_skeleton)
                    result = engine.generate(params)
                    self._send_json(200, result)
                except ValidationError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except MemoryPressureError as exc:
                    self._send_json(
                        503,
                        {
                            "ok": False,
                            "error": str(exc),
                            "state": engine.health_response()["state"],
                            "device": engine.device_telemetry(),
                        },
                    )
                except EngineUnavailableError as exc:
                    self._send_json(
                        503,
                        {
                            "ok": False,
                            "error": str(exc),
                            "state": exc.state.value,
                            "installCommand": INSTALL_COMMAND,
                            "hint": exc.hint,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": f"Generation failed: {exc}"})
                return

            if path == "/cache/clear":
                try:
                    raw = self._read_json_body(allow_empty=True) or {}
                    include_ssd = bool(raw.get("includeSsd", False)) if isinstance(raw, dict) else False
                    result = engine.clear_caches(include_ssd=include_ssd)
                    self._send_json(200, result)
                except ValidationError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": f"Cache clear failed: {exc}"})
                return

            self._send_json(404, {"ok": False, "error": f"Unknown endpoint: POST {path}"})

    return KimodoRequestHandler


# ---------------------------------------------------------------------------
# Live Hardware Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test(base_config: M5RuntimeConfig) -> int:
    """
    Runs a live ~2-second M5 MLX verification covering:
      1. Device detection, NAX flag, wired limit, cache limit, bf16 activation pinning
      2. Warmup shader compilation + keep-warm background ticks
      3. 2-tier RAM + persistent SSD safetensors embedding cache (miss -> ssd -> ram)
      4. SOMA-30 & SOMA-77 FK output shape, finite values, and rotation orthonormality
      5. Honest weights_missing check in default auto mode
    """
    if mx is None:
        print(f"FAIL: MLX is unavailable ({MLX_IMPORT_ERROR})", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="kimodo-selftest-") as tmp:
        tmp_root = Path(tmp)
        cfg = M5RuntimeConfig(
            host=base_config.host,
            port=base_config.port,
            engine_mode="benchmark-mlx",
            activations=base_config.activations,
            wired_limit_gb=base_config.wired_limit_gb,
            cache_limit_gb=base_config.cache_limit_gb,
            soft_memory_threshold=base_config.soft_memory_threshold,
            hard_memory_threshold=base_config.hard_memory_threshold,
            keep_warm_interval=0.25,
            keep_warm_window=10.0,
            ram_cache_entries=16,
            kimodo_root=tmp_root,
            kimodo_mlx_dir=tmp_root / "kimodo-mlx",
            model_dir=tmp_root / "weights",
            cache_dir=tmp_root / "cache" / "embeddings",
            motions_dir=tmp_root / "motions",
        )
        engine = KimodoM5Engine(cfg)
        try:
            t_boot = time.perf_counter()
            engine.initialize()
            boot_ms = (time.perf_counter() - t_boot) * 1000.0

            health = engine.health_response()
            dev = health["device"]
            assert health["state"] == "benchmark_mlx", f"Expected benchmark_mlx, got {health['state']}"
            assert health["ready"] is True
            assert dev is not None and dev["wiredLimitGb"] > 0

            prompt = "cheerful wave hello to the camera"
            params30 = GenerateParams(
                prompt=prompt,
                duration=2.0,
                seed=12345,
                skeleton="somaskel30",
                frontal_lock=True,
                num_steps=24,
            )

            # Pass 1: cold miss -> writes SSD safetensors
            r1 = engine.generate(params30)
            assert r1["metrics"]["cacheTier"] == "miss", f"Expected miss, got {r1['metrics']['cacheTier']}"

            # Verify SSD file written
            ssd_files = list(cfg.cache_dir.glob("*.safetensors")) + list(cfg.cache_dir.glob("*.npz"))
            assert len(ssd_files) == 1, f"Expected 1 persisted cache file, found {len(ssd_files)}"
            ssd_ext = ssd_files[0].suffix

            # Clear RAM only -> Pass 2 must hit SSD
            cleared = engine.clear_caches(include_ssd=False)
            assert cleared["clearedRamEntries"] == 1 and cleared["clearedSsdEntries"] == 0
            r2 = engine.generate(params30)
            assert r2["metrics"]["cacheTier"] == "ssd", f"Expected ssd hit, got {r2['metrics']['cacheTier']}"

            # Pass 3: must hit RAM LRU
            r3 = engine.generate(params30)
            assert r3["metrics"]["cacheTier"] == "ram", f"Expected ram hit, got {r3['metrics']['cacheTier']}"

            # Verify SOMA-30 geometry & rotation orthonormality
            joints30 = np.asarray(r3["motion"]["posed_joints"], dtype=np.float64)
            rots30 = np.asarray(r3["motion"]["global_rot_mats"], dtype=np.float64)
            assert joints30.shape == (60, 30, 3), f"Unexpected SOMA-30 joints shape: {joints30.shape}"
            assert rots30.shape == (60, 30, 3, 3), f"Unexpected SOMA-30 rots shape: {rots30.shape}"
            assert np.isfinite(joints30).all() and np.isfinite(rots30).all()

            eye3 = np.eye(3, dtype=np.float64)
            ortho_err = float(np.max(np.abs(np.matmul(rots30.transpose(0, 1, 3, 2), rots30) - eye3)))
            dets = np.linalg.det(rots30)
            det_err = float(np.max(np.abs(dets - 1.0)))
            assert ortho_err < 1e-4, f"Rotation matrix ortho error too large: {ortho_err}"
            assert det_err < 1e-4, f"Rotation determinant error too large: {det_err}"

            # Verify SOMA-77 shape
            params77 = GenerateParams(
                prompt="happy cheer",
                duration=1.0,
                seed=77,
                skeleton="somaskel77",
                frontal_lock=True,
                num_steps=12,
            )
            r77 = engine.generate(params77)
            joints77 = np.asarray(r77["motion"]["posed_joints"], dtype=np.float64)
            rots77 = np.asarray(r77["motion"]["global_rot_mats"], dtype=np.float64)
            assert joints77.shape == (30, 77, 3), f"Unexpected SOMA-77 shape: {joints77.shape}"
            assert rots77.shape == (30, 77, 3, 3), f"Unexpected SOMA-77 rot shape: {rots77.shape}"

            # Allow keep-warm background daemon to tick at least twice (~0.6s)
            time.sleep(0.65)
            kw_ticks = engine._keep_warm_ticks
            assert kw_ticks >= 1, f"Expected GPU keep-warm ticks >= 1, got {kw_ticks}"
            dev = engine.device_telemetry()
            assert dev is not None and dev["keepWarmActive"] is True

            cache_stats = engine.cache.snapshot_stats().to_dict()
            assert cache_stats["misses"] == 2  # prompt 1 + prompt 2
            assert cache_stats["ssdHits"] == 1
            assert cache_stats["ramHits"] == 1

            # Verify honest weights_missing behavior in auto mode
            auto_cfg = M5RuntimeConfig(
                engine_mode="auto",
                activations=base_config.activations,
                keep_warm_interval=0.0,
                kimodo_root=tmp_root / "auto",
                kimodo_mlx_dir=tmp_root / "auto" / "kimodo-mlx",
                model_dir=tmp_root / "auto" / "weights",
                cache_dir=tmp_root / "auto" / "cache",
                motions_dir=tmp_root / "auto" / "motions",
            )
            auto_engine = KimodoM5Engine(auto_cfg)
            auto_engine.initialize()
            try:
                auto_health = auto_engine.health_response()
                assert auto_health["state"] == "weights_missing"
                assert auto_health["ready"] is False
                rejected = False
                try:
                    auto_engine.generate(params30)
                except EngineUnavailableError as exc:
                    rejected = exc.state == EngineState.WEIGHTS_MISSING
                assert rejected, "Auto mode without weights must raise EngineUnavailableError(weights_missing)"
            finally:
                auto_engine.shutdown()

            report = {
                "ok": True,
                "device": dev,
                "bootWarmupMs": round(boot_ms, 2),
                "cacheBackend": ssd_ext,
                "encodeMs": {
                    "miss": r1["metrics"]["encodeMs"],
                    "ssdHit": r2["metrics"]["encodeMs"],
                    "ramHit": r3["metrics"]["encodeMs"],
                },
                "denoiseMs24Steps60Frames": {
                    "pass1": r1["metrics"]["denoiseMs"],
                    "pass2": r2["metrics"]["denoiseMs"],
                    "pass3": r3["metrics"]["denoiseMs"],
                },
                "totalMsPass3": r3["metrics"]["totalMs"],
                "soma30Shape": list(joints30.shape),
                "soma77Shape": list(joints77.shape),
                "maxOrthoError": round(ortho_err, 7),
                "maxDetError": round(det_err, 7),
                "keepWarmTicks": kw_ticks,
                "cacheStats": cache_stats,
                "autoModeWeightsMissingVerified": True,
            }
            print(json.dumps(report, indent=2))
            return 0
        finally:
            engine.shutdown()


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Process Entrypoint
# ---------------------------------------------------------------------------

def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = _default_repo_root()
    kimodo_root = Path(os.environ.get("KIMODO_ROOT", str(repo_root / ".kimodo")))
    parser = argparse.ArgumentParser(
        description="Local Kimodo MLX motion generation HTTP daemon (Apple M5 Pro 64GB optimized)."
    )
    parser.add_argument("--host", default=os.environ.get("KIMODO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("KIMODO_PORT", "8788")))
    parser.add_argument(
        "--engine-mode",
        choices=("auto", "mlx", "benchmark-mlx"),
        default=os.environ.get("KIMODO_ENGINE_MODE", "auto"),
        help="Backend mode: 'auto' loads real kimodo_mlx when weights exist (else weights_missing); 'benchmark-mlx' runs opt-in MLX Metal pipeline.",
    )
    parser.add_argument(
        "--activations",
        choices=("bf16", "fp16", "fp32"),
        default=os.environ.get("KIMODO_ACTIVATIONS", "bf16"),
        help="Pinned MLX activation dtype (default: bf16 on M5).",
    )
    parser.add_argument(
        "--wired-limit-gb",
        type=float,
        default=None,
        help="Override wired unified memory limit in GB (default: 88%% of max recommended on >=48GB).",
    )
    parser.add_argument(
        "--cache-limit-gb",
        type=float,
        default=None,
        help="Override MLX buffer cache limit in GB.",
    )
    parser.add_argument("--soft-memory-threshold", type=float, default=0.85)
    parser.add_argument("--hard-memory-threshold", type=float, default=0.95)
    parser.add_argument("--keep-warm-interval", type=float, default=0.5)
    parser.add_argument("--keep-warm-window", type=float, default=300.0)
    parser.add_argument("--no-idle-release", action="store_true", help="Disable cache flush on idle window exit.")
    parser.add_argument("--ram-cache-entries", type=int, default=64)
    parser.add_argument("--parent-pid", type=int, default=None, help="Parent PID to monitor for clean exit.")
    parser.add_argument("--skeleton", choices=("somaskel30", "somaskel77"), default="somaskel30")
    parser.add_argument("--kimodo-root", type=Path, default=kimodo_root)
    parser.add_argument(
        "--kimodo-mlx-dir",
        type=Path,
        default=Path(os.environ.get("KIMODO_MLX_DIR", str(kimodo_root / "kimodo-mlx"))),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("KIMODO_MODEL_DIR", str(kimodo_root / "weights"))),
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run a live ~2s M5 MLX bf16 + wired-limit + safetensors cache verification and exit.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    kimodo_root = args.kimodo_root.resolve()
    config = M5RuntimeConfig(
        host=args.host,
        port=args.port,
        engine_mode=args.engine_mode,
        activations=args.activations,
        wired_limit_gb=args.wired_limit_gb,
        cache_limit_gb=args.cache_limit_gb,
        soft_memory_threshold=args.soft_memory_threshold,
        hard_memory_threshold=args.hard_memory_threshold,
        keep_warm_interval=args.keep_warm_interval,
        keep_warm_window=args.keep_warm_window,
        idle_release=not args.no_idle_release,
        ram_cache_entries=args.ram_cache_entries,
        parent_pid=args.parent_pid,
        kimodo_root=kimodo_root,
        kimodo_mlx_dir=args.kimodo_mlx_dir.resolve(),
        model_dir=args.model_dir.resolve(),
        cache_dir=(kimodo_root / "cache" / "embeddings").resolve(),
        motions_dir=(kimodo_root / "motions").resolve(),
        default_skeleton=args.skeleton,
    )

    if args.self_test:
        return run_self_test(config)

    engine = KimodoM5Engine(config)
    engine.initialize()

    server = ThreadingHTTPServer((config.host, config.port), create_http_handler(engine))
    server.daemon_threads = True

    shutdown_once = threading.Event()
    watchdog_stop = threading.Event()

    def graceful_shutdown(_signum: Optional[int] = None, _frame: Any = None) -> None:
        if shutdown_once.is_set():
            return
        shutdown_once.set()
        watchdog_stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, graceful_shutdown)
    signal.signal(signal.SIGTERM, graceful_shutdown)
    start_parent_watchdog(config.parent_pid, graceful_shutdown, watchdog_stop)

    health = engine.health_response()
    sys.stderr.write(
        f"[kimodo-server] Listening on http://{config.host}:{config.port} "
        f"state={health['state']} mode={health['engineMode']} "
        f"device={health['device']['deviceName'] if health['device'] else 'none'} "
        f"wiredLimitGb={health['device']['wiredLimitGb'] if health['device'] else 0}\n"
    )
    sys.stderr.flush()

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        watchdog_stop.set()
        server.server_close()
        engine.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
