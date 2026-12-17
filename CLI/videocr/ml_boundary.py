"""Variable-length 1D temporal ML boundary & alpha prediction interfaces and pure-NumPy TCN runtime."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from .refinement_frames import WindowFrames
    from .temporal_refinement import Track

SCHEMA_VERSION: int = 1
SEQ_CHANNELS: int = 22
META_DIM: int = 10
MAX_SEQ_LEN: int = 256

PATCH_FRAMES: int = 13
PATCH_HEIGHT: int = 48
PATCH_WIDTH: int = 192

SEQ_CHANNEL_NAMES: tuple[str, ...] = (
    'valid_mask',
    'rel_time_s',
    'log_dt_ms',
    'in_orig_ocr',
    'raw_response',
    'calibrated_vis',
    'control_response',
    'snr_margin',
    'block_support',
    'pos_block_frac',
    'block_p25',
    'block_p75',
    'block_iqr',
    'block_std',
    'roi_mae_prev',
    'roi_mae_next',
    'bg_mae_prev',
    'roi_bg_mae_ratio',
    'rival_raw_resp',
    'rival_support',
    'rival_in_orig',
    'rival_exists_mask',
)

META_FIELD_NAMES: tuple[str, ...] = (
    'is_opening',
    'log_valid_blocks',
    'log_bg_count',
    'log_clear_count',
    'log_scale_med',
    'bg_noise_med',
    'line_count_norm',
    'log_orig_dur_ms',
    'log_neighbor_gap_ms',
    'rival_spatial_iou',
)

assert len(SEQ_CHANNEL_NAMES) == SEQ_CHANNELS
assert len(META_FIELD_NAMES) == META_DIM

REQUIRED_CSR_KEYS: tuple[str, ...] = (
    'schema_version',
    'x_seq_flat',
    'seq_offsets',
    'pivots',
    'frame_ids_flat',
    'pts_ms_flat',
    'x_meta',
    'y_vis_flat',
    'alpha_gt_flat',
    'gt_boundary_idx',
    'sample_ids',
    'source_groups',
    'font_groups',
    'scenario_json',
)

VALID_ML_MODES: tuple[str, ...] = ('off', 'shadow', 'active')

# Guardrail/fallback reasons emitted by MLBoundaryRefiner that warrant timeline review when blocking >= 3f shifts.
ML_GUARDRAIL_VETO_REASONS: tuple[str, ...] = (
    'strong_stroke_shrink_veto',
    'blank_stroke_expand_veto',
    'flat_background_expand_veto',
    'hard_cut_cliff_expand_veto',
    'high_risk_fallback',
    'non_positive_duration_fallback',
    'joint_overlap_revert_fallback',
)


@dataclass
class EndpointFeaturePacket:
    """Variable-length physical feature sequence & metadata for a single subtitle endpoint."""

    x_seq: np.ndarray              # [L, 22], float32
    x_meta: np.ndarray             # [10], float32
    pivot: int
    frame_ids: np.ndarray          # [L], int32
    pts_ms: np.ndarray             # [L], float64
    is_opening: bool
    boundary_frame: int
    track_start: int
    track_end: int
    zone: int
    sample_id: str = ''
    source_group: str = ''
    font_group: str = ''
    scenario_json: str = '{}'
    y_vis: np.ndarray | None = None
    alpha_gt: np.ndarray | None = None
    gt_boundary_idx: int = -1
    patches: np.ndarray | None = None


def _patches_sidecar_path(shard_path: Path) -> Path:
    stem = shard_path.stem
    suffix = shard_path.suffix or '.npz'
    return shard_path.with_name(f'{stem}_patches{suffix}')


def save_csr_shard(
    path: str | Path,
    packets: Sequence[EndpointFeaturePacket],
    *,
    save_patches: bool = False,
) -> Path:
    """Serialize variable-length EndpointFeaturePacket records into a zero-padding CSR .npz shard."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = len(packets)

    offsets = np.zeros(n + 1, dtype=np.int64)
    x_seq_parts: list[np.ndarray] = []
    frame_id_parts: list[np.ndarray] = []
    pts_ms_parts: list[np.ndarray] = []
    y_vis_parts: list[np.ndarray] = []
    alpha_gt_parts: list[np.ndarray] = []

    pivots = np.zeros(n, dtype=np.int32)
    x_meta = np.zeros((n, META_DIM), dtype=np.float32)
    gt_boundary_idx = np.full(n, -1, dtype=np.int32)
    boundary_frames = np.full(n, -1, dtype=np.int32)
    track_starts = np.zeros(n, dtype=np.int32)
    track_ends = np.zeros(n, dtype=np.int32)
    zones = np.zeros(n, dtype=np.int32)

    sample_ids: list[str] = []
    source_groups: list[str] = []
    font_groups: list[str] = []
    scenario_json: list[str] = []

    cursor = 0
    for i, pkt in enumerate(packets):
        seq = np.asarray(pkt.x_seq, dtype=np.float32)
        if seq.ndim != 2 or seq.shape[1] != SEQ_CHANNELS:
            raise ValueError(f'Packet {i} x_seq shape {seq.shape} does not match [L, {SEQ_CHANNELS}]')
        seq_len = int(seq.shape[0])

        meta = np.asarray(pkt.x_meta, dtype=np.float32).reshape(-1)
        if meta.shape[0] != META_DIM:
            raise ValueError(f'Packet {i} x_meta length {meta.shape[0]} != {META_DIM}')

        fids = np.asarray(pkt.frame_ids, dtype=np.int32).reshape(-1)
        pts = np.asarray(pkt.pts_ms, dtype=np.float64).reshape(-1)
        if fids.shape[0] != seq_len or pts.shape[0] != seq_len:
            raise ValueError(
                f'Packet {i} length mismatch: x_seq={seq_len}, frame_ids={fids.shape[0]}, pts_ms={pts.shape[0]}'
            )

        if pkt.y_vis is None:
            y_vis = np.full(seq_len, -1.0, dtype=np.float32)
        else:
            y_vis = np.asarray(pkt.y_vis, dtype=np.float32).reshape(-1)
            if y_vis.shape[0] != seq_len:
                raise ValueError(f'Packet {i} y_vis length {y_vis.shape[0]} != {seq_len}')

        if pkt.alpha_gt is None:
            alpha_gt = np.full(seq_len, -1.0, dtype=np.float32)
        else:
            alpha_gt = np.asarray(pkt.alpha_gt, dtype=np.float32).reshape(-1)
            if alpha_gt.shape[0] != seq_len:
                raise ValueError(f'Packet {i} alpha_gt length {alpha_gt.shape[0]} != {seq_len}')

        x_seq_parts.append(seq)
        frame_id_parts.append(fids)
        pts_ms_parts.append(pts)
        y_vis_parts.append(y_vis)
        alpha_gt_parts.append(alpha_gt)

        cursor += seq_len
        offsets[i + 1] = cursor
        pivots[i] = int(pkt.pivot)
        x_meta[i] = meta
        gt_boundary_idx[i] = int(pkt.gt_boundary_idx)
        boundary_frames[i] = int(pkt.boundary_frame)
        track_starts[i] = int(pkt.track_start)
        track_ends[i] = int(pkt.track_end)
        zones[i] = int(pkt.zone)
        sample_ids.append(str(pkt.sample_id))
        source_groups.append(str(pkt.source_group))
        font_groups.append(str(pkt.font_group))
        scenario_json.append(str(pkt.scenario_json))

    if n > 0:
        x_seq_flat = np.concatenate(x_seq_parts, axis=0).astype(np.float32, copy=False)
        frame_ids_flat = np.concatenate(frame_id_parts, axis=0).astype(np.int32, copy=False)
        pts_ms_flat = np.concatenate(pts_ms_parts, axis=0).astype(np.float64, copy=False)
        y_vis_flat = np.concatenate(y_vis_parts, axis=0).astype(np.float32, copy=False)
        alpha_gt_flat = np.concatenate(alpha_gt_parts, axis=0).astype(np.float32, copy=False)
    else:
        x_seq_flat = np.zeros((0, SEQ_CHANNELS), dtype=np.float32)
        frame_ids_flat = np.zeros((0,), dtype=np.int32)
        pts_ms_flat = np.zeros((0,), dtype=np.float64)
        y_vis_flat = np.zeros((0,), dtype=np.float32)
        alpha_gt_flat = np.zeros((0,), dtype=np.float32)

    sample_ids_arr = np.asarray(sample_ids, dtype=np.str_)
    source_groups_arr = np.asarray(source_groups, dtype=np.str_)
    font_groups_arr = np.asarray(font_groups, dtype=np.str_)
    scenario_json_arr = np.asarray(scenario_json, dtype=np.str_)

    np.savez_compressed(
        dst,
        schema_version=np.int32(SCHEMA_VERSION),
        x_seq_flat=x_seq_flat,
        seq_offsets=offsets,
        pivots=pivots,
        frame_ids_flat=frame_ids_flat,
        pts_ms_flat=pts_ms_flat,
        x_meta=x_meta,
        y_vis_flat=y_vis_flat,
        alpha_gt_flat=alpha_gt_flat,
        gt_boundary_idx=gt_boundary_idx,
        sample_ids=sample_ids_arr,
        source_groups=source_groups_arr,
        font_groups=font_groups_arr,
        scenario_json=scenario_json_arr,
        boundary_frames=boundary_frames,
        track_starts=track_starts,
        track_ends=track_ends,
        zones=zones,
    )

    if save_patches:
        patches_arr = np.zeros((n, PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3), dtype=np.uint8)
        for i, pkt in enumerate(packets):
            if pkt.patches is not None:
                patch = np.asarray(pkt.patches, dtype=np.uint8)
                if patch.shape != (PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3):
                    raise ValueError(
                        f'Packet {i} patches shape {patch.shape} != {(PATCH_FRAMES, PATCH_HEIGHT, PATCH_WIDTH, 3)}'
                    )
                patches_arr[i] = patch
        patch_dst = _patches_sidecar_path(dst)
        np.savez_compressed(patch_dst, patches=patches_arr, sample_ids=sample_ids_arr)

    return dst


def load_csr_shard(
    path: str | Path,
    *,
    load_patches: bool | None = None,
) -> dict[str, np.ndarray]:
    """Load a CSR .npz shard into an in-memory dictionary (closing the file handle)."""
    src = Path(path)
    with np.load(src, allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}

    missing = [k for k in REQUIRED_CSR_KEYS if k not in data]
    if missing:
        raise KeyError(f'CSR shard {src} missing required keys: {missing}')

    patch_src = _patches_sidecar_path(src)
    should_load_patches = patch_src.is_file() if load_patches is None else bool(load_patches)
    if should_load_patches:
        if not patch_src.is_file():
            raise FileNotFoundError(f'Patches sidecar not found: {patch_src}')
        with np.load(patch_src, allow_pickle=False) as parch:
            if 'patches' in parch.files:
                data['patches'] = np.asarray(parch['patches'], dtype=np.uint8)
    return data


def unpack_csr_shard(data: Mapping[str, np.ndarray]) -> list[EndpointFeaturePacket]:
    """Unpack a CSR shard dictionary back into a list of EndpointFeaturePacket instances."""
    offsets = np.asarray(data['seq_offsets'], dtype=np.int64)
    n = max(0, int(offsets.shape[0]) - 1)

    x_seq_flat = np.asarray(data['x_seq_flat'], dtype=np.float32)
    frame_ids_flat = np.asarray(data['frame_ids_flat'], dtype=np.int32)
    pts_ms_flat = np.asarray(data['pts_ms_flat'], dtype=np.float64)
    x_meta_all = np.asarray(data['x_meta'], dtype=np.float32)
    pivots = np.asarray(data['pivots'], dtype=np.int32)
    y_vis_flat = np.asarray(data['y_vis_flat'], dtype=np.float32)
    alpha_gt_flat = np.asarray(data['alpha_gt_flat'], dtype=np.float32)
    gt_boundary_idx = np.asarray(data['gt_boundary_idx'], dtype=np.int32)
    sample_ids = data['sample_ids']
    source_groups = data['source_groups']
    font_groups = data['font_groups']
    scenario_json = data['scenario_json']

    boundary_frames = data.get('boundary_frames')
    track_starts = data.get('track_starts')
    track_ends = data.get('track_ends')
    zones = data.get('zones')
    patches_all = data.get('patches')

    packets: list[EndpointFeaturePacket] = []
    for i in range(n):
        lo = int(offsets[i])
        hi = int(offsets[i + 1])
        x_seq = x_seq_flat[lo:hi].copy()
        fids = frame_ids_flat[lo:hi].copy()
        pts = pts_ms_flat[lo:hi].copy()
        meta = x_meta_all[i].copy()
        pivot = int(pivots[i])
        is_opening = bool(meta[0] >= 0.5)

        if boundary_frames is not None:
            b_frame = int(boundary_frames[i])
        elif 0 <= pivot < len(fids):
            b_frame = int(fids[pivot])
        else:
            b_frame = -1

        t_start = int(track_starts[i]) if track_starts is not None else max(0, b_frame)
        t_end = int(track_ends[i]) if track_ends is not None else (max(0, b_frame) + 1)
        zone = int(zones[i]) if zones is not None else 0

        yv_slice = y_vis_flat[lo:hi]
        y_vis = None if (yv_slice.size > 0 and bool(np.all(yv_slice < -0.5))) else yv_slice.copy()
        if yv_slice.size == 0:
            y_vis = None

        ag_slice = alpha_gt_flat[lo:hi]
        alpha_gt = None if (ag_slice.size > 0 and bool(np.all(ag_slice < -0.5))) else ag_slice.copy()
        if ag_slice.size == 0:
            alpha_gt = None

        patch = None
        if patches_all is not None and i < len(patches_all):
            patch = np.asarray(patches_all[i], dtype=np.uint8).copy()

        packets.append(
            EndpointFeaturePacket(
                x_seq=x_seq,
                x_meta=meta,
                pivot=pivot,
                frame_ids=fids,
                pts_ms=pts,
                is_opening=is_opening,
                boundary_frame=b_frame,
                track_start=t_start,
                track_end=t_end,
                zone=zone,
                sample_id=str(sample_ids[i]),
                source_group=str(source_groups[i]),
                font_group=str(font_groups[i]),
                scenario_json=str(scenario_json[i]),
                y_vis=y_vis,
                alpha_gt=alpha_gt,
                gt_boundary_idx=int(gt_boundary_idx[i]),
                patches=patch,
            )
        )
    return packets


def decode_optimal_step(
    p_vis: np.ndarray,
    valid_mask: np.ndarray,
    *,
    eps: float = 1e-6,
) -> int:
    """Global O(L) maximum log-likelihood 1D active-segment onset decoder (Kadane DP).

    Maximizes total log-likelihood of a single visible segment [b, e) (0...0 | 1...1 | 0...0):
        sum_{t=b}^{e-1} m_t * log((p_t + eps) / (1 - p_t + eps))
    - For long subtitles extending to L-1 (p_t > 0.5 through L-1), e == L and this is
      mathematically identical to the monotone step decoder.
    - For subtitles shorter than the inward window (2000 ms), e stops at the opposite
      boundary so trailing zeros cannot bias the onset b.
    """
    p = np.asarray(p_vis, dtype=np.float64).reshape(-1)
    m_raw = np.asarray(valid_mask, dtype=np.float64).reshape(-1)
    seq_len = int(p.shape[0])
    if seq_len <= 1:
        return 0
    if m_raw.shape[0] != seq_len:
        raise ValueError(f'p_vis length {seq_len} != valid_mask length {m_raw.shape[0]}')

    p = np.clip(np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    m = (np.nan_to_num(m_raw, nan=0.0) > 0.5).astype(np.float64)

    log_off = m * np.log(1.0 - p + eps)
    log_on = m * np.log(p + eps)
    ll = log_on - log_off  # masked log-odds; 0.0 on invalid frames

    # Kadane's algorithm for maximum-sum subarray [b, e) with b >= 1
    best_sum = 0.0
    best_b = -1
    best_e = -1
    cur_sum = 0.0
    cur_b = 1
    for t in range(1, seq_len):
        val = float(ll[t])
        if cur_sum <= 0.0:
            cur_sum = val
            cur_b = t
        else:
            cur_sum += val
        if cur_sum > best_sum + 1e-12:
            best_sum = cur_sum
            best_b = cur_b
            best_e = t + 1

    if best_b >= 1 and best_sum > 0.0:
        # Advance past any leading invalid frames inside [best_b, best_e)
        while best_b < best_e - 1 and m[best_b] <= 0.5:
            best_b += 1
        return max(1, min(seq_len - 1, int(best_b)))

    # Fallback when no positive log-odds segment exists (e.g. all p_vis <= 0.5):
    # use monotone step prefix/suffix score.
    pref_off = np.empty(seq_len + 1, dtype=np.float64)
    pref_off[0] = 0.0
    np.cumsum(log_off, out=pref_off[1:])
    pref_on = np.empty(seq_len + 1, dtype=np.float64)
    pref_on[0] = 0.0
    np.cumsum(log_on, out=pref_on[1:])
    scores = pref_off[1:seq_len] + (pref_on[seq_len] - pref_on[1:seq_len])
    max_score = float(np.max(scores))
    tied = np.flatnonzero(scores >= max_score - 1e-12) + 1
    valid_tied = [int(b) for b in tied if m[int(b)] > 0.5]
    return valid_tied[0] if valid_tied else int(tied[0])


def compute_shift_llr(
    p_vis: np.ndarray,
    valid_mask: np.ndarray,
    pred_idx: int,
    pivot: int,
    *,
    eps: float = 1e-6,
) -> float:
    """Compute Bayesian log-likelihood gain (in nats) of shifting boundary from pivot to pred_idx.

    Positive values quantify how strongly the visibility model prefers `pred_idx` over `pivot`.
    """
    p = np.asarray(p_vis, dtype=np.float64).reshape(-1)
    m = (np.nan_to_num(np.asarray(valid_mask, dtype=np.float64).reshape(-1), nan=0.0) > 0.5).astype(np.float64)
    seq_len = int(p.shape[0])
    if seq_len == 0 or pred_idx == pivot:
        return 0.0
    p = np.clip(np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0), eps, 1.0 - eps)
    ll = m * np.log(p / (1.0 - p))
    lo = max(0, min(seq_len, int(pred_idx)))
    hi = max(0, min(seq_len, int(pivot)))
    if lo < hi:
        # Moving boundary outward (earlier in unified sequence): gain is sum of log-odds on [pred, pivot)
        return float(np.sum(ll[lo:hi]))
    # Moving boundary inward (later in unified sequence): gain is -sum of log-odds on [pivot, pred)
    return float(-np.sum(ll[hi:lo]))


def compute_endpoint_risk(
    p_vis: np.ndarray,
    valid_mask: np.ndarray,
    pred_idx: int,
    pivot: int,
    *,
    temperature: float = 1.0,
) -> float:
    """Compute calibrated endpoint uncertainty risk score in [0, 1].

    Combines:
      1. Mean binary entropy of p_vis within +-2 frames of pred_idx;
      2. Displacement magnitude between pred_idx and rule pivot;
      3. Non-monotonicity violation across valid frames.
    """
    p_raw = np.asarray(p_vis, dtype=np.float64).reshape(-1)
    m_raw = np.asarray(valid_mask, dtype=np.float64).reshape(-1)
    seq_len = int(p_raw.shape[0])
    if seq_len == 0 or m_raw.shape[0] != seq_len:
        return 1.0

    valid = np.nan_to_num(m_raw, nan=0.0) > 0.5
    if not np.any(valid):
        return 1.0

    p = np.clip(np.nan_to_num(p_raw, nan=0.5, posinf=1.0, neginf=0.0), 1e-6, 1.0 - 1e-6)

    # 1. Local +-2 frame normalized binary entropy
    lo = max(0, int(pred_idx) - 2)
    hi = min(seq_len, int(pred_idx) + 3)
    win_valid = valid[lo:hi]
    if np.any(win_valid):
        pw = p[lo:hi][win_valid]
        ent = -(pw * np.log(pw) + (1.0 - pw) * np.log(1.0 - pw)) / np.log(2.0)
        local_entropy = float(np.clip(np.mean(ent), 0.0, 1.0))
    else:
        local_entropy = 1.0

    # 2. Displacement risk between ML boundary and rule pivot
    shift = abs(int(pred_idx) - int(pivot))
    shift_risk = float(1.0 - np.exp(-shift / 8.0))

    # 3. Monotonicity violation (in unified outer->inner order p_vis should be non-decreasing)
    pv = p[valid]
    if pv.size >= 2:
        neg_drops = np.maximum(0.0, -np.diff(pv))
        mono_violation = float(np.clip(np.mean(neg_drops) * 6.0 + 0.5 * np.max(neg_drops), 0.0, 1.0))
    else:
        mono_violation = 0.0

    raw = float(np.clip(0.50 * local_entropy + 0.25 * shift_risk + 0.25 * mono_violation, 0.0, 1.0))
    temp = max(1e-3, float(temperature))
    if abs(temp - 1.0) <= 1e-9:
        return raw

    eps = 1e-6
    clipped = min(1.0 - eps, max(eps, raw))
    logit = float(np.log(clipped / (1.0 - clipped)))
    scaled = logit / temp
    return float(1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0))))


_F32_P = np.float32(0.3275911)
_F32_A1 = np.float32(0.254829592)
_F32_A2 = np.float32(-0.284496736)
_F32_A3 = np.float32(1.421413741)
_F32_A4 = np.float32(-1.453152027)
_F32_A5 = np.float32(1.061405429)
_F32_HALF = np.float32(0.5)
_F32_ONE = np.float32(1.0)
_F32_INV_SQRT2 = np.float32(0.7071067811865475)


def _erf_approx(x: np.ndarray) -> np.ndarray:
    """Vectorized float32 Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 2e-7)."""
    ax = np.abs(x)
    t = _F32_ONE / (_F32_ONE + _F32_P * ax)
    poly = ((((_F32_A5 * t + _F32_A4) * t + _F32_A3) * t + _F32_A2) * t + _F32_A1) * t
    y = _F32_ONE - poly * np.exp(-(ax * ax))
    return np.copysign(y, x)


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact float32 GELU matching PyTorch nn.GELU(approximate='none') to < 2e-7."""
    x32 = np.asarray(x, dtype=np.float32)
    return _F32_HALF * x32 * (_F32_ONE + _erf_approx(x32 * _F32_INV_SQRT2))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x_clip))).astype(np.float32)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + np.float32(eps))
    return (normed * weight + bias).astype(np.float32)


def _squeeze_conv_weight(w: np.ndarray, expected_ndim: int = 2) -> np.ndarray:
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim == 3 and expected_ndim == 2:
        if arr.shape[-1] == 1:
            return arr[:, :, 0]
        if arr.shape[1] == 1:
            return arr[:, 0, :]
    return arr


@dataclass
class _TCNBlockWeights:
    dilation: int
    dw_w: np.ndarray   # [C, K]
    dw_b: np.ndarray   # [C]
    pw_w: np.ndarray   # [C, C]
    pw_b: np.ndarray   # [C]
    ln_w: np.ndarray   # [C]
    ln_b: np.ndarray   # [C]


class NumpyDilatedTCN:
    """Pure-NumPy variable-length Dilated Depthwise-Separable 1D-CNN with FiLM conditioning.

    Architecture (matches Blueprint Section 5.1):
      - Input projection: Conv1d(22 -> C, k=1) + GELU, masked by valid_mask
      - FiLM MLP: Linear(10 -> C) + GELU + Linear(C -> 2*C) -> (gamma, beta)
      - N residual blocks (default d = 1, 2, 4, 8, 16):
          DepthwiseConv1d(C, k=5, dilation=d, padding=2*d)
          -> PointwiseConv1d(C -> C, k=1)
          -> LayerNorm(C, eps=1e-5)
          -> FiLM: (1 + gamma) * y + beta
          -> GELU
          -> residual + valid_mask zeroing
      - Dual 1x1 output heads: head_vis (Sigmoid), head_alpha (Sigmoid), masked by valid_mask
    """

    def __init__(
        self,
        weights: Mapping[str, np.ndarray],
        *,
        dilations: Sequence[int] | None = None,
    ) -> None:
        self.in_proj_w = _squeeze_conv_weight(weights['in_proj_w'], 2)  # [C, 22]
        self.in_proj_b = np.asarray(weights['in_proj_b'], dtype=np.float32).reshape(-1)
        self.channels = int(self.in_proj_w.shape[0])
        self.in_channels = int(self.in_proj_w.shape[1])

        self.film_fc1_w = _squeeze_conv_weight(weights['film_fc1_w'], 2)  # [C, 10]
        self.film_fc1_b = np.asarray(weights['film_fc1_b'], dtype=np.float32).reshape(-1)
        self.film_fc2_w = _squeeze_conv_weight(weights['film_fc2_w'], 2)  # [2*C, C]
        self.film_fc2_b = np.asarray(weights['film_fc2_b'], dtype=np.float32).reshape(-1)

        # Infer block count from weights keys blocks.{i}.dw_w
        block_indices: list[int] = []
        idx = 0
        while f'blocks.{idx}.dw_w' in weights:
            block_indices.append(idx)
            idx += 1
        if not block_indices:
            raise ValueError('No TCN residual block weights found (expected blocks.0.dw_w, ...)')

        if dilations is not None:
            dil_list = [int(d) for d in dilations]
        elif 'dilations' in weights:
            dil_list = [int(d) for d in np.asarray(weights['dilations']).reshape(-1)]
        else:
            dil_list = [2 ** i for i in range(len(block_indices))]

        if len(dil_list) != len(block_indices):
            raise ValueError(f'Dilations length {len(dil_list)} != block count {len(block_indices)}')

        self.blocks: list[_TCNBlockWeights] = []
        for i, d in zip(block_indices, dil_list):
            dw_w = _squeeze_conv_weight(weights[f'blocks.{i}.dw_w'], 2)  # [C, K]
            dw_b = np.asarray(weights[f'blocks.{i}.dw_b'], dtype=np.float32).reshape(-1)
            pw_w = _squeeze_conv_weight(weights[f'blocks.{i}.pw_w'], 2)  # [C, C]
            pw_b = np.asarray(weights[f'blocks.{i}.pw_b'], dtype=np.float32).reshape(-1)
            ln_w = np.asarray(weights[f'blocks.{i}.ln_w'], dtype=np.float32).reshape(-1)
            ln_b = np.asarray(weights[f'blocks.{i}.ln_b'], dtype=np.float32).reshape(-1)
            self.blocks.append(_TCNBlockWeights(d, dw_w, dw_b, pw_w, pw_b, ln_w, ln_b))

        self.head_vis_w = _squeeze_conv_weight(weights['head_vis_w'], 2).reshape(1, self.channels)
        self.head_vis_b = np.asarray(weights['head_vis_b'], dtype=np.float32).reshape(1)
        self.head_alpha_w = _squeeze_conv_weight(weights['head_alpha_w'], 2).reshape(1, self.channels)
        self.head_alpha_b = np.asarray(weights['head_alpha_b'], dtype=np.float32).reshape(1)
        self.temperature = float(np.asarray(weights['temperature']).item()) if 'temperature' in weights else 1.0

    @classmethod
    def from_npz(cls, path: str | Path) -> NumpyDilatedTCN:
        src = Path(path)
        with np.load(src, allow_pickle=False) as archive:
            weights = {k: np.asarray(archive[k]) for k in archive.files}
        return cls(weights)

    @classmethod
    def random_init(
        cls,
        *,
        channels: int = 64,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
        kernel_size: int = 5,
        seed: int = 0,
    ) -> NumpyDilatedTCN:
        rng = np.random.default_rng(seed)
        c = int(channels)
        k = int(kernel_size)
        weights: dict[str, np.ndarray] = {
            'in_proj_w': (rng.standard_normal((c, SEQ_CHANNELS)) * np.sqrt(2.0 / SEQ_CHANNELS)).astype(np.float32),
            'in_proj_b': np.zeros(c, dtype=np.float32),
            'film_fc1_w': (rng.standard_normal((c, META_DIM)) * np.sqrt(2.0 / META_DIM)).astype(np.float32),
            'film_fc1_b': np.zeros(c, dtype=np.float32),
            'film_fc2_w': (rng.standard_normal((2 * c, c)) * 0.05).astype(np.float32),
            'film_fc2_b': np.zeros(2 * c, dtype=np.float32),
            'dilations': np.asarray(list(dilations), dtype=np.int32),
            'head_vis_w': (rng.standard_normal((1, c)) * np.sqrt(1.0 / c)).astype(np.float32),
            'head_vis_b': np.zeros(1, dtype=np.float32),
            'head_alpha_w': (rng.standard_normal((1, c)) * np.sqrt(1.0 / c)).astype(np.float32),
            'head_alpha_b': np.zeros(1, dtype=np.float32),
            'temperature': np.float32(1.0),
        }
        for i in range(len(dilations)):
            weights[f'blocks.{i}.dw_w'] = (rng.standard_normal((c, k)) * np.sqrt(2.0 / k)).astype(np.float32)
            weights[f'blocks.{i}.dw_b'] = np.zeros(c, dtype=np.float32)
            weights[f'blocks.{i}.pw_w'] = (rng.standard_normal((c, c)) * np.sqrt(2.0 / c)).astype(np.float32)
            weights[f'blocks.{i}.pw_b'] = np.zeros(c, dtype=np.float32)
            weights[f'blocks.{i}.ln_w'] = np.ones(c, dtype=np.float32)
            weights[f'blocks.{i}.ln_b'] = np.zeros(c, dtype=np.float32)
        return cls(weights)

    def to_weight_dict(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            'in_proj_w': self.in_proj_w,
            'in_proj_b': self.in_proj_b,
            'film_fc1_w': self.film_fc1_w,
            'film_fc1_b': self.film_fc1_b,
            'film_fc2_w': self.film_fc2_w,
            'film_fc2_b': self.film_fc2_b,
            'dilations': np.asarray([b.dilation for b in self.blocks], dtype=np.int32),
            'head_vis_w': self.head_vis_w,
            'head_vis_b': self.head_vis_b,
            'head_alpha_w': self.head_alpha_w,
            'head_alpha_b': self.head_alpha_b,
            'temperature': np.float32(self.temperature),
        }
        for i, blk in enumerate(self.blocks):
            out[f'blocks.{i}.dw_w'] = blk.dw_w
            out[f'blocks.{i}.dw_b'] = blk.dw_b
            out[f'blocks.{i}.pw_w'] = blk.pw_w
            out[f'blocks.{i}.pw_b'] = blk.pw_b
            out[f'blocks.{i}.ln_w'] = blk.ln_w
            out[f'blocks.{i}.ln_b'] = blk.ln_b
        return out

    def save_npz(self, path: str | Path) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **self.to_weight_dict())
        return dst

    def predict(
        self,
        x_seq: np.ndarray,
        valid_mask: np.ndarray,
        x_meta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run variable-length forward pass.

        Args:
            x_seq: [L, 22] float32 feature sequence.
            valid_mask: [L] float32/bool validity mask (1=valid, 0=pad).
            x_meta: [10] float32 static metadata vector.

        Returns:
            (p_vis, alpha_hat): both float32 arrays of shape [L], in [0, 1] on valid frames and 0.0 on padded frames.
        """
        seq = np.asarray(x_seq, dtype=np.float32)
        if seq.ndim != 2 or seq.shape[1] != self.in_channels:
            raise ValueError(f'Expected x_seq shape [L, {self.in_channels}], got {seq.shape}')
        seq_len = int(seq.shape[0])
        if seq_len == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty.copy()

        mask_1d = (np.nan_to_num(np.asarray(valid_mask, dtype=np.float32).reshape(-1), nan=0.0) > 0.5).astype(np.float32)
        if mask_1d.shape[0] != seq_len:
            raise ValueError(f'valid_mask length {mask_1d.shape[0]} != seq_len {seq_len}')
        mask_2d = mask_1d[:, None]

        # Completely isolate padded frames (even against NaN/Inf in padded rows) before projection.
        clean_seq = np.where(mask_2d > 0.5, np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0), np.float32(0.0))
        meta = np.nan_to_num(np.asarray(x_meta, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if meta.shape[0] != self.film_fc1_w.shape[1]:
            raise ValueError(f'Expected x_meta length {self.film_fc1_w.shape[1]}, got {meta.shape[0]}')

        # FiLM conditioning: (gamma, beta) of shape [C]
        film_h = _gelu(meta @ self.film_fc1_w.T + self.film_fc1_b)
        film_gb = film_h @ self.film_fc2_w.T + self.film_fc2_b
        gamma = film_gb[:self.channels]
        beta = film_gb[self.channels:]

        # Input projection + GELU + mask
        h = _gelu(clean_seq @ self.in_proj_w.T + self.in_proj_b) * mask_2d

        # Dilated depthwise-separable residual blocks
        for blk in self.blocks:
            k_size = int(blk.dw_w.shape[1])
            d = blk.dilation
            pad = (k_size // 2) * d
            h_pad = np.pad(h, ((pad, pad), (0, 0)), mode='constant', constant_values=np.float32(0.0))
            out = np.broadcast_to(blk.dw_b, (seq_len, self.channels)).copy()
            for k in range(k_size):
                offset = k * d
                out += h_pad[offset:offset + seq_len] * blk.dw_w[:, k]
            out = out @ blk.pw_w.T + blk.pw_b
            out = _layer_norm(out, blk.ln_w, blk.ln_b, eps=1e-5)
            out = out * (np.float32(1.0) + gamma) + beta
            out = _gelu(out)
            h = (h + out) * mask_2d

        vis_logits = (h @ self.head_vis_w.T + self.head_vis_b).reshape(seq_len)
        alpha_logits = (h @ self.head_alpha_w.T + self.head_alpha_b).reshape(seq_len)
        p_vis = (_sigmoid(vis_logits) * mask_1d).astype(np.float32)
        alpha_hat = (_sigmoid(alpha_logits) * mask_1d).astype(np.float32)
        return p_vis, alpha_hat


def _joint_overlap_split(
    left_probs: Mapping[int, float],
    right_probs: Mapping[int, float],
    lo: int,
    hi: int,
    eps: float = 0.02,
) -> int:
    """Choose optimal non-overlapping cut frame in [lo, hi] comparing left vs right visibility probs.

    Clamps probabilities with `eps` (default 0.02) so two saturated >98% probabilities
    (e.g. 0.9999 vs 0.9990) are treated as an honest tie instead of generating artificial
    multi-nat dominance from tail numerical noise.
    """
    frames = list(range(lo, hi))
    if not frames:
        return lo
    n = len(frames)
    left_log = np.empty(n, dtype=np.float64)
    right_log = np.empty(n, dtype=np.float64)
    p_lo = float(max(1e-6, min(0.25, eps)))
    p_hi = 1.0 - p_lo
    for idx, f in enumerate(frames):
        pl = min(p_hi, max(p_lo, float(left_probs.get(f, 0.5))))
        pr = min(p_hi, max(p_lo, float(right_probs.get(f, 0.5))))
        # Frame assigned to left: left visible & right invisible; assigned to right: right visible & left invisible.
        left_log[idx] = np.log(pl) + np.log(1.0 - pr)
        right_log[idx] = np.log(pr) + np.log(1.0 - pl)

    pref_l = np.concatenate(([0.0], np.cumsum(left_log)))
    suff_r = np.concatenate((np.cumsum(right_log[::-1])[::-1], [0.0]))
    best_k = int(np.argmax(pref_l + suff_r))
    return lo + best_k


def _check_physical_shift_guardrail(
    x_seq: np.ndarray,
    valid_mask: np.ndarray,
    pred_idx: int,
    pivot: int,
) -> str | None:
    """Physical stroke consistency guardrail against extreme spurious inward shrinks / blank expands.

    Returns a non-None fallback reason string when the proposed shift contradicts unambiguous
    physical stroke evidence on the shifted frame segment, or None when allowed.
    """
    if pred_idx == pivot:
        return None
    seq_len = int(x_seq.shape[0])
    lo = max(0, min(seq_len, min(int(pred_idx), int(pivot))))
    hi = max(0, min(seq_len, max(int(pred_idx), int(pivot))))
    if hi <= lo:
        return None

    seg_valid = valid_mask[lo:hi] > 0.5
    if not np.any(seg_valid):
        return None

    seg = x_seq[lo:hi][seg_valid]
    raw_resp = seg[:, 4]
    cal_vis = seg[:, 5]
    blk_sup = seg[:, 8]
    rival_raw = seg[:, 18]
    rival_exists = seg[:, 21] > 0.5

    if pred_idx > pivot:
        # Inward shrink: refuse to delete frames where own strokes are strong, calibrated,
        # and spatially well-supported without strong rival subtitle interference.
        raw_med = float(np.median(raw_resp))
        cal_med = float(np.median(cal_vis))
        sup_med = float(np.median(blk_sup))
        rival_med = float(np.median(rival_raw[rival_exists])) if np.any(rival_exists) else 0.0
        if cal_med >= 0.65 and raw_med >= 0.65 and sup_med >= 0.70 and rival_med < 0.50:
            return 'strong_stroke_shrink_veto'
    else:
        # Outward expand: refuse to expand into completely blank zero-stroke frames or
        # flat zero-calibrated non-saturated background plateaus.
        raw_p75 = float(np.quantile(raw_resp, 0.75))
        cal_p75 = float(np.quantile(cal_vis, 0.75))
        sup_med = float(np.median(blk_sup))
        if raw_p75 < 0.04 and sup_med < 0.25:
            return 'blank_stroke_expand_veto'
        if cal_p75 < 0.03 and raw_p75 < 0.85:
            return 'flat_background_expand_veto'

    return None


class OnnxDilatedTCN:
    """Optional ONNX Runtime inference backend for variable-length Dilated 1D-CNN."""

    def __init__(self, onnx_path: str | Path, *, temperature: float = 1.0) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=['CPUExecutionProvider'],
        )
        self.temperature = float(temperature)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        if 'temperature' in meta:
            try:
                self.temperature = float(meta['temperature'])
            except ValueError:
                pass

    def predict(
        self,
        x_seq: np.ndarray,
        valid_mask: np.ndarray,
        x_meta: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        seq = np.asarray(x_seq, dtype=np.float32)
        seq_len = int(seq.shape[0])
        if seq_len == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty.copy()
        mask_1d = (np.nan_to_num(np.asarray(valid_mask, dtype=np.float32).reshape(-1), nan=0.0) > 0.5).astype(np.float32)
        clean_seq = np.where(mask_1d[:, None] > 0.5, np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0), np.float32(0.0))
        meta = np.nan_to_num(np.asarray(x_meta, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)

        p_vis, alpha_hat = self.session.run(
            None,
            {
                'x_seq': clean_seq[None, :, :],
                'valid_mask': mask_1d[None, :],
                'x_meta': meta[None, :],
            },
        )
        return (
            (np.asarray(p_vis, dtype=np.float32).reshape(seq_len) * mask_1d).astype(np.float32),
            (np.asarray(alpha_hat, dtype=np.float32).reshape(seq_len) * mask_1d).astype(np.float32),
        )


def resolve_default_boundary_model_path() -> Path | None:
    """Locate default bundled boundary TCN weights (.npz or .onnx) if available."""
    import sys

    exe_dir = Path(sys.executable).resolve().parent
    here = Path(__file__).resolve()
    if '__compiled__' in globals() or getattr(sys, 'frozen', False):
        # Packaged standalone binary: resolve strictly relative to executable/package root
        # so it never accidentally loads weights from an unrelated parent source checkout.
        candidates = [
            exe_dir / 'models' / 'boundary_tcn_v1.npz',
            here.parent / 'models' / 'boundary_tcn_v1.npz',
            here.parents[1] / 'models' / 'boundary_tcn_v1.npz',
        ]
    else:
        candidates = [
            here.parents[2] / 'models' / 'boundary_tcn_v1.npz',
            here.parents[1] / 'models' / 'boundary_tcn_v1.npz',
            exe_dir / 'models' / 'boundary_tcn_v1.npz',
        ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _load_tcn_backend(weights_path: Path) -> NumpyDilatedTCN | OnnxDilatedTCN:
    if weights_path.suffix.lower() == '.onnx':
        return OnnxDilatedTCN(weights_path)
    return NumpyDilatedTCN.from_npz(weights_path)


class MLBoundaryRefiner:
    """Pluggable ML boundary refiner supporting off / shadow / active modes with safety guardrails."""

    def __init__(
        self,
        mode: str = 'off',
        weights_path: str | Path | None = None,
        *,
        model: NumpyDilatedTCN | OnnxDilatedTCN | None = None,
        packet_callback: Callable[[EndpointFeaturePacket, dict[str, Any]], None] | None = None,
        dump_patches: bool = False,
        temperature: float | None = None,
        min_valid_frames: int = 8,
        max_fallback_risk: float = 0.92,
        min_shift_llr: float = 3.0,
    ) -> None:
        normalized = mode.strip().lower()
        if normalized not in VALID_ML_MODES:
            raise ValueError(f"Invalid MLBoundaryRefiner mode '{mode}'. Must be one of {VALID_ML_MODES}.")
        self.mode = normalized
        if weights_path is None and model is None and normalized in ('shadow', 'active'):
            weights_path = resolve_default_boundary_model_path()
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.model_sha256: str | None = None
        if self.weights_path is not None and self.weights_path.is_file():
            import hashlib
            self.model_sha256 = hashlib.sha256(self.weights_path.read_bytes()).hexdigest()
        self.packet_callback = packet_callback
        self.dump_patches = bool(dump_patches)
        self.min_valid_frames = int(min_valid_frames)
        self.max_fallback_risk = float(max_fallback_risk)
        self.min_shift_llr = float(min_shift_llr)

        if model is not None:
            self.model: NumpyDilatedTCN | OnnxDilatedTCN | None = model
        elif self.weights_path is not None:
            self.model = _load_tcn_backend(self.weights_path)
        else:
            self.model = None

        if temperature is not None:
            self.temperature = float(temperature)
        elif self.model is not None:
            self.temperature = float(self.model.temperature)
        else:
            self.temperature = 1.0

    def refine_zone(
        self,
        reader: WindowFrames,
        stamps: Sequence[float],
        total_frames: int,
        tracks: Sequence[Track],
        *,
        coexisting: set[tuple[int, int]] | None = None,
        diag_logger: Any = None,
        packet_callback: Callable[[EndpointFeaturePacket, dict[str, Any]], None] | None = None,
        defer_logging: bool = False,
    ) -> list[dict[str, Any]]:
        """Extract endpoint sequences, optionally run ML inference, log diagnostics, and guard active edits."""
        cb = packet_callback if packet_callback is not None else self.packet_callback
        if self.mode == 'off' and cb is None:
            return []

        from .visibility import extract_endpoint_sequence

        coex = coexisting or set()
        records: list[dict[str, Any]] = []
        # Store per-track ML proposals for guarded active application:
        # track_idx -> {'orig': (s, e), 'open': ..., 'close': ...}
        proposals: dict[int, dict[str, Any]] = {}
        # Zone-scoped read-only caches (never mutate edge.responses):
        # - shared_resp_cache reuses own/rival edge projections across adjacent tracks (evicted past idx-2)
        # - zone_diff_cache reuses whole-zone uint8 frame diffs across overlapping endpoint windows
        shared_resp_cache: dict[int, dict[int, Any]] = {}
        zone_diff_cache: dict[tuple[int, int, int], float] = {}

        for idx, track in enumerate(tracks):
            if idx >= 2:
                old_t = tracks[idx - 2]
                if old_t.opening is not None:
                    shared_resp_cache.pop(id(old_t.opening), None)
                if old_t.closing is not None:
                    shared_resp_cache.pop(id(old_t.closing), None)
            orig_start, orig_end = int(track.start), int(track.end)
            proposals[idx] = {'orig': (orig_start, orig_end)}
            for opening in (True, False):
                rival = (tracks[idx - 1] if idx > 0 else None) if opening else (
                    tracks[idx + 1] if idx + 1 < len(tracks) else None
                )
                packet = extract_endpoint_sequence(
                    reader,
                    stamps,
                    total_frames,
                    track,
                    opening=opening,
                    rival_track=rival,
                    dump_patches=self.dump_patches,
                    shared_resp_cache=shared_resp_cache,
                    zone_diff_cache=zone_diff_cache,
                )
                if packet is None:
                    continue

                rule_boundary = packet.boundary_frame
                ml_boundary: int | None = None
                ml_raw_boundary: int | None = None
                ml_shift_llr: float | None = None
                ml_risk_score: float | None = None
                ml_alpha_curve: list[float] | None = None
                fallback_reason: str | None = None
                p_vis_map: dict[int, float] = {}
                alpha_map: dict[int, float] = {}

                edge_obj = track.opening if opening else track.closing
                if self.model is not None:
                    valid_mask = packet.x_seq[:, 0]
                    valid_count = int(np.count_nonzero(valid_mask > 0.5))
                    p_vis, alpha_hat = self.model.predict(packet.x_seq, valid_mask, packet.x_meta)
                    pred_idx = decode_optimal_step(p_vis, valid_mask)
                    ml_shift_llr = compute_shift_llr(p_vis, valid_mask, pred_idx, packet.pivot)
                    ml_risk_score = compute_endpoint_risk(
                        p_vis, valid_mask, pred_idx, packet.pivot, temperature=self.temperature
                    )
                    ml_alpha_curve = [round(float(v), 5) for v in alpha_hat]
                    for pos, fid in enumerate(packet.frame_ids):
                        if int(fid) >= 0 and valid_mask[pos] > 0.5:
                            p_vis_map[int(fid)] = float(p_vis[pos])
                            alpha_map[int(fid)] = float(alpha_hat[pos])

                    pred_frame = int(packet.frame_ids[pred_idx]) if 0 <= pred_idx < len(packet.frame_ids) else -1
                    ml_raw_boundary = pred_frame if 0 <= pred_frame < total_frames else None
                    if valid_count < self.min_valid_frames:
                        fallback_reason = 'insufficient_valid_frames'
                    elif pred_frame < 0 or pred_frame >= total_frames:
                        fallback_reason = 'invalid_predicted_frame'
                    elif ml_risk_score >= self.max_fallback_risk:
                        fallback_reason = 'high_risk_fallback'
                    elif pred_frame != rule_boundary and ml_shift_llr < self.min_shift_llr:
                        fallback_reason = 'below_llr_threshold'
                        ml_boundary = rule_boundary
                    else:
                        if (pred_frame != rule_boundary and pred_idx < packet.pivot
                                and edge_obj is not None and edge_obj.reason == 'hard_cut_exterior_cliff'):
                            phys_veto = 'hard_cut_cliff_expand_veto'
                        else:
                            phys_veto = (
                                _check_physical_shift_guardrail(packet.x_seq, valid_mask, pred_idx, packet.pivot)
                                if pred_frame != rule_boundary else None
                            )
                        if phys_veto is not None:
                            fallback_reason = phys_veto
                            ml_boundary = rule_boundary
                        else:
                            ml_boundary = pred_frame

                    proposals[idx]['open' if opening else 'close'] = {
                        'rule': rule_boundary,
                        'ml': ml_boundary,
                        'ml_raw': ml_raw_boundary,
                        'shift_llr': ml_shift_llr,
                        'risk': ml_risk_score,
                        'fallback': fallback_reason,
                        'p_vis_map': p_vis_map,
                        'alpha_map': alpha_map,
                        'alpha_hat': alpha_hat,
                        'frame_ids': packet.frame_ids,
                    }

                rule_reason = edge_obj.reason if edge_obj is not None else None
                rule_shift_f = (
                    abs(rule_boundary - edge_obj.base)
                    if edge_obj is not None else None
                )
                track_id = (
                    diag_logger.get_track_id(track)
                    if (diag_logger is not None and hasattr(diag_logger, 'get_track_id'))
                    else None
                )
                rec: dict[str, Any] = {
                    'zone': packet.zone,
                    'track_index': idx,
                    'track_id': track_id,
                    'text': track.subtitle.text,
                    'is_opening': opening,
                    'mode': self.mode,
                    'seq_len': int(packet.x_seq.shape[0]),
                    'pivot': packet.pivot,
                    'rule_boundary': rule_boundary,
                    'rule_reason': rule_reason,
                    'rule_shift_f': rule_shift_f,
                    'ml_boundary': ml_boundary,
                    'ml_raw_boundary': ml_raw_boundary,
                    'ml_shift_llr': round(ml_shift_llr, 4) if ml_shift_llr is not None else None,
                    'ml_risk_score': round(ml_risk_score, 5) if ml_risk_score is not None else None,
                    'ml_alpha_curve': ml_alpha_curve,
                    'applied': False,
                    'fallback_reason': fallback_reason,
                }
                records.append(rec)

                if cb is not None:
                    cb(packet, rec)

        if self.mode == 'active' and self.model is not None:
            # 1. Propose per-track intervals with single-track validity guardrails.
            proposed_ranges: list[tuple[int, int]] = []
            for idx, track in enumerate(tracks):
                orig_s, orig_e = proposals[idx]['orig']
                open_p = proposals[idx].get('open')
                close_p = proposals[idx].get('close')

                cand_s = open_p['ml'] if (open_p and open_p['ml'] is not None) else orig_s
                cand_e = (close_p['ml'] + 1) if (close_p and close_p['ml'] is not None) else orig_e

                if cand_e - cand_s < 1:
                    cand_s, cand_e = orig_s, orig_e
                    for p_side in (open_p, close_p):
                        if p_side is not None and (p_side.get('fallback') is None or p_side.get('ml') != p_side.get('rule')):
                            p_side['fallback'] = 'non_positive_duration_fallback'
                proposed_ranges.append((cand_s, cand_e))

            # 2. Resolve non-coexisting adjacent overlaps via joint probability split,
            #    while preventing an expanding neighbor from stealing verified frames owned
            #    by a non-retreating adjacent track.
            for idx in range(len(tracks) - 1):
                left_t, right_t = tracks[idx], tracks[idx + 1]
                if (id(left_t), id(right_t)) in coex:
                    continue
                ls, le = proposed_ranges[idx]
                rs, re = proposed_ranges[idx + 1]
                if le > rs:
                    orig_ls, orig_le = proposals[idx]['orig']
                    orig_rs, orig_re = proposals[idx + 1]['orig']
                    l_close = proposals[idx].get('close')
                    r_open = proposals[idx + 1].get('open')
                    l_probs = l_close['p_vis_map'] if l_close else {}
                    r_probs = r_open['p_vis_map'] if r_open else {}
                    # Keep at least 1 frame for each track when splitting overlap [rs, le).
                    lo_cut = max(ls + 1, rs)
                    hi_cut = min(re - 1, le)
                    if orig_le <= orig_rs:
                        # Non-aggression guard: if a neighbor did not retreat from its rule boundary,
                        # the opposite side's outward expansion may only claim the inter-track gap.
                        if rs <= orig_rs:
                            hi_cut = min(hi_cut, orig_rs)
                        if le >= orig_le:
                            lo_cut = max(lo_cut, orig_le)
                    if lo_cut <= hi_cut:
                        cut = _joint_overlap_split(l_probs, r_probs, lo_cut, hi_cut)
                        cut = max(lo_cut, min(hi_cut, cut))
                        proposed_ranges[idx] = (ls, cut)
                        proposed_ranges[idx + 1] = (cut, re)
                    else:
                        # Cannot split safely without collapsing a track: revert pair to rule boundaries.
                        proposed_ranges[idx] = proposals[idx]['orig']
                        proposed_ranges[idx + 1] = proposals[idx + 1]['orig']
                        for p_side in (proposals[idx].get('open'), l_close, r_open, proposals[idx + 1].get('close')):
                            if p_side is not None and p_side.get('fallback') is None and p_side.get('ml') != p_side.get('rule'):
                                p_side['fallback'] = 'joint_overlap_revert_fallback'

            # 3. Apply guarded intervals to tracks, attach calibrated alpha maps, and mark applied status.
            rec_lookup = {(r['track_index'], r['is_opening']): r for r in records}
            for idx, track in enumerate(tracks):
                new_s, new_e = proposed_ranges[idx]
                open_p = proposals[idx].get('open')
                close_p = proposals[idx].get('close')
                if new_e - new_s >= 1:
                    orig_s, orig_e = proposals[idx]['orig']
                    track.start = new_s
                    track.end = new_e
                    r_open = rec_lookup.get((idx, True))
                    if r_open is not None:
                        r_open['applied'] = (new_s != orig_s)
                        r_open['final_boundary'] = new_s
                        if open_p is not None:
                            r_open['fallback_reason'] = open_p.get('fallback')
                    r_close = rec_lookup.get((idx, False))
                    if r_close is not None:
                        r_close['applied'] = (new_e != orig_e)
                        r_close['final_boundary'] = new_e - 1
                        if close_p is not None:
                            r_close['fallback_reason'] = close_p.get('fallback')
                    # Attach ML endpoint diagnostics to track ONLY in active mode so shadow == off stays byte-identical.
                    ml_ep_meta: dict[str, dict[str, Any]] = {}
                    if r_open is not None:
                        ml_ep_meta['open'] = r_open
                    if r_close is not None:
                        ml_ep_meta['close'] = r_close
                    if ml_ep_meta:
                        setattr(track, 'ml_endpoint_records', ml_ep_meta)
                if open_p and open_p.get('alpha_map'):
                    setattr(track, 'ml_alpha_opening', open_p['alpha_map'])
                if close_p and close_p.get('alpha_map'):
                    setattr(track, 'ml_alpha_closing', close_p['alpha_map'])

        if not defer_logging and diag_logger is not None and hasattr(diag_logger, 'log_ml_endpoint_packet'):
            for rec in records:
                diag_logger.log_ml_endpoint_packet(rec)

        return records
