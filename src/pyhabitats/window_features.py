import math

import numpy as np
from numba import njit, prange
from scipy.ndimage import convolve

FIRSTORDER_FEATURES: frozenset[str] = frozenset(
    {
        "firstorder_entropy",
        "firstorder_mad",
        "firstorder_median",
    }
)
GLCM_FEATURES: frozenset[str] = frozenset(
    {
        "glcm_difference_average",
        "glcm_difference_entropy",
        "glcm_difference_variance",
        "glcm_imc1",
        "glcm_imc2",
        "glcm_inverse_variance",
        "glcm_joint_energy",
        "glcm_joint_entropy",
        "glcm_sum_entropy",
    }
)
GLRLM_FEATURES: frozenset[str] = frozenset(
    {
        "glrlm_long_run_emphasis",
        "glrlm_run_entropy",
        "glrlm_run_variance",
    }
)
GLSZM_FEATURES: frozenset[str] = frozenset(
    {
        "glszm_size_zone_non_uniformity_normalized",
        "glszm_small_area_high_gray_level_emphasis",
    }
)
NGTDM_FEATURES: frozenset[str] = frozenset(
    {
        "ngtdm_contrast",
        "ngtdm_strength",
    }
)

ALL_WINDOW_FEATURES: tuple[str, ...] = (
    "firstorder_entropy",
    "firstorder_mad",
    "firstorder_median",
    "glcm_difference_average",
    "glcm_difference_entropy",
    "glcm_difference_variance",
    "glcm_imc1",
    "glcm_imc2",
    "glcm_inverse_variance",
    "glcm_joint_energy",
    "glcm_joint_entropy",
    "glcm_sum_entropy",
    "glrlm_long_run_emphasis",
    "glrlm_run_entropy",
    "glrlm_run_variance",
    "glszm_size_zone_non_uniformity_normalized",
    "glszm_small_area_high_gray_level_emphasis",
    "ngtdm_contrast",
    "ngtdm_strength",
)

SUPPORTED_WINDOW_FEATURES: frozenset[str] = frozenset(ALL_WINDOW_FEATURES)
FEATURE_TO_IDX: dict[str, int] = {
    name: idx for idx, name in enumerate(ALL_WINDOW_FEATURES)
}

_DIRS_3D = np.array(
    [
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
        [0, 1, -1],
        [1, 0, 0],
        [1, 0, 1],
        [1, 0, -1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 1, 1],
        [1, 1, -1],
        [1, -1, 1],
        [1, -1, -1],
    ],
    dtype=np.int32,
)

def precompute_ngtdm_diff(
    binned_1based: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Precomputes global ROI neighborhood differences for NGTDM."""
    kernel = np.ones((3,) * binned_1based.ndim, dtype=np.float32)
    kernel[(1,) * binned_1based.ndim] = 0.0

    mask_f = (mask == 1).astype(np.float32)
    neighbor_sum = convolve(
        binned_1based.astype(np.float32) * mask_f, kernel, mode="constant", cval=0.0
    )
    neighbor_count = convolve(mask_f, kernel, mode="constant", cval=0.0)

    valid = (mask == 1) & (neighbor_count > 0)
    diff_map = np.zeros_like(binned_1based, dtype=np.float32)
    diff_map[valid] = np.abs(
        binned_1based[valid] - (neighbor_sum[valid] / neighbor_count[valid])
    )
    return diff_map, valid


@njit
def _compute_firstorder_patch(
    padded_img: np.ndarray,
    padded_mask: np.ndarray,
    padded_binned: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    wz: int,
    wy: int,
    wx: int,
    bins: int,
    need_vals: bool,
    need_entropy: bool,
) -> tuple[float, float, float]:
    max_n = wz * wy * wx
    n_valid = 0
    vals = np.empty(max_n, dtype=np.float64)
    counts = np.zeros(bins, dtype=np.int32)
    val_sum = 0.0

    for dz in range(wz):
        zz = z0 + dz
        for dy in range(wy):
            yy = y0 + dy
            for dx in range(wx):
                xx = x0 + dx
                if padded_mask[zz, yy, xx]:
                    if need_vals:
                        v = float(padded_img[zz, yy, xx])
                        vals[n_valid] = v
                        val_sum += v
                    if need_entropy:
                        b = padded_binned[zz, yy, xx]
                        if 1 <= b <= bins:
                            counts[b - 1] += 1
                    n_valid += 1

    if n_valid == 0:
        return 0.0, 0.0, 0.0

    entropy = 0.0
    if need_entropy:
        inv_n = 1.0 / n_valid
        for i in range(bins):
            c = counts[i]
            if c > 0:
                p = c * inv_n
                entropy -= p * math.log2(p)

    mad = 0.0
    median = 0.0
    if need_vals:
        mean_val = val_sum / n_valid
        mad_sum = 0.0
        for i in range(n_valid):
            mad_sum += abs(vals[i] - mean_val)
        mad = mad_sum / n_valid

        valid_slice = vals[:n_valid]
        valid_slice.sort()
        mid = n_valid // 2
        if n_valid % 2 == 1:
            median = valid_slice[mid]
        else:
            median = 0.5 * (valid_slice[mid - 1] + valid_slice[mid])

    return entropy, mad, median


@njit
def _compute_glcm_patch(
    padded_binned: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    wz: int,
    wy: int,
    wx: int,
    bins: int,
    n_dirs: int,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    P = np.zeros((bins, bins), dtype=np.float64)
    total = 0.0

    for dz in range(wz):
        zz = z0 + dz
        for dy in range(wy):
            yy = y0 + dy
            for dx in range(wx):
                xx = x0 + dx
                b1 = padded_binned[zz, yy, xx]
                if b1 <= 0:
                    continue
                i = b1 - 1
                for d in range(n_dirs):
                    nz = dz + _DIRS_3D[d, 0]
                    ny = dy + _DIRS_3D[d, 1]
                    nx = dx + _DIRS_3D[d, 2]
                    if 0 <= nz < wz and 0 <= ny < wy and 0 <= nx < wx:
                        b2 = padded_binned[z0 + nz, y0 + ny, x0 + nx]
                        if b2 > 0:
                            j = b2 - 1
                            P[i, j] += 1.0
                            P[j, i] += 1.0
                            total += 2.0

    if total == 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    inv_total = 1.0 / total
    px = np.zeros(bins, dtype=np.float64)
    p_diff = np.zeros(bins, dtype=np.float64)
    p_sum = np.zeros(2 * bins - 1, dtype=np.float64)

    joint_energy = 0.0
    joint_entropy = 0.0

    for i in range(bins):
        row_sum = 0.0
        for j in range(bins):
            val = P[i, j]
            if val > 0.0:
                p = val * inv_total
                P[i, j] = p
                row_sum += p
                joint_energy += p * p
                joint_entropy -= p * math.log2(p)
                diff_idx = i - j if i >= j else j - i
                p_diff[diff_idx] += p
                p_sum[i + j] += p
        px[i] = row_sum

    diff_avg = 0.0
    diff_ent = 0.0
    inv_var = 0.0
    for k in range(bins):
        pk = p_diff[k]
        if pk > 0.0:
            diff_avg += k * pk
            diff_ent -= pk * math.log2(pk)
            if k > 0:
                inv_var += pk / (k * k)

    diff_var = 0.0
    for k in range(bins):
        pk = p_diff[k]
        if pk > 0.0:
            d = k - diff_avg
            diff_var += d * d * pk

    sum_ent = 0.0
    for k in range(2 * bins - 1):
        pk = p_sum[k]
        if pk > 0.0:
            sum_ent -= pk * math.log2(pk)

    hx = 0.0
    for i in range(bins):
        pi = px[i]
        if pi > 0.0:
            hx -= pi * math.log2(pi)

    hxy1 = 0.0
    for i in range(bins):
        pi = px[i]
        if pi <= 0.0:
            continue
        for j in range(bins):
            pij = P[i, j]
            if pij > 0.0:
                pj = px[j]
                if pj > 0.0:
                    hxy1 -= pij * math.log2(pi * pj)

    hxy2 = 2.0 * hx
    imc1 = (joint_entropy - hxy1) / hx if hx > 0.0 else 0.0
    exponent = -2.0 * (hxy2 - joint_entropy)
    imc2_inner = 1.0 - math.exp(exponent) if exponent < 0.0 else 0.0
    imc2 = math.sqrt(imc2_inner) if imc2_inner > 0.0 else 0.0

    return (
        diff_avg,
        diff_ent,
        diff_var,
        imc1,
        imc2,
        inv_var,
        joint_energy,
        joint_entropy,
        sum_ent,
    )


@njit
def _compute_glrlm_patch(
    padded_binned: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    wz: int,
    wy: int,
    wx: int,
    bins: int,
    n_dirs: int,
) -> tuple[float, float, float]:
    max_run = wz
    max_run = max(max_run, wy)
    max_run = max(max_run, wx)

    R = np.zeros((bins, max_run), dtype=np.int32)
    total_runs = 0

    for d in range(n_dirs):
        step_z = _DIRS_3D[d, 0]
        step_y = _DIRS_3D[d, 1]
        step_x = _DIRS_3D[d, 2]

        for dz in range(wz):
            for dy in range(wy):
                for dx in range(wx):
                    b = padded_binned[z0 + dz, y0 + dy, x0 + dx]
                    if b <= 0:
                        continue

                    pz = dz - step_z
                    py = dy - step_y
                    px = dx - step_x
                    if (
                        0 <= pz < wz
                        and 0 <= py < wy
                        and 0 <= px < wx
                        and padded_binned[z0 + pz, y0 + py, x0 + px] == b
                    ):
                        continue

                    run_len = 1
                    nz = dz + step_z
                    ny = dy + step_y
                    nx = dx + step_x
                    while 0 <= nz < wz and 0 <= ny < wy and 0 <= nx < wx:
                        if padded_binned[z0 + nz, y0 + ny, x0 + nx] == b:
                            run_len += 1
                            nz += step_z
                            ny += step_y
                            nx += step_x
                        else:
                            break

                    R[b - 1, run_len - 1] += 1
                    total_runs += 1

    if total_runs == 0:
        return 0.0, 0.0, 0.0

    inv_total = 1.0 / total_runs
    lre = 0.0
    run_entropy = 0.0
    mean_j = 0.0

    for i in range(bins):
        for j in range(max_run):
            cnt = R[i, j]
            if cnt > 0:
                p = cnt * inv_total
                length = float(j + 1)
                lre += p * length * length
                run_entropy -= p * math.log2(p)
                mean_j += p * length

    run_var = 0.0
    for i in range(bins):
        for j in range(max_run):
            cnt = R[i, j]
            if cnt > 0:
                p = cnt * inv_total
                diff = float(j + 1) - mean_j
                run_var += p * diff * diff

    return lre, run_entropy, run_var


@njit
def _compute_glszm_patch(
    padded_binned: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    wz: int,
    wy: int,
    wx: int,
) -> tuple[float, float]:
    max_voxels = wz * wy * wx
    visited = np.zeros((wz, wy, wx), dtype=np.uint8)
    stack_z = np.empty(max_voxels, dtype=np.int32)
    stack_y = np.empty(max_voxels, dtype=np.int32)
    stack_x = np.empty(max_voxels, dtype=np.int32)
    sz_counts = np.zeros(max_voxels + 1, dtype=np.int32)

    n_zones = 0
    sahgle_num = 0.0

    for dz in range(wz):
        for dy in range(wy):
            for dx in range(wx):
                if visited[dz, dy, dx] != 0:
                    continue
                b = padded_binned[z0 + dz, y0 + dy, x0 + dx]
                if b <= 0:
                    continue

                visited[dz, dy, dx] = 1
                top = 0
                stack_z[0] = dz
                stack_y[0] = dy
                stack_x[0] = dx
                zone_size = 0

                while top >= 0:
                    cz = stack_z[top]
                    cy = stack_y[top]
                    cx = stack_x[top]
                    top -= 1
                    zone_size += 1

                    for oz in range(-1, 2):
                        nz = cz + oz
                        if nz < 0 or nz >= wz:
                            continue
                        for oy in range(-1, 2):
                            ny = cy + oy
                            if ny < 0 or ny >= wy:
                                continue
                            for ox in range(-1, 2):
                                if oz == 0 and oy == 0 and ox == 0:
                                    continue
                                nx = cx + ox
                                if nx < 0 or nx >= wx:
                                    continue
                                
                                if (
                                    visited[nz, ny, nx] == 0
                                    and padded_binned[z0 + nz, y0 + ny, x0 + nx] == b
                                ):
                                    visited[nz, ny, nx] = 1
                                    top += 1
                                    stack_z[top] = nz
                                    stack_y[top] = ny
                                    stack_x[top] = nx

                sz_counts[zone_size] += 1
                n_zones += 1
                bf = float(b)
                sf = float(zone_size)
                sahgle_num += (bf * bf) / (sf * sf)

    if n_zones == 0:
        return 0.0, 0.0

    sq_sum = 0.0
    for s in range(1, max_voxels + 1):
        c = sz_counts[s]
        if c > 0:
            sq_sum += float(c) * float(c)

    nz_f = float(n_zones)
    sznun = sq_sum / (nz_f * nz_f)
    sahgle = sahgle_num / nz_f
    return sznun, sahgle


@njit
def _compute_ngtdm_patch(
    padded_binned: np.ndarray,
    padded_ngtdm_diff: np.ndarray,
    padded_ngtdm_valid: np.ndarray,
    z0: int,
    y0: int,
    x0: int,
    wz: int,
    wy: int,
    wx: int,
    bins: int,
) -> tuple[float, float]:
    n_i = np.zeros(bins, dtype=np.float64)
    s_i = np.zeros(bins, dtype=np.float64)
    n_voxels = 0

    for dz in range(wz):
        zz = z0 + dz
        for dy in range(wy):
            yy = y0 + dy
            for dx in range(wx):
                xx = x0 + dx
                if padded_ngtdm_valid[zz, yy, xx]:
                    b = padded_binned[zz, yy, xx]
                    if 1 <= b <= bins:
                        n_i[b - 1] += 1.0
                        s_i[b - 1] += float(padded_ngtdm_diff[zz, yy, xx])
                        n_voxels += 1

    if n_voxels == 0:
        return 0.0, 0.0

    p_i = np.zeros(bins, dtype=np.float64)
    inv_n = 1.0 / n_voxels
    ngp = 0
    s_sum = 0.0
    for i in range(bins):
        if n_i[i] > 0.0:
            p_i[i] = n_i[i] * inv_n
            ngp += 1
            s_sum += s_i[i]

    contrast_sum = 0.0
    strength_sum = 0.0
    for i in range(bins):
        if n_i[i] == 0.0:
            continue
        pi = p_i[i]
        for j in range(bins):
            if n_i[j] == 0.0:
                continue
            pj = p_i[j]
            d = float(i - j)
            d2 = d * d
            contrast_sum += pi * pj * d2
            strength_sum += (pi + pj) * d2

    contrast = 0.0
    if ngp > 1:
        contrast = (contrast_sum / (ngp * (ngp - 1))) * (s_sum * inv_n)

    strength = strength_sum / s_sum if s_sum > 0.0 else 0.0
    return contrast, strength


@njit(parallel=True)
def compute_window_features_3d(
    padded_img: np.ndarray,
    padded_mask: np.ndarray,
    padded_binned: np.ndarray,
    padded_ngtdm_diff: np.ndarray,
    padded_ngtdm_valid: np.ndarray,
    roi_coords: np.ndarray,
    out_shape: tuple[int, int, int],
    window_shape: tuple[int, int, int],
    bins: int,
    n_dirs: int,
    feature_slots: np.ndarray,
    need_fo: bool,
    need_fo_vals: bool,
    need_fo_entropy: bool,
    need_glcm: bool,
    need_glrlm: bool,
    need_glszm: bool,
    need_ngtdm: bool,
) -> np.ndarray:
    """Computes selected moving-window radiomic features in parallel over ROI voxels."""
    wz, wy, wx = window_shape
    n_features = feature_slots.shape[0]
    feature_maps = np.zeros(
        (out_shape[0], out_shape[1], out_shape[2], n_features), dtype=np.float32
    )

    n_roi = roi_coords.shape[0]
    for idx in prange(n_roi):
        z0 = roi_coords[idx, 0]
        y0 = roi_coords[idx, 1]
        x0 = roi_coords[idx, 2]

        vals = np.zeros(19, dtype=np.float64)

        if need_fo:
            ent, mad, med = _compute_firstorder_patch(
                padded_img,
                padded_mask,
                padded_binned,
                z0,
                y0,
                x0,
                wz,
                wy,
                wx,
                bins,
                need_fo_vals,
                need_fo_entropy,
            )
            vals[0] = ent
            vals[1] = mad
            vals[2] = med

        if need_glcm:
            (
                diff_avg,
                diff_ent,
                diff_var,
                imc1,
                imc2,
                inv_var,
                joint_energy,
                joint_ent,
                sum_ent,
            ) = _compute_glcm_patch(
                padded_binned, z0, y0, x0, wz, wy, wx, bins, n_dirs
            )
            vals[3] = diff_avg
            vals[4] = diff_ent
            vals[5] = diff_var
            vals[6] = imc1
            vals[7] = imc2
            vals[8] = inv_var
            vals[9] = joint_energy
            vals[10] = joint_ent
            vals[11] = sum_ent

        if need_glrlm:
            lre, run_ent, run_var = _compute_glrlm_patch(
                padded_binned, z0, y0, x0, wz, wy, wx, bins, n_dirs
            )
            vals[12] = lre
            vals[13] = run_ent
            vals[14] = run_var

        if need_glszm:
            sznun, sahgle = _compute_glszm_patch(
                padded_binned, z0, y0, x0, wz, wy, wx
            )
            vals[15] = sznun
            vals[16] = sahgle

        if need_ngtdm:
            contrast, strength = _compute_ngtdm_patch(
                padded_binned,
                padded_ngtdm_diff,
                padded_ngtdm_valid,
                z0,
                y0,
                x0,
                wz,
                wy,
                wx,
                bins,
            )
            vals[17] = contrast
            vals[18] = strength

        for k in range(n_features):
            feature_maps[z0, y0, x0, k] = np.float32(vals[feature_slots[k]])

    return feature_maps