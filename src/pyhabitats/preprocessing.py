from collections.abc import Callable
from typing import Literal

import numpy as np
from scipy.ndimage import convolve
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA


class ImageProcessor:
    def __init__(self) -> None:
        self.explained_variance_ratio_: np.ndarray | None = None

    FIRSTORDER_FEATURES: frozenset[str] = frozenset(
        {
            "firstorder_mean",
            "firstorder_variance",
            "firstorder_median",
            "firstorder_mad",
            "firstorder_energy",
            "firstorder_entropy",
            "firstorder_uniformity",
        }
    )
    NGTDM_FEATURES: frozenset[str] = frozenset(
        {
            "ngtdm_coarseness",
            "ngtdm_contrast",
            "ngtdm_busyness",
            "ngtdm_complexity",
            "ngtdm_strength",
        }
    )
    SUPPORTED_WINDOW_FEATURES: frozenset[str] = FIRSTORDER_FEATURES | NGTDM_FEATURES

    def clip_to_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.astype(np.float32)
        result[mask != 1] = 0
        return result

    def clip(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        clip_range: tuple[float, float] = (0.0, 1.0),
        mode: Literal["value", "quantile"] = "value",
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        if mode not in ("value", "quantile"):
            raise ValueError(f"Mode must be 'value' or 'quantile', got '{mode}'.")

        self._validate_range(clip_range, name="clip_range")

        if mode == "quantile" and not (0.0 <= clip_range[0] < clip_range[1] <= 1.0):
            raise ValueError(
                f"Quantile clip_range must be within [0.0, 1.0], got {clip_range}."
            )

        return self._apply_processing(
            image,
            mask,
            index,
            lambda feature: self._clipped_feature(feature, clip_range, mode),
        )

    def standardize(
        self, image: np.ndarray, mask: np.ndarray, index: int | list[int] | None = None
    ) -> np.ndarray:
        return self._apply_processing(
            image, mask, index, lambda feature: self._standardized_feature(feature)
        )

    def discretize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bins: int,
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
            raise ValueError(f"Bins must be an integer >= 2, got {bins}.")

        return self._apply_processing(
            image, mask, index, lambda feature: self._binned_feature(feature, bins)
        )

    def normalize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        feature_range: tuple[float, float] = (0.0, 1.0),
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        self._validate_range(feature_range, name="feature_range")

        return self._apply_processing(
            image,
            mask,
            index,
            lambda feature: self._normalized_feature(feature, feature_range),
        )

    def moving_window(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        features: list[str],
        window_size: int | tuple[int, ...] = 3,
        bins: int = 32,
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        if not isinstance(image, np.ndarray) or not isinstance(mask, np.ndarray):
            raise TypeError("Image and mask must be numpy arrays.")

        if not mask.ndim <= image.ndim <= mask.ndim + 1:
            raise ValueError(
                f"Image must have either same dimensions as mask or one more, "
                f"got image.ndim={image.ndim}, mask.ndim={mask.ndim}."
            )

        if image.shape[: mask.ndim] != mask.shape:
            raise ValueError(
                f"Image shape {image.shape} does not match mask shape {mask.shape}."
            )

        if isinstance(window_size, int) and not isinstance(window_size, bool):
            window_shape = (window_size,) * mask.ndim
        elif isinstance(window_size, tuple) and len(window_size) == mask.ndim:
            window_shape = window_size
        else:
            raise ValueError(
                f"window_size must be an int or a tuple of length {mask.ndim}, got {window_size}."
            )

        if any(
            not isinstance(w, int) or isinstance(w, bool) or w < 1 or w % 2 == 0
            for w in window_shape
        ):
            raise ValueError(
                f"All window_size dimensions must be positive odd integers, got {window_shape}."
            )

        if features is None:
            features = ["firstorder_entropy", *sorted(self.NGTDM_FEATURES)]
        if not features:
            raise ValueError("features list cannot be empty.")
        invalid = [f for f in features if f not in self.SUPPORTED_WINDOW_FEATURES]
        if invalid:
            raise ValueError(
                f"Unsupported features: {invalid}. "
                f"Supported: {sorted(self.SUPPORTED_WINDOW_FEATURES)}."
            )

        if not np.any(mask == 1):
            raise ValueError("Mask does not contain any ROI pixels (mask == 1).")

        is_single_channel = image.ndim == mask.ndim
        n_channels = 1 if is_single_channel else image.shape[-1]

        if isinstance(index, bool) or not (
            isinstance(index, (int, list)) or index is None
        ):
            raise TypeError(
                f"Index argument must be an int, a list or None, got {type(index)}."
            )

        if index is None:
            channels = list(range(n_channels))
        else:
            channels = [index] if isinstance(index, int) else index
            if len(channels) == 0:
                raise ValueError("Index list cannot be empty.")
            if not all(
                isinstance(i, int) and not isinstance(i, bool) for i in channels
            ):
                raise TypeError("All indices must be integers.")
            if len(set(channels)) != len(channels):
                raise ValueError(f"Indices must be unique. Got: {channels}.")
            if min(channels) < 0 or max(channels) >= n_channels:
                raise ValueError(
                    f"Indices must be in range [0, {n_channels - 1}]. Got: {channels}."
                )

        orig = image[..., np.newaxis] if is_single_channel else image
        orig = orig.astype(np.float32, copy=False)

        if is_single_channel:
            maps = [
                self._moving_window_single_channel(
                    image, mask, window_shape, features, bins
                )
            ]
        else:
            maps = [
                self._moving_window_single_channel(
                    image[..., ch], mask, window_shape, features, bins
                )
                for ch in channels
            ]
        return np.concatenate([orig, *maps], axis=-1)

    def _moving_window_single_channel(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        window_shape: tuple[int, ...],
        features: list[str],
        bins: int,
    ) -> np.ndarray:

        roi_coords = np.argwhere(mask == 1)
        radii = tuple(w // 2 for w in window_shape)
        pad_width = tuple((r, r) for r in radii)

        padded_img = np.pad(
            image.astype(np.float32),
            pad_width=pad_width,
            mode="constant",
            constant_values=0,
        )
        padded_mask = np.pad(
            mask == 1, pad_width=pad_width, mode="constant", constant_values=False
        )

        needs_bins = any(
            f in {"firstorder_entropy", "firstorder_uniformity"}
            or f in self.NGTDM_FEATURES
            for f in features
        )
        needs_ngtdm = any(f in self.NGTDM_FEATURES for f in features)

        padded_binned = None
        padded_ngtdm_diff = None
        padded_ngtdm_valid = None

        if needs_bins:
            binned_img = self.discretize(image, mask, bins=bins)
            binned_1based = np.zeros_like(binned_img, dtype=np.int32)
            binned_1based[mask == 1] = binned_img[mask == 1].astype(np.int32) + 1
            padded_binned = np.pad(
                binned_1based, pad_width=pad_width, mode="constant", constant_values=0
            )

            if needs_ngtdm:
                diff_map, valid_ngtdm = self._precompute_ngtdm_diff(binned_1based, mask)
                padded_ngtdm_diff = np.pad(
                    diff_map, pad_width=pad_width, mode="constant", constant_values=0.0
                )
                padded_ngtdm_valid = np.pad(
                    valid_ngtdm,
                    pad_width=pad_width,
                    mode="constant",
                    constant_values=False,
                )

        feature_maps = np.zeros((*mask.shape, len(features)), dtype=np.float32)

        for coord in roi_coords:
            slices = tuple(slice(c, c + w) for c, w in zip(coord, window_shape))
            patch_mask = padded_mask[slices]
            valid_voxels = padded_img[slices][patch_mask]
            valid_bins = (
                padded_binned[slices][patch_mask] if padded_binned is not None else None
            )

            computed: dict[str, float] = {}
            if any(f in self.FIRSTORDER_FEATURES for f in features):
                computed.update(
                    self._compute_firstorder_features(
                        valid_voxels, valid_bins, features
                    )
                )
            if needs_ngtdm:
                ngtdm_mask = padded_ngtdm_valid[slices]
                computed.update(
                    self._compute_ngtdm_features(
                        padded_binned[slices][ngtdm_mask],
                        padded_ngtdm_diff[slices][ngtdm_mask],
                    )
                )

            feature_maps[tuple(coord)] = [computed[f] for f in features]

        return feature_maps

    def _validate_range(self, value_range: tuple[float, float], name: str) -> None:
        if not isinstance(value_range, tuple) or len(value_range) != 2:
            raise TypeError(f"'{name}' must be a 2-element tuple, got {value_range}.")

        low, high = value_range
        if (
            not isinstance(low, (int, float))
            or isinstance(low, bool)
            or not isinstance(high, (int, float))
            or isinstance(high, bool)
        ):
            raise TypeError(
                f"Elements of '{name}' must be int or float, got ({type(low)}, {type(high)})."
            )

        if low >= high:
            raise ValueError(
                f"Invalid '{name}' ({low}, {high}): start must be less than end."
            )

    def _apply_processing(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        index: int | list[int] | None,
        method: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Image argument must be a numpy array, got {type(image)}.")

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"Mask argument must be a numpy array, got {type(mask)}.")

        if not (isinstance(index, (int, list)) or index is None):
            raise TypeError(
                f"Index argument must be an int, a list or None, got {type(index)}."
            )

        if not np.isin(mask, [0, 1]).all():
            unique = np.unique(mask)
            raise ValueError(
                f"Mask must not contain values other than 0 and 1. Found values {unique}."
            )

        if not mask.ndim <= image.ndim <= mask.ndim + 1:
            raise ValueError(
                f"Image must have either same dimensions as mask or one more"
                f", got image.ndim={image.ndim}, mask.ndim={mask.ndim}."
            )

        if image.shape[: mask.ndim] != mask.shape:
            raise ValueError(
                f"Image shape {image.shape} does not match mask shape {mask.shape}."
            )

        result = image.astype(np.float32)
        roi = result[mask == 1]

        if roi.size == 0:
            raise ValueError("Mask does not contain any ROI pixels (mask == 1).")

        is_single_feature = roi.ndim == 1
        n_features = 1 if is_single_feature else roi.shape[1]

        if isinstance(index, int):
            index = [index]

        if index is None:
            index = list(range(n_features))
        elif len(index) == 0:
            return result
        else:
            if not all(isinstance(i, int) and not isinstance(i, bool) for i in index):
                raise TypeError("All indices must be integers.")
            if len(set(index)) != len(index):
                raise ValueError(f"Indices must be unique. Got: {index}.")
            if min(index) < 0 or max(index) >= n_features:
                raise ValueError(
                    f"Indices must be in range [0, {n_features - 1}]. Got: {index}."
                )

        if is_single_feature:
            roi = roi.reshape(-1, 1)

        roi[:, index] = method(roi[:, index])

        if is_single_feature:
            roi = roi.flatten()

        result[mask == 1] = roi

        return result

    def _standardized_feature(self, feature: np.ndarray) -> np.ndarray:
        scaler = StandardScaler()
        return scaler.fit_transform(feature)

    def _normalized_feature(
        self, feature: np.ndarray, feature_range: tuple[float, float]
    ) -> np.ndarray:
        scaler = MinMaxScaler(feature_range=feature_range)
        return scaler.fit_transform(feature)

    def _binned_feature(self, feature: np.ndarray, bins: int) -> np.ndarray:
        discretizer = KBinsDiscretizer(
            n_bins=bins, encode="ordinal", strategy="uniform", dtype=np.float32
        )
        return discretizer.fit_transform(feature)

    def _clipped_feature(
        self,
        feature: np.ndarray,
        clip_range: tuple[float, float],
        mode: Literal["value", "quantile"],
    ) -> np.ndarray:
        if mode == "value":
            return np.clip(feature, a_min=clip_range[0], a_max=clip_range[1])

        result = feature.copy()
        for col in range(result.shape[1]):
            a_min = np.quantile(result[:, col], clip_range[0])
            a_max = np.quantile(result[:, col], clip_range[1])
            result[:, col] = np.clip(result[:, col], a_min=a_min, a_max=a_max)
        return result

    def _precompute_ngtdm_diff(
        self, binned_1based: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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

    def _compute_firstorder_features(
        self,
        values: np.ndarray,
        binned_values: np.ndarray | None,
        features: list[str],
    ) -> dict[str, float]:
        res: dict[str, float] = {}
        mean_val = (
            float(np.mean(values))
            if any(
                f in features
                for f in ("firstorder_mean", "firstorder_variance", "firstorder_mad")
            )
            else 0.0
        )

        if "firstorder_mean" in features:
            res["firstorder_mean"] = mean_val
        if "firstorder_variance" in features:
            res["firstorder_variance"] = float(np.mean((values - mean_val) ** 2))
        if "firstorder_median" in features:
            res["firstorder_median"] = float(np.median(values))
        if "firstorder_mad" in features:
            res["firstorder_mad"] = float(np.mean(np.abs(values - mean_val)))
        if "firstorder_energy" in features:
            res["firstorder_energy"] = float(np.sum(values**2))

        if binned_values is not None and any(
            f in features for f in ("firstorder_entropy", "firstorder_uniformity")
        ):
            _, counts = np.unique(binned_values, return_counts=True)
            probs = counts / counts.sum()
            if "firstorder_entropy" in features:
                res["firstorder_entropy"] = float(-np.sum(probs * np.log2(probs)))
            if "firstorder_uniformity" in features:
                res["firstorder_uniformity"] = float(np.sum(probs**2))

        return res

    def _compute_ngtdm_features(
        self, levels: np.ndarray, diffs: np.ndarray
    ) -> dict[str, float]:
        n_voxels = levels.size
        if n_voxels == 0:
            return {
                "ngtdm_coarseness": 1e6,
                "ngtdm_contrast": 0.0,
                "ngtdm_busyness": 0.0,
                "ngtdm_complexity": 0.0,
                "ngtdm_strength": 0.0,
            }

        unique_i, inv = np.unique(levels, return_inverse=True)
        n_i = np.bincount(inv).astype(np.float64)
        p_i = n_i / n_voxels
        s_i = np.bincount(inv, weights=diffs).astype(np.float64)
        ngp = unique_i.size

        i_col = unique_i[:, None].astype(np.float64)
        j_row = unique_i[None, :].astype(np.float64)
        pi_col = p_i[:, None]
        pj_row = p_i[None, :]
        si_col = s_i[:, None]
        sj_row = s_i[None, :]

        diff_ij = np.abs(i_col - j_row)
        sq_diff_ij = (i_col - j_row) ** 2

        ps_sum = float(np.sum(p_i * s_i))
        s_sum = float(np.sum(s_i))

        coarseness = 1e6 if ps_sum == 0.0 else 1.0 / ps_sum
        contrast = (
            0.0
            if ngp <= 1
            else float(
                np.sum(pi_col * pj_row * sq_diff_ij)
                / (ngp * (ngp - 1))
                * (s_sum / n_voxels)
            )
        )
        busyness_denom = float(np.sum(np.abs(i_col * pi_col - j_row * pj_row)))
        busyness = (
            0.0 if (ngp <= 1 or busyness_denom == 0.0) else ps_sum / busyness_denom
        )
        complexity = float(
            np.sum(diff_ij * (pi_col * si_col + pj_row * sj_row) / (pi_col + pj_row))
            / n_voxels
        )
        strength = (
            0.0
            if s_sum == 0.0
            else float(np.sum((pi_col + pj_row) * sq_diff_ij) / s_sum)
        )

        return {
            "ngtdm_coarseness": coarseness,
            "ngtdm_contrast": contrast,
            "ngtdm_busyness": busyness,
            "ngtdm_complexity": complexity,
            "ngtdm_strength": strength,
        }

    def reduce_dimensions(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        n_components: int | float = 3,
        random_state: int | None = None,
    ) -> np.ndarray:
        if not isinstance(image, np.ndarray) or not isinstance(mask, np.ndarray):
            raise TypeError("Image and mask must be numpy arrays.")

        if not np.isin(mask, [0, 1]).all():
            unique = np.unique(mask)
            raise ValueError(
                f"Mask must not contain values other than 0 and 1. Found values {unique}."
            )

        if not mask.ndim <= image.ndim <= mask.ndim + 1:
            raise ValueError(
                f"Image must have either same dimensions as mask or one more, "
                f"got image.ndim={image.ndim}, mask.ndim={mask.ndim}."
            )

        if image.shape[: mask.ndim] != mask.shape:
            raise ValueError(
                f"Image shape {image.shape} does not match mask shape {mask.shape}."
            )

        roi = image[mask == 1].astype(np.float64)
        if roi.size == 0:
            raise ValueError("Mask does not contain any ROI pixels (mask == 1).")

        if roi.ndim == 1:
            roi = roi.reshape(-1, 1)

        reducer = PCA(n_components=n_components, random_state=random_state)
        reduced = reducer.fit_transform(roi)
        self.explained_variance_ratio_ = reducer.explained_variance_ratio_

        result = np.zeros((*mask.shape, reduced.shape[1]), dtype=np.float32)
        result[mask == 1] = reduced.astype(np.float32)

        return result
