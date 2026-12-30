from collections.abc import Callable
from typing import Literal

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler

from .window_features import (
    ALL_WINDOW_FEATURES,
    FEATURE_TO_IDX,
    FIRSTORDER_FEATURES,
    GLCM_FEATURES,
    GLRLM_FEATURES,
    GLSZM_FEATURES,
    NGTDM_FEATURES,
    SUPPORTED_WINDOW_FEATURES,
    compute_window_features_3d,
    precompute_ngtdm_diff,
)


class ImageProcessor:
    FIRSTORDER_FEATURES: tuple[str, ...] = FIRSTORDER_FEATURES
    GLCM_FEATURES: tuple[str, ...] = GLCM_FEATURES
    GLRLM_FEATURES: tuple[str, ...] = GLRLM_FEATURES
    GLSZM_FEATURES: tuple[str, ...] = GLSZM_FEATURES
    NGTDM_FEATURES: tuple[str, ...] = NGTDM_FEATURES
    SUPPORTED_WINDOW_FEATURES: frozenset[str] = SUPPORTED_WINDOW_FEATURES

    def __init__(self) -> None:
        self.explained_variance_ratio: np.ndarray | None = None
        self.last_feature_names: list[str] = []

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
        features: list[str] | None = None,
        window_size: int | tuple[int, ...] = 3,
        bins: int = 16,
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        if not isinstance(image, np.ndarray) or not isinstance(mask, np.ndarray):
            raise TypeError("Image and mask must be numpy arrays.")

        if mask.ndim not in (2, 3):
            raise ValueError(
                f"Moving window supports 2D and 3D masks only, got mask.ndim={mask.ndim}."
            )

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

        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
            raise ValueError(f"Bins must be an integer >= 2, got {bins}.")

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
            features = list(ALL_WINDOW_FEATURES)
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

        self.last_feature_names = [f"orig_ch{i}" for i in range(n_channels)] + [
            f"ch{ch}_{feat}" for ch in channels for feat in features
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
        is_2d = mask.ndim == 2
        img_3d = image[np.newaxis, ...] if is_2d else image
        mask_3d = mask[np.newaxis, ...] if is_2d else mask
        win_3d = (1, window_shape[0], window_shape[1]) if is_2d else window_shape
        n_dirs = 4 if is_2d else 13

        feature_set = set(features)
        need_fo = not feature_set.isdisjoint(self.FIRSTORDER_FEATURES)
        need_fo_vals = not feature_set.isdisjoint(("firstorder_mad", "firstorder_median"))
        need_fo_entropy = "firstorder_entropy" in feature_set
        need_glcm = not feature_set.isdisjoint(self.GLCM_FEATURES)
        need_glrlm = not feature_set.isdisjoint(self.GLRLM_FEATURES)
        need_glszm = not feature_set.isdisjoint(self.GLSZM_FEATURES)
        need_ngtdm = not feature_set.isdisjoint(self.NGTDM_FEATURES)
        need_bins = (
            need_fo_entropy or need_glcm or need_glrlm or need_glszm or need_ngtdm
        )

        roi_coords = np.argwhere(mask_3d == 1).astype(np.int32)
        radii = tuple(w // 2 for w in win_3d)
        pad_width = tuple((r, r) for r in radii)

        padded_img = np.ascontiguousarray(
            np.pad(
                img_3d.astype(np.float32, copy=False),
                pad_width=pad_width,
                mode="constant",
                constant_values=0.0,
            )
        )
        padded_mask = np.ascontiguousarray(
            np.pad(
                mask_3d == 1,
                pad_width=pad_width,
                mode="constant",
                constant_values=False,
            )
        )

        if need_bins:
            binned_img = self.discretize(image, mask, bins=bins)
            binned_1based = np.zeros_like(binned_img, dtype=np.int32)
            binned_1based[mask == 1] = binned_img[mask == 1].astype(np.int32) + 1
            binned_3d = binned_1based[np.newaxis, ...] if is_2d else binned_1based
            padded_binned = np.ascontiguousarray(
                np.pad(
                    binned_3d,
                    pad_width=pad_width,
                    mode="constant",
                    constant_values=0,
                )
            )
        else:
            binned_1based = None
            padded_binned = np.empty((1, 1, 1), dtype=np.int32)

        if need_ngtdm and binned_1based is not None:
            diff_map, valid_ngtdm = precompute_ngtdm_diff(binned_1based, mask)
            diff_3d = diff_map[np.newaxis, ...] if is_2d else diff_map
            valid_3d = valid_ngtdm[np.newaxis, ...] if is_2d else valid_ngtdm
            padded_ngtdm_diff = np.ascontiguousarray(
                np.pad(
                    diff_3d,
                    pad_width=pad_width,
                    mode="constant",
                    constant_values=0.0,
                )
            )
            padded_ngtdm_valid = np.ascontiguousarray(
                np.pad(
                    valid_3d,
                    pad_width=pad_width,
                    mode="constant",
                    constant_values=False,
                )
            )
        else:
            padded_ngtdm_diff = np.empty((1, 1, 1), dtype=np.float32)
            padded_ngtdm_valid = np.empty((1, 1, 1), dtype=np.bool_)

        feature_slots = np.array(
            [FEATURE_TO_IDX[f] for f in features], dtype=np.int32
        )

        feature_maps_3d = compute_window_features_3d(
            padded_img=padded_img,
            padded_mask=padded_mask,
            padded_binned=padded_binned,
            padded_ngtdm_diff=padded_ngtdm_diff,
            padded_ngtdm_valid=padded_ngtdm_valid,
            roi_coords=roi_coords,
            out_shape=mask_3d.shape,
            window_shape=win_3d,
            bins=bins,
            n_dirs=n_dirs,
            feature_slots=feature_slots,
            need_fo=need_fo,
            need_fo_vals=need_fo_vals,
            need_fo_entropy=need_fo_entropy,
            need_glcm=need_glcm,
            need_glrlm=need_glrlm,
            need_glszm=need_glszm,
            need_ngtdm=need_ngtdm,
        )

        return feature_maps_3d[0] if is_2d else feature_maps_3d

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

    def reduce_dimensions(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        n_components: float = 3,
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

        max_components = min(roi.shape[0], roi.shape[1])

        if isinstance(n_components, bool) or not isinstance(
            n_components, (int, float)
        ):
            raise TypeError(
                f"n_components must be an int or float, got {type(n_components)}."
            )

        if isinstance(n_components, int):
            if not 1 <= n_components <= max_components:
                raise ValueError(
                    f"n_components must be in range [1, {max_components}], got {n_components}."
                )
        elif not 0.0 < n_components < 1.0:
            raise ValueError(
                f"Float n_components must be in (0.0, 1.0), got {n_components}."
            )

        reducer = PCA(n_components=n_components, random_state=random_state)
        reduced = reducer.fit_transform(roi)
        self.explained_variance_ratio = reducer.explained_variance_ratio_

        result = np.zeros((*mask.shape, reduced.shape[1]), dtype=np.float32)
        result[mask == 1] = reduced.astype(np.float32)

        return result
