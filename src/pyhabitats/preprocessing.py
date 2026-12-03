from collections.abc import Callable
from typing import Literal

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler


class ImageProcessor:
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

    # add moving window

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
        discretizer = KBinsDiscretizer(n_bins=bins, encode="ordinal", dtype=np.float32)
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
