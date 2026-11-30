from collections.abc import Callable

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
        index: int | list[int] | None = None,
        range: tuple[int, int] | tuple[float, float] = (0.0, 1.0),
    ) -> np.ndarray:
        if not isinstance(range, tuple):
            raise TypeError("Range must be a tuple of ints or floats.")
        if not isinstance(range[0], (int, float)):
            raise TypeError(
                f"Range start must be an int or float, got {type(range[0])}."
            )
        if not isinstance(range[1], (int, float)):
            raise TypeError(f"Range end must be an int or float, got {type(range[1])}.")
        if type(range[0]) != type(range[1]):
            raise TypeError(
                f"Range start and end must have the same type,"
                f" got ({type(range[0])}, {type(range[1])})"
            )
        if range[0] >= range[1]:
            raise ValueError(
                f"Cannot clip to invalid range ({range[0]}, {range[1]}). "
                f"Range start must be less than end."
            )

        return self._apply_processing(
            image, mask, index, lambda feature: self._clipped_feature(feature, range)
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
        return self._apply_processing(
            image, mask, index, lambda feature: self._binned_feature(feature, bins)
        )

    def normalize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        range: tuple[int, int] = (0, 1),
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        if range[0] >= range[1]:
            raise ValueError(
                f"Cannot normalize to invalid range ({range[0]}, {range[1]}). "
                f"Range start must be less than end."
            )

        return self._apply_processing(
            image, mask, index, lambda feature: self._normalized_feature(feature, range)
        )

    # add moving window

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
            raise TypeError(f"Mask argument must be a numpy array, got {type(image)}.")

        if not (isinstance(index, (int, list)) or index is None):
            raise TypeError(
                f"Index argument must be an int, a list or None, got {type(image)}."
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

        is_single_feature = roi.ndim == 1

        if isinstance(index, int):
            index = [index]

        if index:
            if len(np.unique(index)) != len(index):
                raise ValueError(f"Indicies must be unique. Got: {index}.")
            if np.min(index) < 0:
                raise ValueError(
                    f"Found index: {np.min(index)}. Indicies must be "
                    f"from range (0, {roi.ndim - 1}) (inclusive)."
                )
            if np.max(index) >= roi.ndim:
                raise ValueError(
                    f"Found index: {np.max(index)}. Indicies must be "
                    f"from range (0, {roi.ndim - 1}) (inclusive)."
                )

        if index is None:
            index = range(roi.ndim)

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
        self, feature: np.ndarray, range: tuple[int, int]
    ) -> np.ndarray:
        scaler = MinMaxScaler(feature_range=range)
        return scaler.fit_transform(feature)

    def _binned_feature(self, feature: np.ndarray, bins: int) -> np.ndarray:
        discretizer = KBinsDiscretizer(n_bins=bins, encode="ordinal", dtype=np.float32)
        return discretizer.fit_transform(feature)

    def _clipped_feature(
        self, feature: np.ndarray, clip: tuple[int, int] | tuple[float, float]
    ) -> np.ndarray:
        if isinstance(clip[0], int):
            feature = np.clip(feature, a_min=clip[0], a_max=clip[1])

        if isinstance(clip[1], float):
            n_cols = feature.shape[1]
            for col in range(n_cols):
                a_min = np.quantile(feature[:, col], clip[0])
                a_max = np.quantile(feature[:, col], clip[1])
                feature[:, col] = np.clip(feature[:, col], a_min=a_min, a_max=a_max)

        return feature
