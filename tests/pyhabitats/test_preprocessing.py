import numpy as np
import pytest

from pyhabitats.preprocessing import ImageProcessor


@pytest.fixture
def processor() -> ImageProcessor:
    return ImageProcessor()

@pytest.fixture
def image_fixture():
    return np.array(
        [
            [0, 2, 2, 4],
            [0, 6, 8, 8],
            [2, 8, 8, 4],
            [0, 2, 0, 0],
        ],
        dtype=np.float32,
    )

@pytest.fixture
def multi_feature_image_fixture():
    return np.array(
        [
            [[0, 0], [2, -2], [2, -2], [4, -4]],
            [[0, 0], [6, -6], [8, -8], [8, -8]],
            [[2, -2], [8, -8], [8, -8], [4, -4]],
            [[0, 0], [2, -2], [0, 0], [0, 0]],
        ],
        dtype=np.float32,
    )

@pytest.fixture
def mask_fixture():
    return np.array(
        [
            [0, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [0, 1, 1, 0],
        ],
        dtype=np.float32,
    )

@pytest.fixture
def roi_fixture():
    return np.array([2, 2, 0, 6, 8, 8, 2, 8, 8, 4, 2, 0], dtype=np.float32)

def test_standardize_works(processor, image_fixture, mask_fixture, roi_fixture):
    mean = np.mean(roi_fixture)
    std = np.std(roi_fixture)

    expected = (image_fixture - mean) / std
    expected[0, 0] = 0
    expected[0, 3] = 4
    expected[3, 0] = 0
    expected[3, 3] = 0

    result = processor.standardize(image_fixture, mask_fixture)
    assert np.max(np.abs(result - expected)) < 0.0001

def test_normalize_works(processor, image_fixture, mask_fixture, roi_fixture):
    scaled_roi = roi_fixture / 8.0
    expected = image_fixture.copy()
    expected[mask_fixture == 1] = scaled_roi

    result = processor.normalize(image_fixture, mask_fixture)
    assert np.array_equal(result, expected)

def test_discretize_works(processor, image_fixture, mask_fixture, roi_fixture):
    binned_roi = roi_fixture.copy()
    binned_roi[roi_fixture < 3] = 0
    binned_roi[roi_fixture > 3] = 1

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = binned_roi

    result = processor.discretize(image_fixture, mask_fixture, bins=2)
    assert np.array_equal(result, expected)

def test_clip_works_with_absolute_range(processor, image_fixture, mask_fixture, roi_fixture):
    clipped_roi = roi_fixture.copy()
    clipped_roi[roi_fixture > 6] = 6
    clipped_roi[roi_fixture < 2] = 2

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = clipped_roi

    result = processor.clip(image_fixture, mask_fixture, clip_range=(2, 6), mode="value")
    assert np.array_equal(result, expected)

def test_clip_works_with_quantile_range(processor, image_fixture, mask_fixture, roi_fixture):
    clipped_roi = roi_fixture.copy()
    a_max = np.quantile(roi_fixture, 0.9)
    a_min = np.quantile(roi_fixture, 0.1)

    clipped_roi[roi_fixture >= a_max] = a_max
    clipped_roi[roi_fixture <= a_min] = a_min

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = clipped_roi

    result = processor.clip(image_fixture, mask_fixture, clip_range=(0.1, 0.9), mode="quantile")
    assert np.array_equal(result, expected)

def test_processes_feature_specified_with_index(
    processor, multi_feature_image_fixture, mask_fixture, roi_fixture
):
    scaled_roi = roi_fixture / 8.0
    expected = multi_feature_image_fixture.copy()
    expected[mask_fixture == 1, 0] = scaled_roi

    result = processor.normalize(multi_feature_image_fixture, mask_fixture, index=0)
    assert np.array_equal(result, expected)

def test_processes_features_independently(
    processor, multi_feature_image_fixture, mask_fixture, roi_fixture
):
    normalized_roi = roi_fixture / 8.0
    expected = multi_feature_image_fixture.copy()
    expected[mask_fixture == 1, 0] = normalized_roi
    expected[mask_fixture == 1, 1] = 1 - normalized_roi

    result = processor.normalize(multi_feature_image_fixture, mask_fixture, index=[0, 1])
    assert np.array_equal(result, expected)

def test_clip_to_mask_works(processor, image_fixture, mask_fixture):
    expected = image_fixture.copy()
    expected[mask_fixture != 1] = 0

    result = processor.clip_to_mask(image_fixture, mask_fixture)
    assert np.array_equal(result, expected)

def test_processes_more_than_two_features(processor, image_fixture, mask_fixture):
    image_4ch = np.stack([image_fixture] * 4, axis=-1)
    result = processor.normalize(image_4ch, mask_fixture)

    for ch in range(4):
        assert np.isclose(result[mask_fixture == 1, ch].max(), 1.0)
        assert np.isclose(result[mask_fixture == 1, ch].min(), 0.0)

def test_empty_index_returns_unchanged_copy(processor, multi_feature_image_fixture, mask_fixture):
    result = processor.normalize(multi_feature_image_fixture, mask_fixture, index=[])
    assert np.array_equal(result, multi_feature_image_fixture)

def test_empty_mask_raises_value_error(processor, image_fixture):
    empty_mask = np.zeros_like(image_fixture)
    with pytest.raises(ValueError, match="ROI"):
        processor.standardize(image_fixture, empty_mask)

def test_non_binary_mask_raises_value_error(processor, image_fixture, mask_fixture):
    non_binary_mask = mask_fixture.copy()
    non_binary_mask[0, 0] = 2

    with pytest.raises(ValueError, match="Mask must not contain values other than 0 and 1"):
        processor.standardize(image_fixture, non_binary_mask)

@pytest.mark.parametrize("bad_index", [-1, 2, [0, 0], [0, 5], True])
def test_invalid_index_raises(processor, multi_feature_image_fixture, mask_fixture, bad_index):
    with pytest.raises((ValueError, TypeError)):
        processor.normalize(multi_feature_image_fixture, mask_fixture, index=bad_index)

@pytest.mark.parametrize(
    "clip_range,mode",
    [
        ((5, 2), "value"),
        ((0.0, 1.5), "quantile"),
        ((-0.1, 0.9), "quantile"),
        ((0, 1), "invalid_mode"),
    ],
)
def test_clip_invalid_arguments_raise(processor, image_fixture, mask_fixture, clip_range, mode):
    with pytest.raises(ValueError):
        processor.clip(image_fixture, mask_fixture, clip_range=clip_range, mode=mode)


def test_discretize_invalid_bins_raises(processor, image_fixture, mask_fixture):
    with pytest.raises(ValueError):
        processor.discretize(image_fixture, mask_fixture, bins=1)


def test_reduce_dimensions_returns_expected_shape_dtype_and_zero_background(processor, mask_fixture):
    rng = np.random.default_rng(42)
    image_5ch = rng.normal(size=(*mask_fixture.shape, 5)).astype(np.float32)

    result = processor.reduce_dimensions(image_5ch, mask_fixture, n_components=2, random_state=42)

    assert result.shape == (*mask_fixture.shape, 2)
    assert result.dtype == np.float32
    assert np.all(result[mask_fixture == 0] == 0.0)
    assert processor.explained_variance_ratio is not None
    assert len(processor.explained_variance_ratio) == 2
    assert np.sum(processor.explained_variance_ratio) <= 1.0 + 1e-6


def test_reduce_dimensions_accepts_float_variance_threshold(processor, mask_fixture):
    rng = np.random.default_rng(42)
    image_5ch = rng.normal(size=(*mask_fixture.shape, 5)).astype(np.float32)

    result = processor.reduce_dimensions(image_5ch, mask_fixture, n_components=0.95, random_state=42)

    assert result.shape[: mask_fixture.ndim] == mask_fixture.shape
    assert result.shape[-1] >= 1
    assert processor.explained_variance_ratio is not None
    assert np.sum(processor.explained_variance_ratio) >= 0.95


def test_reduce_dimensions_works_on_single_channel_image(processor, image_fixture, mask_fixture):
    result = processor.reduce_dimensions(image_fixture, mask_fixture, n_components=1, random_state=42)

    assert result.shape == (*mask_fixture.shape, 1)
    assert np.all(result[mask_fixture == 0] == 0.0)

@pytest.mark.parametrize(
    "bad_n_components,expected_exc",
    [
        (True, TypeError),
        ("2", TypeError),
        (0, ValueError),
        (10, ValueError),
        (0.0, ValueError),
        (1.0, ValueError),
        (1.5, ValueError),
    ],
)
def test_reduce_dimensions_raises_for_invalid_n_components(
    processor, multi_feature_image_fixture, mask_fixture, bad_n_components, expected_exc
):
    with pytest.raises(expected_exc):
        processor.reduce_dimensions(
            multi_feature_image_fixture, mask_fixture, n_components=bad_n_components
        )

def test_reduce_dimensions_raises_for_invalid_inputs(processor, image_fixture, mask_fixture):
    with pytest.raises(TypeError, match="numpy arrays"):
        processor.reduce_dimensions([1, 2, 3], mask_fixture)

    non_binary_mask = mask_fixture.copy()
    non_binary_mask[0, 0] = 2
    with pytest.raises(ValueError, match="values other than 0 and 1"):
        processor.reduce_dimensions(image_fixture, non_binary_mask)

    with pytest.raises(ValueError, match="ROI"):
        processor.reduce_dimensions(image_fixture, np.zeros_like(mask_fixture))

    with pytest.raises(ValueError, match="does not match mask shape"):
        processor.reduce_dimensions(image_fixture, np.ones((2, 2), dtype=np.uint8))

    with pytest.raises(ValueError, match="same dimensions as mask or one more"):
        processor.reduce_dimensions(image_fixture[..., None, None], mask_fixture)
