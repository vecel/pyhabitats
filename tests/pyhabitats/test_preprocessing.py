import numpy as np
import pytest

from pyhabitats.preprocessing import ImageProcessor


@pytest.fixture
def processor() -> ImageProcessor:
    return ImageProcessor()

@pytest.fixture
def image_fixture():
    return np.array([
        [0, 2, 2, 4],
        [0, 6, 8, 8],
        [2, 8, 8, 4],
        [0, 2, 0, 0],
    ], dtype=np.float32)

@pytest.fixture
def multi_feature_image_fixture():
    return np.array([
        [[0, 0], [2, -2], [2, -2], [4, -4]],
        [[0, 0], [6, -6], [8, -8], [8, -8]],
        [[2, -2], [8, -8], [8, -8], [4, -4]],
        [[0, 0], [2, -2], [0, 0], [0, 0]],
    ], dtype=np.float32)

@pytest.fixture
def mask_fixture():
    return np.array([
        [0, 1, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 0],
    ], dtype=np.float32)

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
    diff = result - expected

    assert np.max(np.abs(diff)) < 0.0001

def test_normalize_works(processor, image_fixture, mask_fixture, roi_fixture):
    scaled_roi = roi_fixture / 8.
    expected = image_fixture.copy()
    expected[mask_fixture == 1] = scaled_roi

    result = processor.normalize(image_fixture, mask_fixture)

    assert np.array_equal(result, expected)

def test_discretize_works(processor, image_fixture, mask_fixture, roi_fixture):
    binned_roi = roi_fixture
    binned_roi[roi_fixture < 3] = 0
    binned_roi[roi_fixture > 3] = 1

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = binned_roi

    result = processor.discretize(image_fixture, mask_fixture, bins=2)

    assert np.array_equal(result, expected)

def test_clip_works_with_absolute_range(processor, image_fixture, mask_fixture, roi_fixture):
    clipped_roi = roi_fixture
    clipped_roi[roi_fixture > 6] = 6
    clipped_roi[roi_fixture < 2] = 2

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = clipped_roi

    result = processor.clip(image_fixture, mask_fixture, clip_range=(2, 6), mode="value")

    assert np.array_equal(result, expected)

def test_clip_works_with_quantile_range(processor, image_fixture, mask_fixture, roi_fixture):
    clipped_roi = roi_fixture

    a_max = np.quantile(roi_fixture, 0.9)
    a_min = np.quantile(roi_fixture, 0.1)

    clipped_roi[roi_fixture >= a_max] = a_max
    clipped_roi[roi_fixture <= a_min] = a_min

    expected = image_fixture.copy()
    expected[mask_fixture == 1] = clipped_roi

    result = processor.clip(image_fixture, mask_fixture, clip_range=(0.1, 0.9), mode="quantile")

    assert np.array_equal(result, expected)

def test_processes_feature_specified_with_index(
    processor, 
    multi_feature_image_fixture, 
    mask_fixture, 
    roi_fixture
):
    scaled_roi = roi_fixture / 8.
    expected = multi_feature_image_fixture.copy()

    expected[mask_fixture == 1, 0] = scaled_roi
    
    result = processor.normalize(multi_feature_image_fixture, mask_fixture, index=0)

    assert np.array_equal(result, expected)

def test_processes_features_independently(
    processor, 
    multi_feature_image_fixture, 
    mask_fixture, 
    roi_fixture
):
    normalized_roi = roi_fixture / 8.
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

@pytest.fixture
def constant_3d_data() -> tuple[np.ndarray, np.ndarray]:
    image = np.zeros((7, 7, 7), dtype=np.float32)
    mask = np.zeros((7, 7, 7), dtype=np.uint8)
    image[1:6, 1:6, 1:6] = 10.0
    mask[1:6, 1:6, 1:6] = 1
    return image, mask

@pytest.fixture
def checkerboard_3d_data() -> tuple[np.ndarray, np.ndarray]:
    coords = np.indices((7, 7, 7))
    image = ((coords[0] + coords[1] + coords[2]) % 2).astype(np.float32) * 100.0
    mask = np.zeros((7, 7, 7), dtype=np.uint8)
    mask[1:6, 1:6, 1:6] = 1
    return image, mask

def test_moving_window_returns_expected_shape_and_dtype(processor, constant_3d_data):
    image, mask = constant_3d_data
    features = ["firstorder_entropy", *sorted(processor.NGTDM_FEATURES)]
    result = processor.moving_window(image, mask, features=features, window_size=3)
    assert result.shape == (*mask.shape, 7)
    assert result.dtype == np.float32
    assert np.allclose(result[..., 0], image)

@pytest.mark.parametrize("window_size", [3, 5, (3, 3, 3), (5, 5, 5)])
def test_moving_window_accepts_int_and_tuple_window_sizes(processor, constant_3d_data, window_size):
    image, mask = constant_3d_data
    result = processor.moving_window(image, mask, features=["firstorder_mean"], window_size=window_size)
    assert result.shape == (*mask.shape, 2)

def test_moving_window_preserves_zero_background(processor, checkerboard_3d_data):
    image, mask = checkerboard_3d_data
    result = processor.moving_window(image, mask, features=["firstorder_entropy"], window_size=3)
    assert np.all(result[mask == 0, 1:] == 0.0)

def test_moving_window_computes_expected_values_for_constant_roi(processor, constant_3d_data):
    image, mask = constant_3d_data
    features = [
        "firstorder_mean", "firstorder_variance", "firstorder_median", "firstorder_mad",
        "firstorder_entropy", "firstorder_uniformity", "ngtdm_coarseness",
        "ngtdm_contrast", "ngtdm_busyness", "ngtdm_complexity", "ngtdm_strength",
    ]
    center = processor.moving_window(image, mask, features=features, window_size=3)[3, 3, 3]
    expected = [10.0, 10.0, 0.0, 10.0, 0.0, 0.0, 1.0, 1e6, 0.0, 0.0, 0.0, 0.0]
    assert np.allclose(center, expected)


def test_moving_window_separates_constant_and_textured_regions(
    processor, constant_3d_data, checkerboard_3d_data
):
    features = ["firstorder_entropy", "ngtdm_coarseness", "ngtdm_contrast", "ngtdm_complexity"]
    const_center = processor.moving_window(*constant_3d_data, features=features, window_size=3)[3, 3, 3, 1:]
    tex_center = processor.moving_window(*checkerboard_3d_data, features=features, window_size=3)[3, 3, 3, 1:]
    
    assert tex_center[0] > const_center[0] 
    assert tex_center[1] < const_center[1] 
    assert tex_center[2] > const_center[2] 
    assert tex_center[3] > const_center[3] 

@pytest.mark.parametrize(
    "bad_window,expected_match",
    [
        (0, "positive odd integers"),
        (-3, "positive odd integers"),
        (2, "positive odd integers"),
        (4, "positive odd integers"),
        (True, "window_size must be an int or a tuple"),
        ((3, 3), "window_size must be an int or a tuple"),
        ((3, 4, 3), "positive odd integers"),
    ],
)
def test_moving_window_raises_error_for_invalid_window_size(processor, constant_3d_data, bad_window, expected_match):
    with pytest.raises(ValueError, match=expected_match):
        processor.moving_window(*constant_3d_data, features=["firstorder_mean"], window_size=bad_window)

def test_moving_window_raises_error_for_invalid_inputs(processor, constant_3d_data):
    image, _ = constant_3d_data
    with pytest.raises(ValueError, match="features list cannot be empty"):
        processor.moving_window(*constant_3d_data, features=[])
    with pytest.raises(ValueError, match="Unsupported features"):
        processor.moving_window(*constant_3d_data, features=["unknown_feature"])
    with pytest.raises(ValueError, match="Mask does not contain any ROI pixels"):
        processor.moving_window(image, np.zeros_like(image, dtype=np.uint8), features=["firstorder_mean"])
    with pytest.raises(ValueError, match="does not match mask shape"):
        processor.moving_window(image, np.ones((5, 5, 5), dtype=np.uint8), features=["firstorder_mean"])

def test_moving_window_computes_multichannel_features_independently(
    processor, constant_3d_data, checkerboard_3d_data
):
    const_img, mask = constant_3d_data
    tex_img, _ = checkerboard_3d_data
    multi_img = np.stack([const_img, tex_img], axis=-1)

    features = ["firstorder_entropy", "ngtdm_coarseness"]
    result = processor.moving_window(multi_img, mask, features=features, window_size=3)

    assert result.shape == (*mask.shape, 6)

    single_const = processor.moving_window(const_img, mask, features=features, window_size=3)
    single_tex = processor.moving_window(tex_img, mask, features=features, window_size=3)

    assert np.allclose(result[..., :2], multi_img)
    assert np.allclose(result[..., 2:4], single_const[..., 1:])
    assert np.allclose(result[..., 4:], single_tex[..., 1:])


def test_moving_window_processes_selected_channels_with_index(
    processor, constant_3d_data, checkerboard_3d_data
):
    const_img, mask = constant_3d_data
    tex_img, _ = checkerboard_3d_data
    multi_img = np.stack([const_img, tex_img, const_img], axis=-1)

    features = ["firstorder_mean", "firstorder_entropy"]

    res_single_idx = processor.moving_window(multi_img, mask, features=features, window_size=3, index=1)
    assert res_single_idx.shape == (*mask.shape, 5)
    assert np.allclose(res_single_idx[..., :3], multi_img)
    assert np.allclose(
        res_single_idx[..., 3:],
        processor.moving_window(tex_img, mask, features=features, window_size=3)[..., 1:],
    )

    res_list_idx = processor.moving_window(multi_img, mask, features=features, window_size=3, index=[0, 2])
    assert res_list_idx.shape == (*mask.shape, 7)
    assert np.allclose(res_list_idx[..., :3], multi_img)
    assert np.allclose(res_list_idx[..., 3:5], res_list_idx[..., 5:])


@pytest.mark.parametrize(
    "bad_index,expected_exc,expected_match",
    [
        (-1, ValueError, "Indices must be in range"),
        (2, ValueError, "Indices must be in range"),
        ([], ValueError, "Index list cannot be empty"),
        ([0, 0], ValueError, "Indices must be unique"),
        ([0, 5], ValueError, "Indices must be in range"),
        (True, TypeError, "Index argument must be an int, a list or None"),
        ([True], TypeError, "All indices must be integers"),
    ],
)
def test_moving_window_raises_error_for_invalid_index(
    processor, constant_3d_data, bad_index, expected_exc, expected_match
):
    image, mask = constant_3d_data
    multi_img = np.stack([image, image], axis=-1)

    with pytest.raises(expected_exc, match=expected_match):
        processor.moving_window(multi_img, mask, features=["firstorder_mean"], window_size=3, index=bad_index)

def test_moving_window_raises_error_for_invalid_ndim(processor, constant_3d_data):
    image, mask = constant_3d_data
    image_5d = image[..., None, None]

    with pytest.raises(ValueError, match="same dimensions as mask or one more"):
        processor.moving_window(image_5d, mask, features=["firstorder_mean"], window_size=3)

def test_reduce_dimensions_returns_expected_shape_dtype_and_zero_background(processor, mask_fixture):
    rng = np.random.default_rng(42)
    image_5ch = rng.normal(size=(*mask_fixture.shape, 5)).astype(np.float32)

    result = processor.reduce_dimensions(image_5ch, mask_fixture, n_components=2, random_state=42)

    assert result.shape == (*mask_fixture.shape, 2)
    assert result.dtype == np.float32
    assert np.all(result[mask_fixture == 0] == 0.0)
    assert processor.explained_variance_ratio_ is not None
    assert len(processor.explained_variance_ratio_) == 2
    assert np.sum(processor.explained_variance_ratio_) <= 1.0 + 1e-6


def test_reduce_dimensions_accepts_float_variance_threshold(processor, mask_fixture):
    rng = np.random.default_rng(42)
    image_5ch = rng.normal(size=(*mask_fixture.shape, 5)).astype(np.float32)

    result = processor.reduce_dimensions(image_5ch, mask_fixture, n_components=0.95, random_state=42)

    assert result.shape[: mask_fixture.ndim] == mask_fixture.shape
    assert result.shape[-1] >= 1
    assert np.sum(processor.explained_variance_ratio_) >= 0.95


def test_reduce_dimensions_works_on_single_channel_image(processor, image_fixture, mask_fixture):
    result = processor.reduce_dimensions(image_fixture, mask_fixture, n_components=1, random_state=42)

    assert result.shape == (*mask_fixture.shape, 1)
    assert np.all(result[mask_fixture == 0] == 0.0)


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
