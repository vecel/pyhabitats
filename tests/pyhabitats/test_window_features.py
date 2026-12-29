import numpy as np
import pytest

from pyhabitats.preprocessing import ImageProcessor
from pyhabitats.window_features import ALL_WINDOW_FEATURES, precompute_ngtdm_diff

@pytest.fixture
def processor() -> ImageProcessor:
    return ImageProcessor()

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

@pytest.fixture
def checkerboard_2d_data() -> tuple[np.ndarray, np.ndarray]:
    coords = np.indices((7, 7))
    image = ((coords[0] + coords[1]) % 2).astype(np.float32) * 100.0
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    return image, mask

def test_moving_window_default_computes_all_19_features(processor, checkerboard_3d_data):
    image, mask = checkerboard_3d_data
    result = processor.moving_window(image, mask, window_size=3, bins=8)

    assert result.shape == (*mask.shape, 1 + len(ALL_WINDOW_FEATURES))
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert processor.last_feature_names == [
        "orig_ch0",
        *(f"ch0_{feat}" for feat in ALL_WINDOW_FEATURES),
    ]

def test_moving_window_returns_expected_shape_and_dtype(processor, constant_3d_data):
    image, mask = constant_3d_data
    features = ["firstorder_entropy", *sorted(processor.NGTDM_FEATURES)]
    result = processor.moving_window(image, mask, features=features, window_size=3)

    assert result.shape == (*mask.shape, 1 + len(features))
    assert result.dtype == np.float32
    assert np.allclose(result[..., 0], image)

def test_moving_window_works_for_2d_images(processor, checkerboard_2d_data):
    image, mask = checkerboard_2d_data
    result = processor.moving_window(image, mask, window_size=3, bins=8)

    assert result.shape == (*mask.shape, 1 + len(ALL_WINDOW_FEATURES))
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert np.all(result[mask == 0, 1:] == 0.0)

@pytest.mark.parametrize("window_size", [3, 5, (3, 3, 3), (5, 5, 5), (3, 5, 3)])
def test_moving_window_accepts_int_and_tuple_window_sizes(
    processor, constant_3d_data, window_size
):
    image, mask = constant_3d_data
    result = processor.moving_window(
        image, mask, features=["firstorder_median"], window_size=window_size
    )
    assert result.shape == (*mask.shape, 2)

def test_moving_window_preserves_zero_background_and_isolates_roi(
    processor, checkerboard_3d_data
):
    image, mask = checkerboard_3d_data
    noisy_bg = image.copy()
    noisy_bg[mask == 0] = 999999.0

    res1 = processor.moving_window(image, mask, window_size=3, bins=8)
    res2 = processor.moving_window(noisy_bg, mask, window_size=3, bins=8)

    assert np.all(res1[mask == 0, 1:] == 0.0)
    assert np.allclose(res1[mask == 1, 1:], res2[mask == 1, 1:])

def test_moving_window_computes_expected_values_for_constant_roi(
    processor, constant_3d_data
):
    image, mask = constant_3d_data
    features = [
        "firstorder_median",
        "firstorder_mad",
        "firstorder_entropy",
        "glcm_joint_energy",
        "glcm_joint_entropy",
        "glszm_size_zone_non_uniformity_normalized",
        "ngtdm_contrast",
        "ngtdm_strength",
    ]
    center = processor.moving_window(image, mask, features=features, window_size=3)[3, 3, 3]
    expected = [10.0, 10.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    assert np.allclose(center, expected)

def test_moving_window_separates_constant_and_textured_regions(
    processor, constant_3d_data, checkerboard_3d_data
):
    features = [
        "firstorder_entropy",
        "firstorder_mad",
        "glcm_joint_energy",
        "glcm_joint_entropy",
        "glrlm_long_run_emphasis",
        "ngtdm_contrast",
        "ngtdm_strength",
    ]
    const_center = processor.moving_window(
        *constant_3d_data, features=features, window_size=3, bins=8
    )[3, 3, 3, 1:]
    tex_center = processor.moving_window(
        *checkerboard_3d_data, features=features, window_size=3, bins=8
    )[3, 3, 3, 1:]

    assert tex_center[0] > const_center[0] 
    assert tex_center[1] > const_center[1] 
    assert tex_center[2] < const_center[2] 
    assert tex_center[3] > const_center[3] 
    assert tex_center[4] < const_center[4] 
    assert tex_center[5] > const_center[5] 
    assert tex_center[6] > const_center[6] 

def test_moving_window_computes_multichannel_features_independently(
    processor, constant_3d_data, checkerboard_3d_data
):
    const_img, mask = constant_3d_data
    tex_img, _ = checkerboard_3d_data
    multi_img = np.stack([const_img, tex_img], axis=-1)

    features = ["firstorder_entropy", "ngtdm_contrast"]
    result = processor.moving_window(multi_img, mask, features=features, window_size=3)

    assert result.shape == (*mask.shape, 6)
    assert processor.last_feature_names == [
        "orig_ch0",
        "orig_ch1",
        "ch0_firstorder_entropy",
        "ch0_ngtdm_contrast",
        "ch1_firstorder_entropy",
        "ch1_ngtdm_contrast",
    ]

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

    features = ["firstorder_median", "firstorder_entropy"]

    res_single_idx = processor.moving_window(
        multi_img, mask, features=features, window_size=3, index=1
    )
    assert res_single_idx.shape == (*mask.shape, 5)
    assert np.allclose(res_single_idx[..., :3], multi_img)
    assert np.allclose(
        res_single_idx[..., 3:],
        processor.moving_window(tex_img, mask, features=features, window_size=3)[..., 1:],
    )

    res_list_idx = processor.moving_window(
        multi_img, mask, features=features, window_size=3, index=[0, 2]
    )
    assert res_list_idx.shape == (*mask.shape, 7)
    assert np.allclose(res_list_idx[..., :3], multi_img)
    assert np.allclose(res_list_idx[..., 3:5], res_list_idx[..., 5:])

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
def test_moving_window_raises_error_for_invalid_window_size(
    processor, constant_3d_data, bad_window, expected_match
):
    with pytest.raises(ValueError, match=expected_match):
        processor.moving_window(
            *constant_3d_data, features=["firstorder_median"], window_size=bad_window
        )

def test_moving_window_raises_error_for_invalid_inputs(processor, constant_3d_data):
    image, mask = constant_3d_data

    with pytest.raises(TypeError, match="numpy arrays"):
        processor.moving_window([1, 2, 3], mask)
    with pytest.raises(ValueError, match="2D and 3D masks only"):
        processor.moving_window(np.ones((5,)), np.ones((5,), dtype=np.uint8))
    with pytest.raises(ValueError, match="values other than 0 and 1"):
        bad_mask = mask.copy()
        bad_mask[0, 0, 0] = 2
        processor.moving_window(image, bad_mask, features=["firstorder_median"])
    with pytest.raises(ValueError, match="Bins must be an integer >= 2"):
        processor.moving_window(image, mask, features=["firstorder_median"], bins=1)
    with pytest.raises(ValueError, match="features list cannot be empty"):
        processor.moving_window(image, mask, features=[])
    with pytest.raises(ValueError, match="Unsupported features"):
        processor.moving_window(image, mask, features=["unknown_feature"])
    with pytest.raises(ValueError, match="Mask does not contain any ROI pixels"):
        processor.moving_window(
            image, np.zeros_like(image, dtype=np.uint8), features=["firstorder_median"]
        )
    with pytest.raises(ValueError, match="does not match mask shape"):
        processor.moving_window(
            image, np.ones((5, 5, 5), dtype=np.uint8), features=["firstorder_median"]
        )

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
        processor.moving_window(
            multi_img, mask, features=["firstorder_median"], window_size=3, index=bad_index
        )

def test_moving_window_raises_error_for_invalid_ndim(processor, constant_3d_data):
    image, mask = constant_3d_data
    image_5d = image[..., None, None]

    with pytest.raises(ValueError, match="same dimensions as mask or one more"):
        processor.moving_window(image_5d, mask, features=["firstorder_median"], window_size=3)

def test_precompute_ngtdm_diff_isolated_voxel():
    binned = np.zeros((3, 3), dtype=np.int32)
    mask = np.zeros((3, 3), dtype=np.uint8)
    binned[1, 1] = 2
    mask[1, 1] = 1

    diff_map, valid = precompute_ngtdm_diff(binned, mask)
    assert not valid[1, 1]
    assert diff_map[1, 1] == 0.0