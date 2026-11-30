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