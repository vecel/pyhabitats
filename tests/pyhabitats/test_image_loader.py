import numpy as np
import pytest
import SimpleITK as sitk

from pyhabitats.image_loader import ImageLoader


@pytest.fixture
def loader() -> ImageLoader:
    return ImageLoader()


@pytest.fixture
def supported_file(tmp_path: pytest.TempPathFactory) -> str:
    file_path = tmp_path / "supported_image.nii"
    
    image = sitk.Image(10, 10, sitk.sitkUInt8)
    sitk.WriteImage(image, str(file_path))
    
    return str(file_path)

@pytest.fixture
def unsupported_file(tmp_path: pytest.TempPathFactory) -> str:
    file_path = tmp_path / "unsupported_image.txt"
    file_path.write_text("This is not a supported image format.")

    return str(file_path)

@pytest.fixture
def image(request, tmp_path: pytest.TempPathFactory) -> str:
    file_path = tmp_path / "image.nii"
    
    shape = request.param 
    image = sitk.Image(shape, sitk.sitkUInt8)
    sitk.WriteImage(image, str(file_path))
    
    return str(file_path)

@pytest.fixture
def directory(request, tmp_path: pytest.TempPathFactory) -> str:
    directory = tmp_path / "scans"
    directory.mkdir()

    shapes = request.param
    for i, shape in enumerate(shapes):
        image = sitk.Image(shape[::-1], sitk.sitkUInt8)
        sitk.WriteImage(image, str(directory / f"image_{i}.nii"))

    return str(directory)

@pytest.fixture
def spaced_image(tmp_path: pytest.TempPathFactory) -> str:
    file_path = tmp_path / "spaced_image.nii"
    
    image = sitk.Image((10, 10, 10), sitk.sitkFloat32)
    image.SetSpacing((2.0, 2.0, 2.0))
    sitk.WriteImage(image, str(file_path))
    
    return str(file_path)

@pytest.fixture
def binary_mask(tmp_path: pytest.TempPathFactory) -> str:
    file_path = tmp_path / "binary_mask.nii"
    
    arr = np.zeros((10, 10, 10), dtype=np.uint8)
    arr[2:8, 2:8, 2:8] = 1
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((2.0, 2.0, 2.0))
    sitk.WriteImage(image, str(file_path))
    
    return str(file_path)

def test_raises_error_when_file_does_not_exist(loader: ImageLoader, tmp_path: pytest.TempPathFactory) -> None:
    missing_path = tmp_path / "does_not_exist.jpg"
    
    with pytest.raises(FileNotFoundError, match=f"File not found: {missing_path}"):
        loader.load_image(missing_path)

def test_raises_error_when_directory_is_empty(loader: ImageLoader, tmp_path: pytest.TempPathFactory) -> None:
    empty_directory = tmp_path / "empty_dir"
    empty_directory.mkdir()

    with pytest.raises(FileNotFoundError, match=f"No files found in directory: {empty_directory}"):
        loader.load_image(empty_directory)

def test_loads_image_from_file(loader: ImageLoader, supported_file: str) -> None:
    result = loader.load_image(supported_file)
    assert isinstance(result, np.ndarray)

def test_raises_error_for_unsupported_file_format(loader: ImageLoader, unsupported_file: str) -> None:
    with pytest.raises(ValueError, match=f"Failed to read image file: {unsupported_file}"):
        loader.load_image(unsupported_file)

@pytest.mark.parametrize("directory", [[(3, 4)]], indirect=True)
def test_loads_single_image_from_directory(loader: ImageLoader, directory: str) -> None:
    result = loader.load_image(directory)
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2
    assert result.shape == (3, 4)

@pytest.mark.parametrize("image", [[128, 128]], indirect=True)
def test_loads_2d_data(loader, image):
    result = loader.load_image(image)
    assert result.ndim == 2
    assert result.shape == (128, 128)

@pytest.mark.parametrize("image", [[32, 32, 32]], indirect=True)
def test_loads_3d_data(loader, image):
    result = loader.load_image(image)
    assert result.ndim == 3
    assert result.shape == (32, 32, 32)

@pytest.mark.parametrize("directory", [2 * [(5, 8)]], indirect=True)
def test_stacks_2d_images_into_3d_when_loading_from_directory(loader, directory):
    result = loader.load_image(directory)
    assert result.ndim == 3
    assert result.shape == (5, 8, 2)

@pytest.mark.parametrize("directory", [3 * [(4, 5, 6)]], indirect=True)
def test_stacks_3d_images_into_4d_when_loading_from_directory(loader, directory):
    result = loader.load_image(directory)
    assert result.ndim == 4
    assert result.shape == (4, 5, 6, 3)

@pytest.mark.parametrize("directory", [[(10, 20), (5, 5)]], indirect=True)
def test_raises_error_when_images_in_directory_differ_in_shape(loader, directory):
    with pytest.raises(ValueError, match="All input images must have the same shape. Found shapes: \\(10, 20\\), \\(5, 5\\)."):
        loader.load_image(directory)

def test_resamples_image_to_target_spacing(loader: ImageLoader, spaced_image: str) -> None:
    result = loader.load_image(spaced_image, target_spacing=(1.0, 1.0, 1.0))
    assert result.shape == (20, 20, 20)

def test_resamples_mask_preserving_binary_labels(loader: ImageLoader, binary_mask: str) -> None:
    result = loader.load_image(binary_mask, target_spacing=(1.0, 1.0, 1.0), is_mask=True)
    assert result.shape == (20, 20, 20)
    assert result.dtype == np.uint8
    assert set(np.unique(result)).issubset({0, 1})
    assert np.any(result == 1)

@pytest.mark.parametrize(
    "bad_spacing,expected_match",
    [
        ((1.0, 1.0), "target_spacing length must match image dimension."),
        ((0.0, 1.0, 1.0), "All values in target_spacing must be greater than 0."),
        ((-1.0, 1.0, 1.0), "All values in target_spacing must be greater than 0."),
    ],
)
def test_raises_error_for_invalid_target_spacing(
    loader: ImageLoader, spaced_image: str, bad_spacing: tuple[float, ...], expected_match: str,
) -> None:
    with pytest.raises(ValueError, match=expected_match):
        loader.load_image(spaced_image, target_spacing=bad_spacing)

@pytest.mark.parametrize("directory", [2 * [(4, 5, 6)]], indirect=True)
def test_resamples_images_in_directory(loader: ImageLoader, directory: str) -> None:
    result = loader.load_image(directory, target_spacing=(0.5, 0.5, 0.5))
    assert result.shape == (8, 10, 12, 2)

@pytest.fixture
def ct_image(tmp_path) -> str:
    file_path = tmp_path / "ct_image.nii"
    arr = np.linspace(-1000.0, 500.0, 64, dtype=np.float32).reshape((4, 4, 4))
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(file_path))
    return str(file_path)

def test_resamples_ct_with_rounding_and_negative_default(loader: ImageLoader, ct_image: str) -> None:
    result = loader.load_image(
        ct_image,
        target_spacing=(0.7, 0.7, 0.7),
        is_mask=False,
        round_intensities=True,
    )
    assert np.all(result == np.round(result))
    assert result.min() < 0.0

def test_resample_uses_ceil_and_prevents_zero_dimension(loader: ImageLoader, tmp_path) -> None:
    file_path = tmp_path / "thin_image.nii"
    arr = np.ones((2, 5, 5), dtype=np.float32) * 50.0
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(file_path))

    result = loader.load_image(str(file_path), target_spacing=(2.0, 2.0, 10.0))
    assert result.shape == (1, 3, 3)

def test_resample_respects_explicit_default_value(loader: ImageLoader, spaced_image: str) -> None:
    result = loader.load_image(
        spaced_image,
        target_spacing=(3.0, 3.0, 3.0),
        default_value=-1024.0,
    )
    assert result.shape == (7, 7, 7)

def test_stores_channel_name_when_loading_single_file(
    loader: ImageLoader, supported_file: str
) -> None:
    loader.load_image(supported_file)
    assert loader.channel_names == ["supported_image"]


@pytest.mark.parametrize("directory", [3 * [(4, 5, 6)]], indirect=True)
def test_stores_channel_names_when_loading_directory(
    loader: ImageLoader, directory: str
) -> None:
    loader.load_image(directory)
    assert loader.channel_names == ["image_0", "image_1", "image_2"]