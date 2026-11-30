"""Loads medical images from disk.

This module provides ImageLoader class, which is responsible for loading image
files from disk.
"""

from pathlib import Path

import numpy as np
import SimpleITK as sitk


class ImageLoader:
    """Medical images loader.

    Loads files supported by SimpleITK (e.g. .nii, .nrrd, .jpg). Handles both
    single image files and directories containing multiple images. In the
    case of multiple images, loader stacks them into single numpy array.
    """

    def load_image(
        self, 
        image_path: str,
        target_spacing: tuple[float, ...] | None = None,
        is_mask: bool = False
        ) -> np.ndarray:
        """Loads image from a file or directory.

        Args:
            image_path (str): Path to the image file or a directory of images.

        Returns:
            np.ndarray: A numpy array representing the loaded image(s) in shape (Z, Y, X). Values
                inside the array represent features used in clusterization.
        """
        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {image_path}")

        if path.is_file():
            return self._read_file(path, target_spacing, is_mask)

        if path.is_dir():
            return self._read_directory(path, target_spacing, is_mask)

    def _read_file(
        self, 
        filepath: Path,
        target_spacing: tuple[float, ...] | None = None,
        is_mask: bool = False
        ) -> np.ndarray:
        try:
            image = sitk.ReadImage(str(filepath))

            if target_spacing is not None:
                image = self._resample_image(image, target_spacing, is_mask=is_mask)

            array = sitk.GetArrayFromImage(image)
            return array
        except RuntimeError as e:
            raise ValueError(f"Failed to read image file: {filepath}. Error: {e}")

    def _read_directory(
        self, 
        directory: Path,
        target_spacing: tuple[float, ...] | None = None,
        is_mask: bool = False) -> np.ndarray:
        files = sorted([f for f in directory.iterdir() if f.is_file()])

        if not files:
            raise FileNotFoundError(f"No files found in directory: {directory}")

        arrays = [self._read_file(str(file), target_spacing, is_mask) for file in files]

        if len(arrays) == 1:
            # Add a message that only one file was found and is read as single image
            return arrays[0]

        try:
            return np.stack(arrays, axis=-1)
        except ValueError:
            raise ValueError(
                f"All input images must have the same shape. Found shapes: {', '.join(str(arr.shape) for arr in arrays)}."
            )

    def _resample_image(
        self,
        image: sitk.Image,
        target_spacing: tuple[float, ...],
        is_mask: bool = False,
        ) -> sitk.Image:

        orig_spacing = image.GetSpacing()
        orig_size = image.GetSize()

        if len(target_spacing) != len(orig_spacing):
            raise ValueError("target_spacing length must match image dimension.")
        if any(s <= 0 for s in target_spacing):
            raise ValueError("All values in target_spacing must be greater than 0.")

        new_size = [
            int(round(osz * ospc / tspc))
            for osz, ospc, tspc in zip(orig_size, orig_spacing, target_spacing)
        ]

        orig_spacing_arr = np.array(orig_spacing, dtype=np.float64)
        target_spacing_arr = np.array(target_spacing, dtype=np.float64)
        orig_size_arr = np.array(orig_size, dtype=np.float64)
        new_size_arr = np.array(new_size, dtype=np.float64)

        shift = 0.5 * (
            (orig_size_arr - 1) * orig_spacing_arr
            - (new_size_arr - 1) * target_spacing_arr
        )
        direction = np.array(image.GetDirection()).reshape(len(orig_size), len(orig_size))
        new_origin = tuple(np.array(image.GetOrigin()) + direction @ shift)

        input_image = sitk.Cast(image, sitk.sitkFloat32) if is_mask else image

        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing(target_spacing)
        resampler.SetSize(new_size)
        resampler.SetOutputDirection(image.GetDirection())
        resampler.SetOutputOrigin(new_origin)
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(0.0)
        resampler.SetOutputPixelType(sitk.sitkFloat32)

        resampler.SetInterpolator(
            sitk.sitkLinear if is_mask else sitk.sitkBSpline
        )

        if is_mask:
            resampled = sitk.BinaryThreshold(
                resampled,
                lowerThreshold=0.5,
                upperThreshold=float("inf"),
                insideValue=1,
                outsideValue=0,
            )
            resampled = sitk.Cast(resampled, sitk.sitkUInt8)

        return resampler.Execute(image)
