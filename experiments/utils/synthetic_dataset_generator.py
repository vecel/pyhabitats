#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_cdt


def transform_and_save(
    image_path: str | Path,
    mask_path: str | Path,
    output_image_path: str | Path,
    output_mask_path: str | Path,
) -> None:
    image = sitk.ReadImage(str(image_path))
    mask = sitk.ReadImage(str(mask_path))

    mask = sitk.GetArrayFromImage(mask)
    image = sitk.GetArrayFromImage(image)
    image = image[..., 0].astype(dtype=np.int16) if image.ndim > 2 else image.astype(dtype=np.int16)

    mask = (mask > 128).astype(dtype=np.int16)

    distances = distance_transform_cdt(mask, metric="manhattan")

    image[mask > 0] = 32
    image[(mask > 0) & (distances < 16)] = 128
    image[(mask > 0) & (distances < 4)] = 250

    mask[(mask > 0) & (distances < 16)] = 2
    mask[(mask > 0) & (distances < 4)] = 3

    rng = np.random.default_rng(seed=42)
    amplitude = 5
    noise = rng.integers(
        -amplitude,
        amplitude,
        size=np.count_nonzero(mask),
        endpoint=True,
        dtype=np.int16,
    )

    image[mask > 0] += noise

    mask = sitk.GetImageFromArray(mask.astype(np.uint8))
    image = sitk.GetImageFromArray(image.astype(np.uint8))

    sitk.WriteImage(image, str(output_image_path))
    sitk.WriteImage(mask, str(output_mask_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform image-mask pairs.")
    parser.add_argument(
        "-n", type=int, required=True, help="number of images to process"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="directory containing images/ and masks/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for transformed images and masks",
    )
    args = parser.parse_args()

    images_dir = args.input_dir / "images"
    masks_dir = args.input_dir / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        parser.error("--input-dir must contain images/ and masks/ subdirectories")

    image_paths = sorted(path for path in images_dir.iterdir() if path.is_file())
    mask_paths = sorted(path for path in masks_dir.iterdir() if path.is_file())

    output_images_dir = args.output_dir / "images"
    output_masks_dir = args.output_dir / "masks"
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_masks_dir.mkdir(parents=True, exist_ok=True)

    for id, (image_path, mask_path) in enumerate(
        zip(image_paths[: args.n], mask_paths[: args.n])
    ):
        if not image_path:
            raise FileNotFoundError(f"No image found: {image_path.name}")
        if not mask_path:
            raise FileNotFoundError(f"No mask found: {mask_path.name}")
        if image_path.stem != mask_path.stem:
            raise ValueError(
                f"Image and mask names do not match: {image_path.stem}, {mask_path.stem}"
            )
        try:
            transform_and_save(
                image_path,
                mask_path,
                output_images_dir / f"synthetic_{id:05d}.jpg",
                output_masks_dir / f"synthetic_{id:05d}.png",
            )
        except Exception:
            print(f"Could create synthetic data for patient {id}")
            continue


if __name__ == "__main__":
    main()
