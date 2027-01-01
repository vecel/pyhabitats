import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook uses BraTS dataset available on Kaggle: https://www.kaggle.com/datasets/awsaf49/brats2020-training-data.
    """)
    return


@app.cell
def _():
    patient_id = 3
    return (patient_id,)


@app.cell(hide_code=True)
def imports():
    import marimo as mo

    from pathlib import Path

    import matplotlib.pyplot as plt
    from sklearn.metrics import adjusted_rand_score
    from sklearn.metrics.cluster import pair_confusion_matrix
    from scipy.special import comb
    import numpy as np

    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.preprocessing import ImageProcessor
    from pyhabitats.habitats_extractor import HabitatsExtractor

    from utils.dice import dice_score

    return (
        HabitatsExtractor,
        ImageLoader,
        ImageProcessor,
        Path,
        adjusted_rand_score,
        dice_score,
        mo,
        np,
        plt,
    )


@app.cell(hide_code=True)
def patient_selection(Path, patient_id):
    # Specify image and mask paths
    data_root = Path(__file__).resolve().parents[1] / "data" / "brats"

    image_path = str(data_root / "images" / f"BraTS20_Training_{patient_id+1:03d}")
    mask_path = str(data_root / "masks" / f"BraTS20_Training_{patient_id+1:03d}_seg.nii")
    return image_path, mask_path


@app.cell(hide_code=True)
def _(ImageLoader, image_path, mask_path):
    # Load image and mask
    loader = ImageLoader()

    original_image = loader.load_image(image_path)
    mask = loader.load_image(mask_path)

    binary_mask = mask > 0

    print(f"Loaded image: {image_path}")
    print(f"Loaded mask: {mask_path}")
    return binary_mask, mask, original_image


@app.cell(hide_code=True)
def _(mask, np, original_image, patient_id):
    # Summarize patient data
    mask_size = mask.size
    mask_names = ["Background", "Core", "Edema", "Enhancing tumor"]
    mask_values, mask_counts = np.unique(mask, return_counts=True)

    roi_size = np.sum(mask > 0)
    roi_fraction = (roi_size / mask_size) * 100

    print("Patient summary\n")

    print(f"Patient: {patient_id+1:03d}")
    print(f"Image shape: {original_image.shape}")
    print(f"Mask shape: {mask.shape}\n")
    print(f"ROI pixels: {roi_size} ({roi_fraction:.2f}% of total)\n")

    for name, value, count in zip(mask_names, mask_values, mask_counts):
        if value == 0:
            continue
        roi_fraction = (count / roi_size) * 100
        print(f"{name} (mask value {value}): {count} ({roi_fraction:.2f}% of ROI)")
    return


@app.cell(hide_code=True)
def _(ImageProcessor, binary_mask, original_image):
    # Process image
    processor = ImageProcessor()

    image = original_image.copy()
    image = processor.clip(image, binary_mask, clip_range=(0.05, 0.95), mode="quantile")
    image = processor.moving_window(image, binary_mask, features=ImageProcessor.SUPPORTED_WINDOW_FEATURES)
    return (image,)


@app.cell(hide_code=True)
def _(mask, np, original_image, plt):
    # Slice image and display
    label_counts = np.stack(
        [np.count_nonzero(mask == value, axis=(1, 2)) for value in (1, 2, 4)],
        axis=1,
    )
    eligible_z = np.flatnonzero(np.all(label_counts > 10, axis=1))
    if eligible_z.size == 0:
        raise ValueError("No XY slice contains more than 10 pixels of each mask value (1, 2, 4).")

    positive_counts = np.count_nonzero(mask > 0, axis=(1, 2))
    z_index = eligible_z[np.argmax(positive_counts[eligible_z])]
    image_slice = original_image[z_index, :, :, 0]
    mask_slice = mask[z_index, :, :]
    roi_overlay = np.ma.masked_where(mask_slice == 0, mask_slice)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(image_slice, cmap="gray")
    axes[0].set_title(f"Original image (Z={z_index})")
    axes[1].imshow(image_slice, cmap="gray")
    axes[1].imshow(roi_overlay, cmap="tab20", alpha=0.4, vmin=1, vmax=4)
    axes[1].set_title("ROI overlay")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    plt.show()

    return image_slice, roi_overlay, z_index


@app.cell(hide_code=True)
def _(
    HabitatsExtractor,
    binary_mask,
    image,
    image_slice,
    np,
    plt,
    roi_overlay,
    z_index,
):
    extractor = HabitatsExtractor()
    habitats = extractor.execute(image, binary_mask, n_habitats=3, algorithm="kmeans", random_state=42)

    def _():
        habitats_slice = habitats[z_index, :, :]
        habitats_overlay = np.ma.masked_where(habitats_slice == 0, habitats_slice)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(image_slice, cmap="gray")
        axes[0].imshow(habitats_overlay, cmap="tab20", alpha=0.4, vmin=1, vmax=4)
        axes[0].set_title("Habitats")
        axes[1].imshow(image_slice, cmap="gray")
        axes[1].imshow(roi_overlay, cmap="tab20", alpha=0.4, vmin=1, vmax=4)
        axes[1].set_title("Mask")

        for axis in axes:
            axis.axis("off")

        fig.tight_layout()
        return plt.show()


    _()
    return (habitats,)


@app.cell(hide_code=True)
def _(adjusted_rand_score, binary_mask, dice_score, habitats, mask):
    true_labels = mask[binary_mask].flatten()
    pred_labels = habitats[binary_mask].flatten()

    print(f"ARI score: {adjusted_rand_score(true_labels, pred_labels):.3f}")
    print(f"Dice score: {dice_score(true_labels, pred_labels):.3f}")
    return


if __name__ == "__main__":
    app.run()
