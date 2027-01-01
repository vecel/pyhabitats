import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook uses synthetic dataset derived from Brisc dataset available on Kaggle: https://www.kaggle.com/datasets/briscdataset/brisc2025.
    """)
    return


@app.cell
def _():
    patient_id = 0
    return (patient_id,)


@app.cell(hide_code=True)
def imports():
    import marimo as mo

    from pathlib import Path

    import matplotlib.pyplot as plt
    from sklearn.metrics import rand_score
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
        dice_score,
        mo,
        np,
        plt,
        rand_score,
    )


@app.cell(hide_code=True)
def patient_selection(Path, patient_id):
    data_root = Path(__file__).resolve().parents[1] / "data" / "synthetic"

    image_path = str(data_root / "images" / f"synthetic_{patient_id:05d}.jpg")
    mask_path = str(data_root / "masks" / f"synthetic_{patient_id:05d}.png")
    return image_path, mask_path


@app.cell(hide_code=True)
def _(ImageLoader, ImageProcessor, image_path, mask_path):
    loader = ImageLoader()
    processor = ImageProcessor()

    image = loader.load_image(image_path)
    mask = loader.load_image(mask_path)

    original_image = image.copy()
    binary_mask = mask > 0

    image = processor.moving_window(image, binary_mask, features=ImageProcessor.SUPPORTED_WINDOW_FEATURES)
    # image = processor.standardize(image, binary_mask)

    print(f"Loaded image: {image_path}")
    print(f"Loaded mask: {mask_path}")
    return binary_mask, image, mask, original_image


@app.cell(hide_code=True)
def _(image, mask, np, patient_id):
    mask_size = mask.size
    mask_names = ["Background", "Core", "Edema", "Border"] # These names are arbitrary
    mask_values, mask_counts = np.unique(mask, return_counts=True)

    roi_size = np.sum(mask > 0)
    roi_fraction = (roi_size / mask_size) * 100

    print("Patient summary\n")

    print(f"Patient: {patient_id:05d}")
    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}\n")
    print(f"ROI pixels: {roi_size} ({roi_fraction:.2f}% of total)\n")

    for name, value, count in zip(mask_names, mask_values, mask_counts):
        if value == 0:
            continue
        roi_fraction = (count / roi_size) * 100
        print(f"{name} (mask value {value}): {count} ({roi_fraction:.2f}% of ROI)")
    return


@app.cell(hide_code=True)
def _(mask, original_image, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title("Synthetic image")
    axes[1].imshow(mask > 0, cmap="gray")
    axes[1].set_title("Mask")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(HabitatsExtractor, binary_mask, image, mask, plt):
    extractor = HabitatsExtractor()
    habitats = extractor.execute(image, binary_mask, n_habitats=3, algorithm="kmeans", random_state=42)

    def _():
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(habitats, cmap="gray")
        axes[0].set_title("Habitats")
        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Mask")

        for axis in axes:
            axis.axis("off")

        fig.tight_layout()
        return plt.show()


    _()
    return (habitats,)


@app.cell(hide_code=True)
def _(binary_mask, dice_score, habitats, mask, rand_score):
    true_labels = mask[binary_mask].flatten()
    pred_labels = habitats[binary_mask].flatten()

    print(f"Rand score: {rand_score(true_labels, pred_labels)}")
    print(f"Dice score: {dice_score(true_labels, pred_labels)}")
    return


if __name__ == "__main__":
    app.run()
