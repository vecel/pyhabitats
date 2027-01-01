import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook uses synthetic dataset derived from Brisc dataset available on Kaggle: https://www.kaggle.com/datasets/briscdataset/brisc2025.
    """)
    return


@app.cell(hide_code=True)
def imports():
    import marimo as mo

    from pathlib import Path

    from sklearn.metrics import rand_score
    from sklearn.metrics.cluster import pair_confusion_matrix
    from scipy.special import comb
    import numpy as np
    import pandas as pd

    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.preprocessing import ImageProcessor
    from pyhabitats.habitats_extractor import HabitatsExtractor

    from utils.dice import dice_score

    data_root = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    return (
        HabitatsExtractor,
        ImageLoader,
        ImageProcessor,
        data_root,
        dice_score,
        mo,
        np,
        pd,
        rand_score,
    )


@app.cell
def _():
    n_patients = 400
    return (n_patients,)


@app.cell(hide_code=True)
def _(
    HabitatsExtractor,
    ImageLoader,
    ImageProcessor,
    data_root,
    dice_score,
    n_patients,
    np,
    pd,
    rand_score,
):
    # Run analysis and gather metrics across all patients

    roi_sizes = [0] * n_patients
    roi_fractions = [0.] * n_patients
    core_fractions = [0.] * n_patients
    edema_fractions = [0.] * n_patients
    border_fractions = [0.] * n_patients
    rand_scores = [0.] * n_patients
    dice_scores = [0.] * n_patients

    for patient_id in range(n_patients):
        image_path = str(data_root / "images" / f"synthetic_{patient_id:05d}.jpg")
        mask_path = str(data_root / "masks" / f"synthetic_{patient_id:05d}.png")

        loader = ImageLoader()
        processor = ImageProcessor()

        image = loader.load_image(image_path)
        mask = loader.load_image(mask_path)

        original_image = image.copy()
        binary_mask = mask > 0

        image = processor.moving_window(image, binary_mask, features=ImageProcessor.SUPPORTED_WINDOW_FEATURES)

        roi_size = np.sum(binary_mask)

        roi_sizes[patient_id] = roi_size
        roi_fractions[patient_id] = (roi_size / mask.size) * 100
        core_fractions[patient_id] = (np.sum(mask == 1) / roi_size) * 100
        edema_fractions[patient_id] = (np.sum(mask == 2) / roi_size) * 100
        border_fractions[patient_id] = (np.sum(mask == 3) / roi_size) * 100

        extractor = HabitatsExtractor()
        habitats = extractor.execute(image, binary_mask, n_habitats=3, algorithm="kmeans", random_state=42)

        true_labels = mask[binary_mask].flatten()
        pred_labels = habitats[binary_mask].flatten()

        rand_scores[patient_id] = rand_score(true_labels, pred_labels)
        dice_scores[patient_id] = dice_score(true_labels, pred_labels)

    df = pd.DataFrame({
        "id": range(n_patients),
        "roi_size": roi_sizes,
        "roi_fraction": roi_fractions,
        "core_fraction": core_fractions,
        "edema_fraction": edema_fractions,
        "border_fraction": border_fractions,
        "rand_score": rand_scores,
        "dice_score": dice_scores,
    })
    return (df,)


@app.cell(hide_code=True)
def _(df):
    # Dataframe summary
    df[["rand_score", "dice_score"]].describe()
    return


@app.cell(hide_code=True)
def _(df, n_patients, np):
    # Textual summary
    print("Analysis summary")
    print(f"Patients: {n_patients}")
    print(f"Rand scores: {np.mean(df['rand_score']):.3f} +/- {np.std(df['rand_score']):.3f}")
    print(f"Dice scores: {np.mean(df['dice_score']):.3f} +/- {np.std(df['dice_score']):.3f}")
    return


if __name__ == "__main__":
    app.run()
