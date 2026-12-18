"""Load one BraTS patient in an interactive marimo notebook."""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def imports():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.preprocessing import ImageProcessor

    return ImageLoader, ImageProcessor, Patch, Path, np, plt


@app.cell
def _():
    patient_id = 152
    return (patient_id,)


@app.cell(hide_code=True)
def patient_selection(Path, patient_id):
    data_root = Path(__file__).resolve().parents[1] / "data" / "brats"

    image_path = str(data_root / "images" / f"BraTS20_Training_{patient_id:03d}")
    mask_path = str(data_root / "masks" / f"BraTS20_Training_{patient_id:03d}_seg.nii")

    print(f"Loaded image: {image_path}")
    print(f"Loaded mask: {mask_path}")
    return image_path, mask_path


@app.cell(hide_code=True)
def _(ImageLoader, ImageProcessor, image_path, mask_path):
    loader = ImageLoader()
    processor = ImageProcessor()

    image = loader.load_image(image_path)
    mask = loader.load_image(mask_path)

    binary_mask = mask > 0

    # image = processor.moving_window(image, binary_mask, features=ImageProcessor.SUPPORTED_WINDOW_FEATURES)
    image = processor.standardize(image, binary_mask)
    return image, mask


@app.cell(hide_code=True)
def _(image, mask, np, patient_id):
    mask_size = mask.size
    mask_names = ["Background", "Core", "Peritumoral edema", "GD enhancing tumor"]
    mask_values, mask_counts = np.unique(mask, return_counts=True)

    roi_size = np.sum(mask > 0)
    roi_fraction = (roi_size / mask_size) * 100

    print("Patient summary\n")

    print(f"Patient: {patient_id:03d}")
    print(f"Image shape: {image.shape}")
    print(f"Mask shape: {mask.shape}\n")
    print(f"ROI pixels: {roi_size} ({roi_fraction:.2f}% of total)\n")

    for name, value, count in zip(mask_names, mask_values, mask_counts):
        if value == 0:
            continue
        roi_fraction = (count / roi_size) * 100
        print(f"{name} (mask value {value}): {count} ({roi_fraction:.2f}% of ROI)")
    return (mask_names,)


@app.cell(hide_code=True)
def _(image, mask, mask_names, np, plt):
    labels = (1, 2, 4)
    modalities = (("FLAIR", 0), ("T1", 1), ("T1-CE", 2), ("T2", 3))
    figure, axes = plt.subplots(
        len(labels), len(modalities), figsize=(12, 12), sharex="col"
    )

    def plot_modality(modality_name, channel, column):
        feature = image[..., channel]
        values_by_label = [feature[mask == label] for label in labels]
        common_bins = np.histogram_bin_edges(np.concatenate(values_by_label), bins=50)

        for row, (label, name, values) in enumerate(
            zip(labels, mask_names[1:], values_by_label)
        ):
            axis = axes[row, column]
            axis.hist(values, bins=common_bins)
            axis.set_title(f"{name} — {modality_name}")
            axis.set_ylabel("Voxel count")
            axis.set_xlabel(f"{modality_name} intensity")
            axis.set_xlim(common_bins[0], common_bins[-1])
            axis.tick_params(labelbottom=True)

    for column, (modality_name, channel) in enumerate(modalities):
        plot_modality(modality_name, channel, column)

    figure.suptitle("Intensity distributions by mask segment and modality")
    figure.tight_layout()

    # Uncomment to display
    # figure


@app.cell(hide_code=True, expand_output=True)
def _(Patch, image, mask, mask_names, np, plt):
    channel_names = ("FLAIR", "T1", "T1-CE", "T2")
    segment_labels = (1, 2, 4)
    segment_colors = ("#FF0000", "#00FF00", "#0000FF")
    overlay_figure, overlay_axes = plt.subplots(2, 2, figsize=(12, 9))

    for channel_index, (subplot_ax, overlay_modality_name) in enumerate(
        zip(overlay_axes.flat, channel_names)
    ):
        feature_values = image[..., channel_index]
        segment_values = [
            feature_values[mask == segment_label] for segment_label in segment_labels
        ]
        overlay_bins = np.histogram_bin_edges(np.concatenate(segment_values), bins=50)

        for segment_label, segment_name, segment_color, histogram_values in zip(
            segment_labels, mask_names[1:], segment_colors, segment_values
        ):
            subplot_ax.hist(
                histogram_values,
                bins=overlay_bins,
                color=segment_color,
                alpha=0.45,
                label=f"{segment_name} (mask {segment_label})",
            )
        subplot_ax.set_title(f"{overlay_modality_name} intensity")
        subplot_ax.set_xlabel("Intensity")
        subplot_ax.set_ylabel("Voxel count")

    legend_handles = [
        Patch(
            facecolor=segment_color,
            alpha=0.45,
            label=f"{segment_name} (mask {segment_label})",
        )
        for segment_label, segment_name, segment_color in zip(
            segment_labels, mask_names[1:], segment_colors
        )
    ]
    overlay_figure.legend(handles=legend_handles, loc="upper center", ncol=3)
    overlay_figure.tight_layout(rect=(0, 0, 1, 0.94))

    # Uncomment to display
    overlay_figure


@app.cell(hide_code=True)
def _(image, mask, mask_names, np, plt):
    scatter_labels = (1, 2, 4)
    scatter_colors = ("#FF0000", "#00FF00", "#0000FF")
    scatter_figure, scatter_axis = plt.subplots(figsize=(8, 6))
    scatter_rng = np.random.default_rng(42)
    sample_per_label = min(
        1000 // len(scatter_labels),
        *(int(np.count_nonzero(mask == label)) for label in scatter_labels),
    )

    for scatter_label, scatter_name, scatter_color in zip(
        scatter_labels, mask_names[1:], scatter_colors
    ):
        scatter_indices = np.flatnonzero(mask == scatter_label)
        sampled_indices = scatter_rng.choice(
            scatter_indices, size=sample_per_label, replace=False
        )
        scatter_axis.scatter(
            image[..., 2].ravel()[sampled_indices],
            image[..., 3].ravel()[sampled_indices],
            color=scatter_color,
            alpha=0.45,
            s=8,
            label=f"{scatter_name} (mask {scatter_label})",
        )

    scatter_axis.set_xlabel("T1-CE intensity")
    scatter_axis.set_ylabel("T2 intensity")
    scatter_axis.set_title("T1-CE vs T2 intensities within tumor mask")
    scatter_axis.legend(title="Mask segment")
    scatter_figure.tight_layout()
    scatter_figure


if __name__ == "__main__":
    app.run()
