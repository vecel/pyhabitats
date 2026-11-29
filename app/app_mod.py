import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")

@app.cell
def imports():
    import os
    import tempfile
    import marimo as mo
    import numpy as np
    import pandas as pd
    from PIL import Image

    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.habitats_extractor import HabitatsExtractor
    from pyhabitats.features_extractor import FeaturesExtractor


    return (
        FeaturesExtractor,
        HabitatsExtractor,
        Image,
        ImageLoader,
        mo,
        np,
        os,
        tempfile,
    )


@app.cell
def ui_elements(mo):
    image_upload = mo.ui.file(
        multiple=True, kind="area", label="1. Upload images (NIfTI/DICOM)"
    )
    mask_upload = mo.ui.file(
        multiple=False, kind="area", label="2. Upload mask"
    )

    algorithm = mo.ui.dropdown(
        options=["kmeans", "gmm"], value="kmeans", label="Algorithm:"
    )

    selection_mode = mo.ui.radio(
        options=["Fixed", "Auto (range)"],
        value="Fixed",
        inline=True,
        label="Habitats selection:",
    )

    habitats_number = mo.ui.number(
        value=2, start=2, stop=10, step=1, label="Number of habitats:"
    )

    habitats_range = mo.ui.range_slider(
        start=2, stop=10, step=1, value=[2, 5], label="Habitats range (min, max):"
    )

    feature_classes = mo.ui.multiselect(
        options=[
            "firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm",
            "gldzm", "ivh", "local_intensity", "moment_invariants", "diagnostics"
        ],
        value=["firstorder", "shape"],
        label="Select feature classes:",
    )

    def upload_status():
        if not image_upload.value and not mask_upload.value:
            return mo.md("*Waiting for files to be uploaded...*")

        content = []
        if image_upload.value:
            names = "\n".join([f"- `{f.name}`" for f in image_upload.value])
            content.append(f"**Uploaded Images ({len(image_upload.value)}):**\n{names}")

        if mask_upload.value:
            content.append(f"**Uploaded Mask:**\n- `{mask_upload.value[0].name}`")

        return mo.callout(mo.md("\n\n".join(content)), kind="success")

    start_button = mo.ui.run_button(label="Start analysis", kind="success")

    return (
        algorithm,
        feature_classes,
        habitats_number,
        habitats_range,
        image_upload,
        mask_upload,
        selection_mode,
        start_button,
        upload_status,
    )

@app.cell
def criterion_ui(algorithm, mo):
    if algorithm.value == "gmm":
        options = ["calinski-harabasz", "silhouette", "aic", "bic"]
    else:
        options = ["calinski-harabasz", "silhouette"]

    criterion = mo.ui.dropdown(
        options=options,
        value="silhouette",
        label="Scoring criterion:",
    )
    return (criterion,)    

@app.cell
def layout_inputs(
    algorithm,
    criterion,
    feature_classes,
    habitats_number,
    habitats_range,
    image_upload,
    mask_upload,
    mo,
    selection_mode,
    start_button,
    upload_status,
):
    if selection_mode.value == "Fixed":
        habitats_controls = mo.hstack([algorithm, habitats_number])
    else:
        habitats_controls = mo.hstack([algorithm, habitats_range, criterion])

    mo.vstack([
        mo.md("# Input Parameters"),
        mo.hstack([image_upload, mask_upload]),
        upload_status(),
        mo.md("---"),
        selection_mode,
        habitats_controls,
        feature_classes,
        start_button,
    ])

@app.cell
def helpers(Image, np, os, tempfile):
    def save_to_tmp(file_obj):
        temp_dir = tempfile.mkdtemp(prefix="marimo_uploads_")
        safe_filename = os.path.basename(file_obj.name)
        file_path = os.path.join(temp_dir, safe_filename)
        with open(file_path, "wb") as f:
            f.write(file_obj.contents)
        return file_path

    def stack_habitats(image_array, habitats, z_index=None):
        if image_array.ndim >= 3:
            idx = z_index if z_index is not None else image_array.shape[0] // 2
            slice_img = image_array[:, :, idx]
        else:
            slice_img = image_array

        base_norm = ((slice_img - slice_img.min()) / (slice_img.max() - slice_img.min() + 1e-8) * 255).astype(np.uint8)
        base = Image.fromarray(base_norm).convert("RGBA")
    
        alpha = 150
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    
        for i, overlay in enumerate(habitats):
            color = colors[i % len(colors)]
            if overlay.ndim >= 3:
                idx = z_index if z_index is not None else overlay.shape[0] // 2
                slice_overlay = overlay[:, :, idx]
            else:
                slice_overlay = overlay
            
            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            solid_color = Image.new("RGBA", base.size, color + (alpha,))
            mask_img = Image.fromarray((slice_overlay * 255).astype(np.uint8)).convert("L")
            layer.paste(solid_color, (0, 0), mask=mask_img)
            base = Image.alpha_composite(base, layer)
        
        return np.array(base.convert("RGB"))

    return save_to_tmp, stack_habitats


@app.cell
def processing(
    FeaturesExtractor,
    HabitatsExtractor,
    ImageLoader,
    algorithm,
    criterion,
    feature_classes,
    habitats_number,
    habitats_range,
    image_upload,
    mask_upload,
    mo,
    np,
    save_to_tmp,
    selection_mode,
    start_button,
):
    mo.stop(
        not image_upload.value or not mask_upload.value,
        mo.md("**Please upload both image(s) and mask to proceed.**"),
    )

    mo.stop(
        not start_button.value,
        mo.md("**Configure parameters and click 'Start analysis' to begin.**"),
    )

    features_df = None
    habitats_list = None
    img_array = None
    loaded_images = []

    with mo.status.spinner(
        title="Analysis in progress: Extracting habitats and calculating PySERA features..."
    ):
        loader = ImageLoader()

        mask_path = save_to_tmp(mask_upload.value[0])
        mask_array = loader.load_image(mask_path)

        for file_info in image_upload.value:
            img_path = save_to_tmp(file_info)
            loaded_images.append(loader.load_image(img_path))

        if len(loaded_images) > 1:
            stacked_image = np.stack(loaded_images, axis=-1)
        else:
            stacked_image = loaded_images[0]

        img_array = loaded_images[0]

        hab_extractor = HabitatsExtractor()

        if selection_mode.value == "Fixed":
            n_habitats_arg = int(habitats_number.value)
            criterion_arg = None
        else:
            n_habitats_arg = tuple(int(x) for x in habitats_range.value)
            criterion_arg = criterion.value

        extractor_result = hab_extractor.execute(
            image=stacked_image,
            mask=mask_array,
            n_habitats=n_habitats_arg,
            algorithm=algorithm.value,
            criterion=criterion_arg,
        )

        scores_df = getattr(hab_extractor, "scores", None)

        combined_mask = extractor_result.astype(np.uint8)
        habitats_list = [
            (combined_mask == i).astype(np.uint8)
            for i in np.unique(combined_mask)
            if i > 0
        ]

        img_for_sera = (
            np.expand_dims(img_array, axis=0) if img_array.ndim == 2 else img_array
        )
        mask_for_sera = (
            np.expand_dims(combined_mask, axis=0)
            if combined_mask.ndim == 2
            else combined_mask
        )

        prefix_map = {
            "firstorder": "stat",
            "shape": "morph",
            "glcm": "glcm",
            "glrlm": "glrlm",
            "glszm": "glszm",
            "gldm": "ngldm",
            "ngtdm": "ngtdm",
            "moment_invariants": "mi",
            "diagnostics": "diag",
            "gldzm": "gldzm",
            "ivh": "ivh",
            "local_intensity": "local",
        }

        if feature_classes.value:
            selected_cats = [
                prefix_map.get(fc.lower(), fc.lower()) for fc in feature_classes.value
            ]
        else:
            selected_cats = list(prefix_map.values())

        params = {
            "categories": ", ".join(selected_cats),
            "dimensions": "1st, 2D, 2_5D, 3D",
            "extraction_mode": "handcrafted_feature",
        }

        feat_extractor = FeaturesExtractor(params=params)
        features_df = feat_extractor.execute(img_for_sera, mask_for_sera)

    return features_df, habitats_list, img_array, loaded_images, scores_df

@app.cell
def dynamic_slider(img_array, mo):
    slice_slider = None
    if img_array is not None and img_array.ndim >= 3:
        max_z = img_array.shape[0] - 1
        slice_slider = mo.ui.slider(
            start=0,
            stop=max_z,
            value=max_z // 2,
            step=1,
            label="Single layer",
            debounce=True,
        )
    return (slice_slider,)

@app.cell
def show_slider(img_array, mo, slice_slider):
    _out = None
    if img_array is not None:
        _out = mo.vstack([
            mo.md("# Clusterization Results"),
            slice_slider if slice_slider is not None else mo.md("*2D Image*"),
        ])
    _out


@app.cell
def show_image(habitats_list, img_array, mo, slice_slider, stack_habitats):
    _out = None
    if img_array is not None and habitats_list is not None:
        _z_idx = slice_slider.value if slice_slider is not None else None
        _vis_img = stack_habitats(img_array, habitats_list, z_index=_z_idx)
        _out = mo.image(_vis_img, rounded=True, height=400)
    _out


@app.cell
def show_scores(mo, scores_df):
    _out = None
    if scores_df is not None:
        _out = mo.vstack([
            mo.md("## Optimal Habitats Selection Scores"),
            mo.ui.table(scores_df, selection=None),
        ])
    _out


@app.cell
def show_features(features_df, mo):
    _out = None
    if features_df is not None:
        _csv_bytes = features_df.to_csv(index=False).encode("utf-8")
        _download_btn = mo.download(
            data=_csv_bytes,
            filename="habitats_features.csv",
            label="Download CSV",
        )
        _out = mo.vstack([
            mo.md("# Radiomic Features"),
            _download_btn,
            mo.ui.table(features_df, selection=None),
        ])
    _out


# @app.cell
# def visualization(
#     features_df,
#     habitats_list,
#     img_array,
#     mo,
#     slice_slider,
#     stack_habitats,
# ):
#     if img_array is not None and habitats_list is not None and features_df is not None:
    
#         z_idx = slice_slider.value if slice_slider is not None else None
#         vis_img = stack_habitats(img_array, habitats_list, z_index=z_idx)
    
#         csv_bytes = features_df.to_csv(index=False).encode('utf-8')
#         download_btn = mo.download(data=csv_bytes, filename="habitats_features.csv", label="Download CSV")
    
#         out = mo.vstack([
#             mo.md("# Clusterization Results"),
#             slice_slider if slice_slider is not None else mo.md("*2D Image*"),
#             mo.image(vis_img, rounded=True, style={"max-height": "400px"}),
#             mo.md("# Radiomic Features"),
#             download_btn,
#             mo.ui.table(features_df, selection=None)
#         ])
#     else:
#         out = mo.md("*Upload image and mask to get analysis*")
    
#     out



if __name__ == "__main__":
    app.run()
