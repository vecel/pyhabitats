import logging
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from config import Config
from matplotlib.colors import ListedColormap
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    rand_score,
)
from tqdm import tqdm

from pyhabitats.habitats_extractor import HabitatsExtractor
from pyhabitats.image_loader import ImageLoader
from pyhabitats.preprocessing import ImageProcessor

logging.getLogger().setLevel(logging.ERROR)


HABITAT_CMAP = ListedColormap([
    "#000000",
    "#E69F00",  
    "#56B4E9",  
    "#009E73",  
    "#CC79A7",  
    "#D55E00",  
    "#F0E442",  
    "#0072B2",  
])

def run(
    ids: list[int],
    config: Config,
    image_path_resolver: Callable[[int], str],
    mask_path_resolver: Callable[[int], str],
    preprocessing: Callable[[np.ndarray, np.ndarray], np.ndarray]
) -> dict:
    loader = ImageLoader()
    extractor = HabitatsExtractor()

    results = {}

    for id in ids:
        image_path = image_path_resolver(id)
        mask_path = mask_path_resolver(id)

        try:
            image = loader.load_image(image_path)
            mask = loader.load_image(mask_path, is_mask=True)
        except:
            continue

        reference = mask.copy()
        mask[mask > 0] = 1

        processed = preprocessing(image, mask) if preprocessing is not None else image

        n_habitats = config.k_range
        random_state = config.random_state
        kwargs = config.kwargs if config.kwargs is not None else {}

        for algorithm, criterion in config.methods:
            start_time = time.perf_counter()
            habitats = extractor.execute(
                processed,
                mask,
                n_habitats,
                algorithm,
                criterion,
                random_state,
                **kwargs,
            )
            end_time = time.perf_counter()

            elapsed = round(end_time - start_time, 2)

            labels_true = reference[reference > 0].ravel()
            labels_pred = habitats[habitats > 0].ravel()
            ri = rand_score(labels_true, labels_pred)
            ari = adjusted_rand_score(labels_true, labels_pred)
            homogenity = homogeneity_score(labels_true, labels_pred)
            completness = completeness_score(labels_true, labels_pred)

            results[(id, algorithm, criterion, "k")] = extractor.scores["k"].iloc[0]
            results[(id, algorithm, criterion, "ri")] = ri
            results[(id, algorithm, criterion, "ari")] = ari
            results[(id, algorithm, criterion, "homogenity")] = homogenity
            results[(id, algorithm, criterion, "completness")] = completness
            results[(id, algorithm, criterion, "time")] = elapsed

    return results


def _standarize(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    processor = ImageProcessor()
    result = processor.standardize(image, mask)
    return result


def _simple_movig_window(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    features = ["firstorder_entropy", *sorted(ImageProcessor.NGTDM_FEATURES)]
    processor = ImageProcessor()

    result = processor.standardize(image, mask)
    result = processor.moving_window(image, mask, features, index=[0, 1])
    return result


PREPROCESSINGS = {
    "standardize-only": _standarize,
    "simple-moving-window": _simple_movig_window,
}

def make_chunks(ids: list[int], chunk_size: int) -> list:
    return [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]

def process_chunk(
    ids: list[int],
    config: Config,
    root: Path,
    preprocessing_mode: str
) -> dict:
    preprocessing = PREPROCESSINGS[preprocessing_mode]

    return run(
        ids,
        config,
        lambda id: (
            f"{root}/data/brats/images/BraTS20_Training_{id + 1:03d}"
        ),
        lambda id: (
            f"{root}/data/brats/masks/BraTS20_Training_{id + 1:03d}_seg.nii"
        ),
        preprocessing
    )

if __name__ == "__main__":
    n_workers = 8
    n_patients = 369
    ids = list(range(n_patients))

    chunks = make_chunks(ids, chunk_size=50)

    config = Config(
        methods=[("kmeans", "calinski-harabasz")], k_range=(2, 5)
    )

    script_dir = Path(__file__).resolve()
    root = script_dir.parent.parent.parent

    result: dict = {}
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [
            executor.submit(process_chunk, chunk, config, root, "standardize")
            for chunk in chunks
        ]
        with tqdm(total=len(futures), desc="Processing chunks", unit="chunk") as pbar:
            for future in as_completed(futures):
                chunk_result = future.result()
                result.update(chunk_result)
                pbar.update(1)

    series = pd.Series(result)
    series.index.names = ["id", "algorithm", "criterion", "metric"]
    df = series.unstack(level=["algorithm", "criterion", "metric"])
    df = df.droplevel("criterion", axis=1)
    df = df.droplevel("algorithm", axis=1)

    df = df.astype({
        "k": int,
        "ari": np.float32,
        "homogenity": np.float32,
        "completness": np.float32,
        "time": np.float32,
    })

    output_path = root / "benchmarks/results/kmeans-calinski-harabasz.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path)
