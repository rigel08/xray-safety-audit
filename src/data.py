"""The two "hospitals".

internal  PneumoniaMNIST: children aged 1 to 5, Guangzhou. Used for training, validation, test.
external  ChestMNIST (NIH ChestX-ray14): mostly adults, USA. "pneumonia" vs "no finding" only.
            pool  = drawn from ChestMNIST's train split; the only external images that may
                    ever be used to adapt a model
            test  = drawn from ChestMNIST's test split; scored, never trained on, never used
                    to choose anything

    python -m src.data        # builds the external subsets and results/data_summary.json
"""
import hashlib
import json
import zipfile
from dataclasses import dataclass

import numpy as np
from medmnist import INFO
from numpy.lib import format as npy_format

from src.config import (CHEST_PNEUMONIA_INDEX, DATA_DIR, DATA_SEED,
                        EXTERNAL_NEGATIVES_PER_POSITIVE, RESULTS_DIR)
from src.download import npz_path

EXTERNAL_SOURCE_SPLIT = {"pool": "train", "test": "test"}


@dataclass
class Split:
    name: str
    images: np.ndarray  # uint8, shape (N, 128, 128)
    labels: np.ndarray  # int64, shape (N,); 1 = pneumonia
    findings: np.ndarray | None = None  # external only: all 14 NIH labels, shape (N, 14)

    def __len__(self):
        return len(self.labels)


def chest_label_names() -> list[str]:
    """NIH finding names in column order, read from medmnist rather than assumed."""
    mapping = INFO["chestmnist"]["label"]
    names = [mapping[str(i)] for i in range(len(mapping))]
    if names.index("pneumonia") != CHEST_PNEUMONIA_INDEX:
        raise ValueError(f"pneumonia is column {names.index('pneumonia')}, "
                         f"config says {CHEST_PNEUMONIA_INDEX}")
    return names


def load_internal(split: str) -> Split:
    """split is 'train', 'val' or 'test' of PneumoniaMNIST."""
    with np.load(npz_path("pneumoniamnist")) as npz:
        images = npz[f"{split}_images"]
        labels = npz[f"{split}_labels"].ravel().astype(np.int64)
    return Split(f"internal_{split}", images, labels)


def read_rows(npz_file, key: str, rows: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Pull selected rows of one array out of an .npz without loading the whole array.

    ChestMNIST's training images are 1.3 GB once decompressed, too much to load casually on an
    8 GB laptop. An .npz is a zip of .npy files, so we read one as a stream, a chunk at a time,
    and keep only the rows we asked for. `rows` must be sorted.
    """
    rows = np.asarray(rows)
    assert np.all(np.diff(rows) > 0), "rows must be sorted and unique"
    with zipfile.ZipFile(npz_file) as archive, archive.open(f"{key}.npy") as stream:
        version = npy_format.read_magic(stream)
        read_header = (npy_format.read_array_header_1_0 if version == (1, 0)
                       else npy_format.read_array_header_2_0)
        shape, fortran_order, dtype = read_header(stream)
        assert not fortran_order
        row_shape = shape[1:]
        row_bytes = int(np.prod(row_shape)) * dtype.itemsize
        out = np.empty((len(rows), *row_shape), dtype=dtype)
        for start in range(0, shape[0], chunk):
            n = min(chunk, shape[0] - start)
            block = np.frombuffer(stream.read(n * row_bytes), dtype).reshape(n, *row_shape)
            lo, hi = np.searchsorted(rows, [start, start + n])
            out[lo:hi] = block[rows[lo:hi] - start]
    return out


def select_external_rows(findings: np.ndarray, rng: np.random.Generator):
    """All pneumonia-positive rows, plus a random sample of rows with no finding at all.
    Rows with other findings but no pneumonia are left out."""
    positives = np.flatnonzero(findings[:, CHEST_PNEUMONIA_INDEX] == 1)
    no_finding = np.flatnonzero(findings.sum(axis=1) == 0)
    n_negative = EXTERNAL_NEGATIVES_PER_POSITIVE * len(positives)
    negatives = rng.choice(no_finding, size=n_negative, replace=False)
    return np.sort(np.concatenate([positives, negatives])), len(positives), len(no_finding)


def external_path(name: str):
    return DATA_DIR / "external" / f"external_{name}.npz"


def build_external(name: str) -> dict:
    """Create data/external/external_<name>.npz and return the counts behind it."""
    source_split = EXTERNAL_SOURCE_SPLIT[name]
    chest = npz_path("chestmnist")
    with np.load(chest) as npz:
        findings = npz[f"{source_split}_labels"]
    seed = [DATA_SEED, list(EXTERNAL_SOURCE_SPLIT).index(name)]
    rows, n_positive, n_no_finding = select_external_rows(findings, np.random.default_rng(seed))
    images = read_rows(chest, f"{source_split}_images", rows)
    selected = findings[rows]
    path = external_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, images=images, findings=selected, source_index=rows,
                        labels=selected[:, CHEST_PNEUMONIA_INDEX].astype(np.int64))
    names = chest_label_names()
    positive_findings = selected[selected[:, CHEST_PNEUMONIA_INDEX] == 1]
    co_findings = {names[i]: int(positive_findings[:, i].sum())
                   for i in range(len(names)) if i != CHEST_PNEUMONIA_INDEX}
    return {
        "chestmnist_split": source_split,
        "images_in_split": int(len(findings)),
        "pneumonia_positive_in_split": int(n_positive),
        "no_finding_in_split": int(n_no_finding),
        "selected_pneumonia": int(n_positive),
        "selected_no_finding": int(len(rows) - n_positive),
        "pneumonia_with_no_other_finding": int((positive_findings.sum(axis=1) == 1).sum()),
        "co_findings_among_pneumonia": co_findings,
    }


def load_external(name: str) -> Split:
    """name is 'pool' or 'test'."""
    if not external_path(name).exists():
        build_external(name)
    with np.load(external_path(name)) as npz:
        return Split(f"external_{name}", npz["images"], npz["labels"], npz["findings"])


def image_hashes(images: np.ndarray) -> list[str]:
    return [hashlib.md5(image.tobytes()).hexdigest() for image in images]


def main():
    summary = {"external_label_column": CHEST_PNEUMONIA_INDEX,
               "external_label_names": chest_label_names(), "internal": {}, "external": {}}
    splits = {}
    for split in ("train", "val", "test"):
        data = load_internal(split)
        splits[data.name] = data
        n_pneumonia = int(data.labels.sum())
        summary["internal"][split] = {"images": len(data), "pneumonia": n_pneumonia,
                                      "normal": len(data) - n_pneumonia}
    with np.load(npz_path("chestmnist")) as npz:  # how common is pneumonia in all of NIH?
        findings = np.concatenate([npz[f"{s}_labels"] for s in ("train", "val", "test")])
    positive = int(findings[:, CHEST_PNEUMONIA_INDEX].sum())
    summary["chestmnist_all_splits"] = {"images": int(len(findings)), "pneumonia": positive,
                                        "prevalence": positive / len(findings)}
    for name in EXTERNAL_SOURCE_SPLIT:
        summary["external"][name] = build_external(name)
        splits[f"external_{name}"] = load_external(name)

    # Leakage check: does any image appear, pixel for pixel, on both sides of a boundary?
    hashes = {name: image_hashes(data.images) for name, data in splits.items()}
    boundaries = [("internal_train", "internal_val"), ("internal_train", "internal_test"),
                  ("internal_val", "internal_test"), ("external_pool", "external_test")]
    summary["exact_duplicate_images"] = {
        f"{a} vs {b}": len(set(hashes[a]) & set(hashes[b])) for a, b in boundaries}
    summary["pixel_intensity"] = {
        name: {"mean": float(data.images.mean()), "std": float(data.images.std())}
        for name, data in splits.items()}

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
