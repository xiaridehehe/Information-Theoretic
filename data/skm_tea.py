"""Read the converted SKM-TEA workbook and its four-label schema."""
import ast
from pathlib import Path

from openpyxl import load_workbook


DEFAULT_ROOT = Path("runs/skm-tea-echo1-four")
METADATA_FILENAME = "SKM-TEA_Echo1_Metadata.xlsx"
DISEASE_NAMES = {
    "meniscal": "Meniscal Injury",
    "ligament": "Ligament Injury",
    "cartilage": "Cartilage Lesion",
    "effusion": "Effusion",
}


def read_skm_tea(metadata, *, include_labels=True):
    book = load_workbook(metadata, read_only=True, data_only=True)
    try:
        diseases = ()
        if include_labels:
            mapping = list(book["Output order"].values)[1:]
            codes = [code for _, code in mapping]
            if [index for index, _ in mapping] != list(range(len(DISEASE_NAMES))) or set(codes) != DISEASE_NAMES.keys():
                raise ValueError("SKM-TEA metadata must have all four labels with an explicit output order")
            diseases = tuple(DISEASE_NAMES[code] for code in codes)
        rows = iter(book["Metadata"].values)
        headers = next(rows)
        splits = {"train": [], "test": []}
        seen = set()
        for values in rows:
            row = dict(zip(headers, values))
            scan = str(row["Patient ID"]).strip()
            division = row["Division"]
            if scan in seen or division not in splits:
                raise ValueError(f"Invalid SKM-TEA metadata for {scan}")
            if include_labels:
                target = ast.literal_eval(row["Label"])
                if len(target) != len(diseases) or any(value not in (0, 1) for value in target):
                    raise ValueError(f"Invalid SKM-TEA label for {scan}")
                row["target"] = list(map(float, target))
            seen.add(scan)
            splits[division].append(row)
        if not splits["train"] or (include_labels and not splits["test"]):
            raise ValueError("Training records are required, and labeled runs also require test records")
        return splits["train"], splits["test"], diseases
    finally:
        book.close()
