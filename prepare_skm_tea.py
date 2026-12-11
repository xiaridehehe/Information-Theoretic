"""Convert SKM-TEA echo 1 to the existing three-view NPY data interface."""
import argparse
import ast
import itertools
from pathlib import Path
import tarfile

import numpy as np
from openpyxl import Workbook, load_workbook
import pydicom


LABELS = ("meniscal", "ligament", "cartilage", "effusion")


def load_echo(archive):
    series = {}
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            if not member.isfile() or not member.name.lower().endswith(".dcm"):
                continue
            image = pydicom.dcmread(bundle.extractfile(member))
            description = str(image.get("SeriesDescription", "")).lower()
            if int(image.get("EchoNumbers", 0)) == 1 and "dess" in description and "map" not in description:
                series.setdefault(image.SeriesInstanceUID, []).append(image)
    if len(series) != 1 or len(next(iter(series.values()))) < 2:
        raise ValueError(f"{archive}: expected one diagnostic DESS echo 1 series")
    images = next(iter(series.values()))
    orientation = np.asarray(images[0].ImageOrientationPatient, dtype=float)
    column, row = orientation.reshape(2, 3)
    normal = np.cross(column, row)
    images.sort(key=lambda image: np.dot(np.asarray(image.ImagePositionPatient, float), normal))
    positions = np.asarray([image.ImagePositionPatient for image in images], dtype=float)
    spacing = np.asarray(images[0].PixelSpacing, dtype=float)
    slice_step = (positions[-1] - positions[0]) / (len(images) - 1)
    if (np.dot(slice_step, normal) <= 0
            or not np.allclose(np.diff(positions, axis=0), slice_step, atol=0.02)
            or any(not np.allclose(image.ImageOrientationPatient, orientation, atol=1e-4)
                   or not np.allclose(image.PixelSpacing, spacing) for image in images)):
        raise ValueError(f"{archive}: inconsistent DICOM geometry")
    volume = np.stack([image.pixel_array.astype(np.float32)
                       * float(image.get("RescaleSlope", 1))
                       + float(image.get("RescaleIntercept", 0)) for image in images])
    basis = np.column_stack((slice_step, row * spacing[0], column * spacing[1]))
    return volume, basis


def resample(volume, inverse, lower, shape, spacing):
    rows, columns = np.indices(shape[1:], dtype=np.float32) * spacing
    grid = (inverse[:, 1, None, None] * rows +
            inverse[:, 2, None, None] * columns)
    origin = inverse @ lower
    result = np.empty(shape, dtype=np.float32)
    last = np.asarray(volume.shape)[:, None, None] - 1
    for index, plane in enumerate(result):
        source = grid + (origin + inverse[:, 0] * (index * spacing))[:, None, None]
        inside = ((source >= 0) & (source <= last)).all(axis=0)
        source = np.clip(source, 0, last)
        start = source.astype(np.intp)
        end = np.minimum(start + 1, last)
        fraction = source - start
        plane.fill(0)
        for corner in itertools.product((0, 1), repeat=3):
            sample = tuple((end if high else start)[axis] for axis, high in enumerate(corner))
            weights = [fraction[axis] if high else 1 - fraction[axis]
                       for axis, high in enumerate(corner)]
            plane += volume[sample] * weights[0] * weights[1] * weights[2]
        plane[~inside] = 0
    return result


def make_views(volume, basis, spacing):
    # The output grid is aligned to the DICOM patient axes (left, posterior, superior).
    corners = np.asarray(list(itertools.product(*[(0, length - 1) for length in volume.shape])))
    bounds = corners @ basis.T
    lower = bounds.min(axis=0)
    shape = tuple(np.ceil((bounds.max(axis=0) - lower) / spacing).astype(int) + 1)
    inverse = np.linalg.inv(basis)
    canonical = resample(volume, inverse, lower, shape, spacing)
    positive = canonical[canonical > 0]
    if not positive.size or not np.isfinite(canonical).all():
        raise ValueError("Empty or nonfinite echo 1 volume")
    upper = np.percentile(positive, 99.5)
    canonical = np.rint(np.clip(canonical / upper, 0, 1) * 255).astype(np.uint8)
    return {
        "ax": canonical.transpose(2, 1, 0),
        "sag": canonical.transpose(0, 2, 1),
        "cor": canonical.transpose(1, 2, 0),
    }


def read_cases(root, metadata):
    book = load_workbook(metadata, read_only=True, data_only=True)
    cases = {}
    try:
        rows = iter(book.active.values)
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            if row["Patient ID"] is None:
                continue
            scan = str(row["Patient ID"]).strip()
            target = ast.literal_eval(row["Label"])
            split = str(row["Division"]).strip().lower()
            if (scan in cases or split not in ("train", "test")
                    or len(target) != len(LABELS) or any(value not in (0, 1) for value in target)):
                raise ValueError(f"Invalid metadata for {scan}")
            archive = root / row["DICOM_Directory"]
            if not archive.is_file():
                raise FileNotFoundError(archive)
            cases[scan] = (split, archive, target)
    finally:
        book.close()
    if not {"train", "test"}.issubset({case[0] for case in cases.values()}):
        raise ValueError("Workbook must contain train and test records")
    return cases


def write_metadata(path, rows, labels):
    book = Workbook(write_only=True)
    sheet = book.create_sheet("Metadata")
    sheet.append(("Patient ID", "Division", "Label", "ax_DICOM_Directory",
                  "sag_DICOM_Directory", "cor_DICOM_Directory"))
    for row in rows:
        sheet.append(row)
    mapping = book.create_sheet("Output order")
    mapping.append(("Output index", "SKM-TEA label"))
    for index, label in enumerate(labels):
        mapping.append((index, label))
    book.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", choices=LABELS, nargs="+", default=LABELS)
    parser.add_argument("--spacing", type=float, default=0.8)
    parser.add_argument("--max-slices", type=int, help="Uniformly sample up to this many slices per view")
    parser.add_argument("--check-scan", help="Decode and validate one scan without writing output")
    args = parser.parse_args()
    if len(args.labels) not in (3, 4) or len(set(args.labels)) != len(args.labels):
        parser.error("choose three or four distinct labels")
    if not np.isfinite(args.spacing) or args.spacing <= 0:
        parser.error("spacing must be positive and finite")
    if args.max_slices is not None and args.max_slices < 2:
        parser.error("--max-slices must be at least 2")
    metadata = args.metadata or args.data_root / "SKM-TEA_Multilabel_Metadata.xlsx"
    cases = read_cases(args.data_root, metadata)
    if args.check_scan:
        volume, basis = load_echo(cases[args.check_scan][1])
        views = make_views(volume, basis, args.spacing)
        print(f"{args.check_scan}: source {volume.shape}, views "
              f"{ {name: view.shape for name, view in views.items()} }")
        return

    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for scan, (split, archive, target) in cases.items():
        volume, basis = load_echo(archive)
        views = make_views(volume, basis, args.spacing)
        paths = []
        for name, view in views.items():
            if args.max_slices and len(view) > args.max_slices:
                view = view[np.linspace(0, len(view) - 1, args.max_slices).round().astype(int)]
            path = f"{scan}_{name}.npy"
            np.save(args.output / path, view, allow_pickle=False)
            paths.append(path)
        labels = [target[LABELS.index(label)] for label in args.labels]
        rows.append((scan, split, str(labels), *paths))
        print(f"{scan}: {split}", flush=True)
    write_metadata(args.output / "SKM-TEA_Echo1_Metadata.xlsx", rows, args.labels)


if __name__ == "__main__":
    main()
