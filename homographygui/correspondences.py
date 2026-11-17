"""Read/write Transplan's original four-column homography correspondence CSVs.

The coordinates are stored in the *original image pixel coordinates*, not
coordinates of the scaled GUI viewport.
"""
import csv
from collections import Counter
import math
import os


def load_correspondences(path):
    """Return (street_points, top_points), with no limit on the row count."""
    if not os.path.isfile(path):
        return [], []

    street, top = [], []
    with open(path, newline="") as f:
        for line, row in enumerate(csv.reader(f), start=1):
            if not row or all(not field.strip() for field in row):
                continue
            if len(row) != 4:
                raise ValueError("Correspondence CSV line {} has {} columns, expected 4".format(line, len(row)))
            try:
                coords = [float(value) for value in row]
            except ValueError:
                raise ValueError("Correspondence CSV line {} contains nonnumeric values".format(line))
            if not all(math.isfinite(value) for value in coords):
                raise ValueError("Correspondence CSV line {} contains NaN/infinite values".format(line))
            street.append(coords[:2])
            top.append(coords[2:])
    return street, top


def save_correspondences(path, street, top):
    """Write the same four-column format; reject incomplete pairs."""
    if len(street) != len(top):
        raise ValueError("Each street-view point must have one top-view point")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        for a, b in zip(street, top):
            writer.writerow([a[0], a[1], b[0], b[1]])


def load_reference_or_target(reference_csv_path, target_csv_path):
    """Load reference points or resume an existing target calibration safely.

    A saved target may contain a subset of the reference points (some landmarks
    might be invisible after a camera shift), but its top pixels must come
    unchanged from the reference. Returns (street, top, seeded_from_reference).
    """
    if not os.path.isfile(reference_csv_path):
        raise FileNotFoundError("Reference correspondence CSV not found: {}".format(reference_csv_path))
    reference_street, reference_top = load_correspondences(reference_csv_path)
    if len(reference_top) < 4:
        raise ValueError("Reference CSV needs at least four complete correspondences")
    if not os.path.isfile(target_csv_path):
        return reference_street, reference_top, True

    target_street, target_top = load_correspondences(target_csv_path)
    if len(target_top) < 4:
        raise ValueError("Existing target CSV contains fewer than four pairs")
    # Counter also prevents duplicate reference landmarks being reused more times
    # than they occurred in the original CSV.
    available = Counter(tuple(point) for point in reference_top)
    for number, point in enumerate(target_top, 1):
        key = tuple(point)
        if available[key] <= 0:
            raise ValueError(
                "Existing target CSV top-view point #{} ({}) does not match any "
                "unused point from the reference CSV. Back up/remove the target "
                "CSV if you want to start from the reference instead.".format(number, point)
            )
        available[key] -= 1
    return target_street, target_top, False
