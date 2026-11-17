"""Resolve a reference video's fixed top-view correspondence coordinate system.

The reference video is an identifier; its ``Results/Homography`` CSV and
``.homography.top.<TopView>.png`` are the required calibration artifacts.
The target still writes its own calibration under its own video stem.
"""
import os
import shutil


def reference_artifact_paths(reference_video, top_view):
    """Return the reference CSV and top-view PNG using Transplan's naming scheme."""
    reference_video = os.path.abspath(os.path.expanduser(reference_video))
    directory, basename = os.path.split(reference_video)
    stem, extension = os.path.splitext(basename)
    if not stem or not extension:
        raise ValueError("--HomographyReferenceVideo must be a video path with an extension")
    csv_path = os.path.join(directory, "Results", "Homography",
                            "{}.homography.{}.csv".format(stem, top_view))
    top_path = os.path.join(directory,
                            "{}.homography.top.{}.png".format(stem, top_view))
    return csv_path, top_path


def prepare_reference_top_view(reference_video, target_video, top_view, target_top_path):
    """Ensure the target uses the SAME top-view pixels as the reference.

    If the target image is missing, copy the reference PNG. If it exists,
    verify equal decoded pixel arrays (different PNG compression is allowed).
    Never silently overwrite a different target top view.
    """
    reference_video = os.path.abspath(os.path.expanduser(reference_video))
    target_video = os.path.abspath(os.path.expanduser(target_video))
    if reference_video == target_video:
        raise ValueError("Reference and target videos must be different")
    csv_path, top_path = reference_artifact_paths(reference_video, top_view)
    for path, description in ((csv_path, "correspondence CSV"), (top_path, "top-view PNG")):
        if not os.path.isfile(path):
            raise FileNotFoundError("Reference {} not found: {}".format(description, path))
    if not os.path.isfile(reference_video):
        raise FileNotFoundError("Reference video not found: {}".format(reference_video))
    if os.path.isfile(target_top_path):
        import cv2
        import numpy as np
        ref = cv2.imread(top_path, cv2.IMREAD_UNCHANGED)
        target = cv2.imread(target_top_path, cv2.IMREAD_UNCHANGED)
        if ref is None or target is None:
            raise ValueError("Cannot read top-view image(s): {} and {}".format(top_path, target_top_path))
        if not np.array_equal(ref, target):
            raise ValueError(
                "The target top-view PNG differs from the reference top view. "
                "The reference CSV's top-view pixel coordinates cannot safely be reused. "
                "Use the SAME top-view image for both calibrations (back up or move the "
                "target PNG first), or select a compatible reference video.\n"
                "Reference: {}\nTarget: {}".format(top_path, target_top_path)
            )
    else:
        os.makedirs(os.path.dirname(os.path.abspath(target_top_path)), exist_ok=True)
        shutil.copy2(top_path, target_top_path)
        print("Copied reference top view to target: {}".format(target_top_path))
    return csv_path
