"""Small, headless regression tests for reference-video homography calibration."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "homographygui"))

from correspondences import load_correspondences, load_reference_or_target, save_correspondences
from homography_reference import prepare_reference_top_view, reference_artifact_paths


class ReferenceHomographyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.reference_dir = self.root / "day1" / "03"
        self.target_dir = self.root / "day2" / "03"
        self.reference_dir.mkdir(parents=True)
        self.target_dir.mkdir(parents=True)
        self.reference_video = self.reference_dir / "reference.mp4"
        self.target_video = self.target_dir / "target.mp4"
        self.reference_video.touch()
        self.target_video.touch()
        self.reference_csv = self.reference_dir / "Results/Homography/reference.homography.EmeryOrtho.csv"
        self.reference_top = self.reference_dir / "reference.homography.top.EmeryOrtho.png"
        self.target_csv = self.target_dir / "Results/Homography/target.homography.EmeryOrtho.csv"
        self.target_top = self.target_dir / "target.homography.top.EmeryOrtho.png"
        self.camera = [[20, 30], [40, 50], [60, 70], [80, 90], [100, 110]]
        self.top = [[10, 20], [30, 40], [50, 60], [70, 80], [90, 100]]
        save_correspondences(str(self.reference_csv), self.camera, self.top)
        image = np.arange(180, dtype=np.uint8).reshape(10, 6, 3)
        self.assertTrue(cv2.imwrite(str(self.reference_top), image))

    def test_reference_path_resolution(self):
        csv_path, top_path = reference_artifact_paths(str(self.reference_video), "EmeryOrtho")
        self.assertEqual(Path(csv_path), self.reference_csv)
        self.assertEqual(Path(top_path), self.reference_top)

    def test_missing_target_top_is_copied_and_reference_is_not_modified(self):
        csv_path = prepare_reference_top_view(str(self.reference_video), str(self.target_video),
                                              "EmeryOrtho", str(self.target_top))
        self.assertEqual(csv_path, str(self.reference_csv))
        self.assertEqual(self.target_top.read_bytes(), self.reference_top.read_bytes())
        points1, points2, seeded = load_reference_or_target(str(self.reference_csv), str(self.target_csv))
        self.assertTrue(seeded)
        self.assertEqual(points1, self.camera)
        self.assertEqual(points2, self.top)
        updated = [[v + 7 for v in point] for point in points1]
        save_correspondences(str(self.target_csv), updated, points2)
        original_camera, original_top = load_correspondences(str(self.reference_csv))
        self.assertEqual(original_camera, self.camera)
        self.assertEqual(original_top, self.top)

    def test_existing_identical_top_is_accepted(self):
        # Pixel-equivalent PNGs are accepted even if their byte encoding differs.
        image = cv2.imread(str(self.reference_top))
        self.assertTrue(cv2.imwrite(str(self.target_top), image, [cv2.IMWRITE_PNG_COMPRESSION, 9]))
        csv_path = prepare_reference_top_view(str(self.reference_video), str(self.target_video),
                                              "EmeryOrtho", str(self.target_top))
        self.assertEqual(csv_path, str(self.reference_csv))

    def test_mismatched_top_is_rejected_without_overwrite(self):
        cv2.imwrite(str(self.target_top), np.zeros((7, 6, 3), dtype=np.uint8))
        before = self.target_top.read_bytes()
        with self.assertRaisesRegex(ValueError, "top-view PNG differs"):
            prepare_reference_top_view(str(self.reference_video), str(self.target_video),
                                       "EmeryOrtho", str(self.target_top))
        self.assertEqual(self.target_top.read_bytes(), before)

    def test_resuming_subset_preserves_reference_top_points(self):
        save_correspondences(str(self.target_csv), self.camera[1:], self.top[1:])
        points1, points2, seeded = load_reference_or_target(str(self.reference_csv), str(self.target_csv))
        self.assertFalse(seeded)
        self.assertEqual(points1, self.camera[1:])
        self.assertEqual(points2, self.top[1:])

    def test_resume_rejects_incompatible_target_coordinates(self):
        changed_top = [point.copy() for point in self.top]
        changed_top[0][0] += 2
        save_correspondences(str(self.target_csv), self.camera, changed_top)
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_reference_or_target(str(self.reference_csv), str(self.target_csv))

    def test_same_video_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be different"):
            prepare_reference_top_view(str(self.reference_video), str(self.reference_video),
                                       "EmeryOrtho", str(self.reference_top))



if __name__ == "__main__":
    unittest.main()
