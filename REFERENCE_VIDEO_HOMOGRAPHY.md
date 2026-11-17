# Recalibrating a moved fixed camera using a reference video

Run this **from the modified `updated_homography` branch**:

```bash
python main.py \
  --Dataset /path/to/target/video/directory \
  --Video /path/to/target/video/directory/target.mp4 \
  --TopView EmeryOrtho \
  --HomographyGUI \
  --HomographyReferenceVideo /path/to/reference/video/directory/reference.mp4 \
  --Frame 10
```

The reference directory must contain:

```text
reference.mp4
reference.homography.top.EmeryOrtho.png
Results/Homography/reference.homography.EmeryOrtho.csv
```

Transplan uses the reference CSV's top-view points **without changing their coordinates**. Its original camera points are just starting guesses. Drag the yellow camera markers onto the corresponding locations in the **target** frame. The cyan top-view markers are locked. Use **Actions → Remove pair by number** for landmarks that have disappeared. Four or more well-spread, noncollinear pairs are required; more is better. Confirm that the preview overlay aligns before using the homography for tracking/reprojection.

The target gets its own `Results/Homography/target.homography.EmeryOrtho.csv`, `.npy`, and `.txt`. The reference files are not modified. If the target CSV already exists and its top points match a subset of the reference top points, it is resumed; otherwise the GUI refuses to save, and you must back up/move the conflicting target CSV first. Ordinary GUI mode (without `--HomographyReferenceVideo`) continues to work as before. As before, pre-existing target outputs get `.bak` backups on the first edit.

**Top-view safety:** If the target's top-view PNG is missing, Transplan copies the reference PNG into the target directory. If it exists and its decoded pixels differ from the reference, Transplan stops rather than applying top-view coordinates to the wrong image. If necessary, back up/move the target PNG first, but only if you truly intend to use the reference top-view image. The two videos can be in different directories; the paths above are resolved from the **reference video** and **target `--Dataset`** respectively.

**Coordinate domain:** Camera CSV coordinates remain RAW image pixels. The normal GUI backend applies the **target camera's** configured lens calibration before solving and saves its usual `.npy.calibration.json` sidecar. If the camera's optics changed (zoom/intrinsics), supply an appropriate `--HomographyIntrinsics` for the target.

**Scope:** One homography for the entire target recording. An additional mechanism is needed if a camera moves during the same recording. Automatic feature-based transfer of camera landmarks is not included in this patch; the operator reviews/repositions the inherited image points.

**Headless tests:**

```bash
python -m unittest discover -s tests -p 'test_reference_homography.py' -v
python -m compileall -q Homography.py homography_reference.py homographygui main.py
```
