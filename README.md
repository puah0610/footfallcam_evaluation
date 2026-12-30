# FootfallCam AI Evaluation — Staff Identification & Tracking

Zero-training, shirt-color-invariant, rotation-invariant computer vision pipeline to identify **when** a staff member wearing the FootfallCam 3-slot (`Ш`) chest badge is present (Task 1) and **where** they are located `(x, y)` in every frame (Task 2, Bonus).

## Quick Start (Run on Any Unseen Test Video)

```bash
pip install -r requirements.txt
python detect_staff.py sample.mp4 --output-dir output --save-video
```

To run on a new test video on the spot:

```bash
python detect_staff.py path/to/new_test.mp4 --output-dir output_new --save-video
```

## Outputs

| File | Description |
| --- | --- |
| `output/detections.csv` | Per-frame `staff_present`, `track_id`, `staff_x`, `staff_y`, bounding box, `tag_visible`, `tag_x`, `tag_y`, `tag_score`, `tag_comb`, `tag_angle` |
| `output/summary.json` | Compressed frame ranges, tracklet summaries, skipped flicker frames, runtime stats |
| `output/annotated_sample.mp4` | Video annotated with staff bounding box, trajectory trail, `(x, y)` centroid, and magenta badge box |
| `output/fig1_badge_and_comb.png` | Synthetic `Ш` template, real tag detections, 4-way isolation rejection, and 1D comb profiles |
| `output/fig2_trajectory_and_timeline.png` | Overhead trajectory heatmap + full 1,341-frame timeline & corridor Y-position trace |
| `output/fig3_sample_detections.png` | Sample verified detections across both shirt colors and walking directions |
| `FootfallCam_AI_Evaluation_Report.pdf` | 2-page documentation report summarizing method, findings, metrics, and scaling roadmap |

## Key Pipeline Stages (`detect_staff.py`)

1. **Robust Background Model**: Temporal median across evenly sampled frames (automatically skipping dark/corrupted flicker frames such as `F1300–F1303`).
2. **Motion-Segmented Foreground Blobs**: Euclidean RGB distance (`||I − bg||₂ > 34`) is intersected with a cleaned 4-frame temporal motion mask (`|gray(t) − gray(t−4)| > 14`, opened `3×3`, dilated `7×7`) with no hardcoded corridor coordinates. Static desks, chairs, jackets left on chairs, and seated workers drop out so they cannot merge with or steal a walking person's track.
3. **Two-Stage Shirt-Invariant, Rotation-Invariant Badge Detector**:
   - *Stage 1 (Proposal)*: Multi-scale (`13×6`, `15×7`), 360° (`20°` step) interior `Ш`-glyph ZNCC (`TM_CCOEFF_NORMED`) strictly inside moving foreground blobs. No outer shirt pixels are included, making it invariant to white, black, green, or any shirt color.
   - *Stage 2 (Geometric Verification)*: Canonical un-rotated patch checks 4-peak / 3-valley detrended comb correlation (`comb ≥ 0.65`), exact valley count (`== 3`), 4-sided spatial isolation (`iso_tb ≥ 1.35`, `iso_lr ≥ 1.25`, `std_mid/std_lr ≥ 1.15` — rejecting zebra/striped shirts and chair slats), backbone polarity (`tb ≥ 0.45`), and physical contrast (`std ≥ 12`, `valley_depth ≥ 14`).
4. **Velocity-First Tracking & Temporal Consensus**: Velocity-predicted centroid + IoU tracker links detections into tracklets (reducing the IoU bonus when moving at `speed ≥ 2 px/frame` and penalizing sudden tiny-fragment drops to prevent ID switches). Only tracklets with repeated, spatially moving badge hits (`tag_spread ≥ 18 px` and `≥ 3` hits or `≥ 2` strong hits) are promoted to `STAFF`, preserving `(x, y)` continuity even when the chest tag temporarily faces away or passes beneath the fisheye nadir.

## CLI Options

- `--output-dir`: Output directory (default: `output`)
- `--save-video`: Render annotated MP4 video
- `--diff-thresh`: Background color difference threshold (default: `34.0`)
- `--min-comb`: Minimum 3-slot comb correlation threshold (default: `0.65`)
- `--angle-step`: Rotation step in degrees across `0–360°` (default: `20`)

## Summary Results on `sample.mp4`

- **Video**: `960×720`, `25 FPS`, `1,341 frames` (`53.64 s`)
- **Staff-present frames (Task 1)**: `729 frames` across 22 motion-tracked segments (`F218–F545` white-shirt pass, `F787–F1241` black-top passes; stationary outfit-change pause `F546–F786` is dropped by the motion mask)
- **Direct tag-visible hits**: `61 frames` (`61/61 = 100.0%` visually verified precision)
- **Frame-level vs. visual ground truth (`F218–F1256`, 1,039 frames)**:
  - Full clip (incl. stationary pause): Precision `100.00%` (`0 FP`), Recall `70.16%`, F1 `82.47%`, Accuracy `76.88%`
  - Walking-only intervals (excl. `F546–F786`): Precision `100.00%` (`0 FP`), Recall `91.35%`, F1 `95.48%`
- **Flicker frames skipped**: `F1300–F1303`
- **CPU Runtime**: `81.4 s` (`16.5 FPS`, zero GPU required)
