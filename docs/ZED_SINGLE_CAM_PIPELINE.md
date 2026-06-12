# ZED single-camera data pipeline

This branch adapts the PhysTwin data-processing pipeline to **single-camera
ZED HD2K (2208×1242) recordings** of a hand manipulating a soft object
(reference object: a sloth plush, recorded as `data/zed_511/*.svo2`).

The upstream pipeline assumes:

- 3 calibrated cameras
- A relatively low resolution per camera
- All tracked objects visible at **frame 0**
- A world coordinate frame where the ground is at `Z=0` and objects sit at `Z<0`

Each of those assumptions breaks for our ZED captures. The changes below
make the existing scripts handle the single-camera case without forking
the upstream behaviour for multi-camera reference cases.

## End-to-end command sequence

After dropping a `.svo2` file in `data/zed_511/`:

```bash
# 0. SVO → PhysTwin directory layout. Needs pyzed.sl from /usr/bin/python3
#    (none of the conda envs ship pyzed).
/usr/bin/python3 data_process/svo_to_phystwin.py \
  --svo_path data/zed_511/HD2K_xxx.svo2 \
  --case_name CASE --output_dir data/different_types

# Activate the env that owns groundingdino + sam2 + cotracker + open3d.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate neuvox
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$CONDA_PREFIX/lib

# 1. GroundedSAM-2 mask. Pick --ann_frame_idx where every object is visible.
python data_process/segment.py \
  --base_path data/different_types --case_name CASE \
  --TEXT_PROMPT "sloth plush.hand" \
  --ann_frame_idx 30 --box_threshold 0.30 --text_threshold 0.25

# 2. CoTracker. Same query frame as segment, 5000 points is the OOM-safe max.
python data_process/dense_track.py \
  --base_path data/different_types --case_name CASE \
  --query_frame_idx 30 --num_queries 5000

# 3. Lift to 3D (depth → world pcd).
PHYSTWIN_NO_VIS=1 python data_process/data_process_pcd.py \
  --base_path data/different_types --case_name CASE

# 4. Mask post-processing. Looser outlier removal for HD2K single-cam.
PHYSTWIN_NO_VIS=1 python data_process/data_process_mask.py \
  --base_path data/different_types --case_name CASE --controller_name hand

# 5. Track filtering. Same query frame, looser neighbour / visibility filter.
PHYSTWIN_NO_VIS=1 \
  PHYSTWIN_MOTION_NEIGHBOR_DIST=0.04 \
  PHYSTWIN_MOTION_MIN_NEIGHBORS=2 \
  PHYSTWIN_CTRL_VIS_FRAC=0.6 \
  python data_process/data_process_track.py \
    --base_path data/different_types --case_name CASE --query_frame_idx 30

# 6. Final volume sampling → final_data.{pkl,mp4} + final_pcd.mp4.
python data_process/data_process_sample.py \
  --base_path data/different_types --case_name CASE
```

## What changed and why

### `data_process/svo_to_phystwin.py` (new)

Decodes a `.svo2` file using `pyzed.sl` (NEURAL depth, mm units), writes
`color/0/<i>.png`, `depth/0/<i>.npy` (uint16 mm), `color/0.mp4`,
`metadata.json` and a single-camera `calibrate.pkl` containing
`[np.eye(4)]`.

### `data_process/test_grounding.py` (new)

One-shot GroundingDINO probe on a single PNG so you can tune
`--prompt / --box_threshold / --text_threshold` before committing to a
full video segmentation. Loads the system-installed
`groundingdino` (not the in-tree `Grounded-SAM-2/grounding_dino`, which
doesn't ship a compiled CUDA `_C` extension).

### `data_process/segment.py` & `data_process/segment_util_video.py`

- Added `--ann_frame_idx`, `--box_threshold`, `--text_threshold`,
  `--nms_iou` and made `segment.py` quote `TEXT_PROMPT` (so multi-word
  prompts like `"sloth plush.hand"` survive the `os.system` shell).
- `segment_util_video.py` now runs SAM2 propagation **both forward and
  backward** from `ann_frame_idx`, so frames before the annotation frame
  are also covered.
- Added a **per-label NMS pass** after GroundingDINO: overlapping boxes
  with the same label are deduplicated (keep highest confidence). This
  fixes the case where DINO returns 2 overlapping `sloth plush` boxes
  and downstream code (`data_process_mask.py:168`) crashes via
  `pdb.set_trace()` on "more than one object".
- Replaced two `supervision` API calls (`ImageSink`, `stride=` argument
  to `get_video_frames_generator`) that don't exist in `supervision==0.6`.

### `data_process/dense_track.py`

- `num_cam` is now derived from `glob(depth/*)` instead of being hard-coded
  to `3`.
- Added `--query_frame_idx` (the frame whose mask is used to pick the
  5000 CoTracker queries). When non-zero, the script runs the online
  cotracker **twice** — once forward on the original video, once
  forward on the time-reversed video — and stitches the result, so
  frames before `query_frame_idx` are also tracked. (Offline cotracker
  OOMs on HD2K + 5000 queries + 200 frames.)
- Added `--num_queries` (default 5000) as an explicit knob in case
  even online tracking OOMs on very long sequences.

### `data_process/data_process_mask.py`

- Outlier removal `nb_points=40, radius=0.01` is right for 3-cam low-res
  inputs but eats roughly **half** of the silhouette in HD2K single-cam
  data (every pixel on the object boundary has a neighbour at floor
  depth, which is >1 cm away in 3D). Both parameters are now overridable
  via env (`PHYSTWIN_OUTLIER_NB_POINTS`, `PHYSTWIN_OUTLIER_RADIUS`),
  with defaults relaxed to `nb_points=10`. On `zed_511_1` this drops
  the "stripped" fraction from 43% → 0.4%.
- Added a `PHYSTWIN_NO_VIS=1` env switch that skips the o3d preview
  window — the per-frame `vis.create_window() / poll_events()` calls
  are slow and hang on headless setups.
- The script no longer crashes when `processed_masks[t][...]` is empty
  for a given frame (frames where the hand hasn't appeared yet):
  `remove_radius_outlier` is guarded against an empty pcd, and missing
  controller pixels just give an empty mask instead of a KDTreeFlann
  warning.

### `data_process/data_process_track.py`

- Added `--query_frame_idx`. The semantic classification of each track
  as `object` vs `controller` now uses the **query-frame** mask instead
  of frame 0, matching the frame the queries were sampled from.
- The "controller must be visible in every frame" filter
  (`np.prod(controller_visibilities, axis=0)`) was vacuously zero for
  `zed_511_1/4/5` (no hand at frame 0). Replaced with a fractional
  threshold `PHYSTWIN_CTRL_VIS_FRAC` (default `0.8`) computed over
  `[query_frame_idx:]` only.
- Per-frame neighbour-consistency parameters are also exposed:
  `PHYSTWIN_MOTION_NEIGHBOR_DIST`, `PHYSTWIN_MOTION_MIN_NEIGHBORS`.
  Defaults (`0.01`, `5`) reduce 1700 candidate controllers to 12 on
  our HD2K data; `0.04`, `2` gives us 30+ which is what
  `get_final_track_data` asserts.
- `PHYSTWIN_NO_VIS=1` monkey-patches `o3d.visualization.Visualizer` to a
  no-op, covering all three `create_window` sites in this file.

### `data_process/data_process_sample.py`

- Switched the `VideoWriter` codec from `avc1` to `mp4v`. Our system
  ffmpeg ships without an `avc1` (H.264) encoder so the writer init
  silently failed.

### `data_process/align.py`

- `range(3)` over cameras at line 434 is now derived from
  `data["points"].shape[0]`. (Untested on our single-cam case because
  we haven't run `align.py` yet — see "Open issues" below.)

### `data_process/utils/align_util.py`

- The unconditional `from pytorch3d.renderer import ...` block is now
  wrapped in `try/except ImportError`. `data_process_sample.py` only
  needs `as_mesh`, which works without pytorch3d. Modules that actually
  use the renderer helpers will still fail on import as before.

### `data_process/groundedSAM_checkpoints/` (symlinks)

- Symlinked
  `Grounded-SAM-2/gdino_checkpoints/groundingdino_swint_ogc.pth` and
  `Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt` into this folder so
  `segment_util_video.py`'s hard-coded paths resolve.
  (These symlinks are local — `Grounded-SAM-2/` is now gitignored.)

### `gaussian_splatting/.../rasterizer_impl.h`

- Added `#include <cstdint>` so `uint32_t` is declared on newer GCC.
  Required to build `diff-gaussian-rasterization` with GCC 13.

### `process_data.py`

- Added `--skip_seg`, `--ann_frame_idx`, `--box_threshold`,
  `--text_threshold`. Mostly a passthrough so the one-shot wrapper can
  reuse the new knobs in `segment.py`.

## Environments

- **`neuvox`** (the existing conda env): has working CUDA torch on RTX
  5090, plus `groundingdino`, `sam2`, `cotracker`, `open3d`. Used for
  every step except SVO decoding.
- **`/usr/bin/python3`** (system Python 3.12): has `pyzed.sl`. Used only
  by `svo_to_phystwin.py`.
- `phystwin` env still has the older `torch==2.11+cu128` that fails
  `torch._C._cuda_init()` against the RTX 5090 / driver 575 — avoid.

`LD_LIBRARY_PATH` must put `/usr/local/cuda-12.9/lib64` before any ROS
paths, otherwise `torch.cuda` fails to initialise even on a working GPU.

## Knobs reference

| knob | where | meaning | default | what we use for ZED HD2K |
|---|---|---|---|---|
| `--ann_frame_idx` | `segment.py` | Frame for GroundingDINO | `0` | `30` (or wherever hand first appears) |
| `--box_threshold` | `segment.py`, `test_grounding.py` | DINO box conf threshold | `0.35` | `0.30` |
| `--text_threshold` | `segment.py` | DINO text conf threshold | `0.25` | `0.25` |
| `--nms_iou` | `segment.py` | per-label dedup IoU | `0.5` | `0.5` |
| `--query_frame_idx` | `dense_track.py`, `data_process_track.py` | Same as `ann_frame_idx` | `0` | `30` |
| `--num_queries` | `dense_track.py` | CoTracker query points per camera | `5000` | `5000` |
| `PHYSTWIN_OUTLIER_NB_POINTS` | env, `data_process_mask.py` | radius-outlier nbr count | `10` (was `40`) | `10` |
| `PHYSTWIN_OUTLIER_RADIUS` | env, `data_process_mask.py` | radius-outlier radius (m) | `0.01` | `0.01` |
| `PHYSTWIN_CTRL_VIS_FRAC` | env, `data_process_track.py` | controller visibility floor over `[query_frame_idx:]` | `0.8` | `0.6` |
| `PHYSTWIN_MOTION_NEIGHBOR_DIST` | env, `data_process_track.py` | per-frame motion-filter radius (m) | `0.01` | `0.04` |
| `PHYSTWIN_MOTION_MIN_NEIGHBORS` | env, `data_process_track.py` | per-frame motion-filter min nbrs | `5` | `2` |
| `PHYSTWIN_NO_VIS` | env, `data_process_mask.py`, `data_process_track.py` | skip o3d preview window | `0` | `1` |

## Open issues / known gaps vs upstream

1. **`object_points[..., 2] = 0`** in `data_process_sample.py:56` zeroes
   every Z coordinate because our identity `calibrate.pkl` keeps the
   point cloud in the camera frame (object depth ≈ +0.5 m, line clips
   anything `> 0`). We need a proper calibration that puts the table
   plane at world `Z=0` with the "up" axis pointing negative-Z before
   running sample. Until then, training will see a degenerate planar
   object.
2. **`controller_points[0] = (0,0,0)`** for cases where
   `ann_frame_idx > 0` and the hand hasn't entered the scene at frame 0.
   `trainer_warp.py` uses `controller_points[0]` to build the
   hand↔object springs, so the rest-lengths are nonsense. The clean
   fix is to trim the training window to start at the first frame with
   valid controllers (see `split.json`).
3. **No `--shape_mesh_path` / `mesh_transform.npz` yet.** Upstream
   `origin/main` commit `9f6196b` adds these as a way to use a
   user-provided textured GLB as the shape prior (skipping TRELLIS). Not
   merged into this branch.
4. **`object_points` count is ~10× lower** than the reference 3-cam
   sloth cases (446–483 vs ~5000), because a single camera at 5000
   queries leaves only ~2500 candidates on the object before filtering.
   Bumping `--num_queries` further OOMs offline cotracker on HD2K.
   The mid-term fix is probably to downsample the video for tracking
   and scale the recovered pixel positions back up.

## Cases processed on this branch

| case | source SVO | frames | `ann_frame_idx` | object_points | notes |
|---|---|---|---|---|---|
| `zed_511_1` | `13-44-29.svo2` | 217 | 50 | — | first run, before sample bug found |
| `zed_511_2` | `13-46-16.svo2` | 190 | 0 | — | first run |
| `zed_511_3` | `13-48-35.svo2` | 216 | 0 | — | first run |
| `zed_511_4` | `20-40-20.svo2` | 67 | 30 | 483 | `final_data.pkl` ready; Z=0 bug applies |
| `zed_511_5` | `20-40-33.svo2` | 129 | 30 | 446 | `final_data.pkl` ready; Z=0 bug applies |
