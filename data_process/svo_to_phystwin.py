"""
Convert a ZED SVO/SVO2 file to the PhysTwin data directory structure.

Output under <output_dir>/<case_name>/:
  color/0/<frame_id>.png      left RGB frames (BGR PNG)
  depth/0/<frame_id>.npy      depth in mm, uint16
  calibrate.pkl               [np.eye(4)]  (single camera = world frame)
  metadata.json               intrinsics, WH, frame_num, serial_numbers

After running this script, continue with:
  python process_data.py --base_path <output_dir> --case_name <case_name> --category <category>
"""

import os
import json
import pickle
from argparse import ArgumentParser

import cv2
import numpy as np
import pyzed.sl as sl
from tqdm import tqdm

parser = ArgumentParser()
parser.add_argument("--svo_path", type=str, required=True, help="Path to .svo or .svo2 file")
parser.add_argument("--case_name", type=str, default=None, help="Output case name (default: svo filename without ext)")
parser.add_argument("--output_dir", type=str, default="./data/different_types", help="Base output directory")
parser.add_argument("--start_frame", type=int, default=0, help="First frame index to extract")
parser.add_argument("--max_frames", type=int, default=None, help="Max number of frames to extract (default: all)")
args = parser.parse_args()

svo_path = args.svo_path
case_name = args.case_name or os.path.splitext(os.path.basename(svo_path))[0]
case_dir = os.path.join(args.output_dir, case_name)

# ---------- open SVO ----------
cam = sl.Camera()
init = sl.InitParameters()
init.set_from_svo_file(svo_path)
init.svo_real_time_mode = False
init.depth_mode = sl.DEPTH_MODE.NEURAL
init.coordinate_units = sl.UNIT.MILLIMETER
init.depth_minimum_distance = 100   # 0.1 m  (pipeline filters to 0.2–1.5 m later)
init.depth_maximum_distance = 5000  # 5 m

err = cam.open(init)
assert err == sl.ERROR_CODE.SUCCESS, f"Failed to open SVO: {err}"

info = cam.get_camera_information()
cal = info.camera_configuration.calibration_parameters.left_cam
res = info.camera_configuration.resolution
W, H = res.width, res.height
total_frames = cam.get_svo_number_of_frames()
serial = str(info.serial_number)

start = args.start_frame
end = total_frames if args.max_frames is None else min(start + args.max_frames, total_frames)
frame_num = end - start

K = np.array([
    [cal.fx,     0,  cal.cx],
    [    0,  cal.fy, cal.cy],
    [    0,      0,      1 ],
], dtype=np.float64)

print(f"SVO       : {svo_path}")
print(f"Resolution: {W} x {H}  |  FPS: {info.camera_configuration.fps}")
print(f"Frames    : {start} → {end}  ({frame_num} frames)")
print(f"Output    : {case_dir}")

# ---------- create dirs ----------
os.makedirs(f"{case_dir}/color/0", exist_ok=True)
os.makedirs(f"{case_dir}/depth/0", exist_ok=True)

# ---------- extract ----------
img_mat   = sl.Mat()
depth_mat = sl.Mat()
runtime   = sl.RuntimeParameters()
runtime.enable_fill_mode = False   # keep invalid pixels as NaN

cam.set_svo_position(start)
saved = 0

for _ in tqdm(range(frame_num), desc="Extracting"):
    err = cam.grab(runtime)
    if err != sl.ERROR_CODE.SUCCESS:
        print(f"  grab failed (frame {saved}): {err} — skipping")
        continue

    # color: BGRA → BGR PNG
    cam.retrieve_image(img_mat, sl.VIEW.LEFT)
    color_bgr = img_mat.get_data()[:, :, :3]
    cv2.imwrite(f"{case_dir}/color/0/{saved}.png", color_bgr)

    # depth: float32 mm → uint16 npy (NaN/Inf → 0)
    cam.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
    depth = depth_mat.get_data().copy()
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth = np.clip(depth, 0, 65535).astype(np.uint16)
    np.save(f"{case_dir}/depth/0/{saved}.npy", depth)

    saved += 1

cam.close()

# ---------- write color/0.mp4 (required by segment_util_video.py) ----------
fps = info.camera_configuration.fps
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(f"{case_dir}/color/0.mp4", fourcc, fps, (W, H))
for fid in tqdm(range(saved), desc="Writing video"):
    frame = cv2.imread(f"{case_dir}/color/0/{fid}.png")
    writer.write(frame)
writer.release()

# ---------- metadata.json ----------
metadata = {
    "intrinsics":      [K.tolist()],   # list of cameras; single cam here
    "WH":              [W, H],
    "frame_num":       saved,
    "serial_numbers":  [serial],
}
with open(f"{case_dir}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# ---------- calibrate.pkl ----------
# Single camera: camera coordinate system = world coordinate system
c2ws = [np.eye(4)]
with open(f"{case_dir}/calibrate.pkl", "wb") as f:
    pickle.dump(c2ws, f)

print(f"\nDone — {saved} frames saved to {case_dir}")
print("\nNext step:")
print(f"  python process_data.py --base_path {args.output_dir} --case_name {case_name} --category <object_category>")
print("  e.g. --category 'toy doll' or --category 'stuffed animal'")
