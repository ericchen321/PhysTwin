# Process to get the masks of the controller and the object
import os
import glob
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument(
    "--base_path",
    type=str,
    required=True,
)
parser.add_argument("--case_name", type=str, required=True)
parser.add_argument("--TEXT_PROMPT", type=str, required=True)
parser.add_argument("--ann_frame_idx", type=int, default=0)
parser.add_argument("--box_threshold", type=float, default=0.35)
parser.add_argument("--text_threshold", type=float, default=0.25)
parser.add_argument("--nms_iou", type=float, default=0.5)
args = parser.parse_args()

base_path = args.base_path
case_name = args.case_name
TEXT_PROMPT = args.TEXT_PROMPT
camera_num = len(glob.glob(f"{base_path}/{case_name}/depth/*"))
assert camera_num > 0, f"No depth directories found in {base_path}/{case_name}/depth/"
print(f"Processing {case_name}")

for camera_idx in range(camera_num):
    print(f"Processing {case_name} camera {camera_idx}")
    os.system(
        f'python ./data_process/segment_util_video.py '
        f'--base_path {base_path} --case_name {case_name} '
        f'--TEXT_PROMPT "{TEXT_PROMPT}" --camera_idx {camera_idx} '
        f'--ann_frame_idx {args.ann_frame_idx} '
        f'--box_threshold {args.box_threshold} '
        f'--text_threshold {args.text_threshold} '
        f'--nms_iou {args.nms_iou}'
    )
    os.system(f"rm -rf {base_path}/{case_name}/tmp_data")
