# Use co-tracker to track the ibject and controller in the video (pick 5000 pixels in the masked area)

import torch
import imageio.v3 as iio
from utils.visualizer import Visualizer
import glob
import cv2
import numpy as np
import os
from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument(
    "--base_path",
    type=str,
    required=True,
)
parser.add_argument("--case_name", type=str, required=True)
parser.add_argument("--query_frame_idx", type=int, default=0,
                    help="Frame to sample query pixels from. Use the same value as ann_frame_idx in segment.py "
                         "if some objects are not visible at frame 0. With idx>0 the offline cotracker is used "
                         "so points are tracked both forward and backward from the query frame.")
parser.add_argument("--num_queries", type=int, default=5000,
                    help="Number of query points to track. Lower this for high-res video to avoid CUDA OOM.")
args = parser.parse_args()

base_path = args.base_path
case_name = args.case_name
query_frame_idx = args.query_frame_idx

num_cam = len(glob.glob(f"{base_path}/{case_name}/depth/*"))
assert num_cam > 0, f"No depth directories under {base_path}/{case_name}/depth/"
device = "cuda"


def read_mask(mask_path):
    # Convert the white mask into binary mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = mask > 0
    return mask


def exist_dir(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)


if __name__ == "__main__":
    exist_dir(f"{base_path}/{case_name}/cotracker")

    for i in range(num_cam):
        print(f"Processing {i}th camera")
        # Load the video
        frames = iio.imread(f"{base_path}/{case_name}/color/{i}.mp4", plugin="FFMPEG")
        video = (
            torch.tensor(frames).permute(0, 3, 1, 2)[None].float().to(device)
        )  # B T C H W
        # Load the query-frame mask (union over all obj_ids) to sample query points
        mask_paths = glob.glob(f"{base_path}/{case_name}/mask/{i}/*/{query_frame_idx}.png")
        mask = None
        for mask_path in mask_paths:
            current_mask = read_mask(mask_path)
            if mask is None:
                mask = current_mask
            else:
                mask = np.logical_or(mask, current_mask)
        assert mask is not None and mask.any(), (
            f"No mask pixels found at frame {query_frame_idx} for camera {i}"
        )

        # (y,x) → (x,y) and prepend the query frame index expected by CoTracker
        query_pixels = np.argwhere(mask)[:, ::-1]
        query_pixels = np.concatenate(
            [np.full((query_pixels.shape[0], 1), query_frame_idx, dtype=np.int64),
             query_pixels], axis=1,
        )
        query_pixels = torch.tensor(query_pixels, dtype=torch.float32).to(device)
        # Randomly select query points
        query_pixels = query_pixels[torch.randperm(query_pixels.shape[0])[:args.num_queries]]

        cotracker = torch.hub.load(
            "facebookresearch/co-tracker", "cotracker3_online"
        ).to(device)

        def _run_online(vid, queries):
            cotracker(video_chunk=vid, is_first_step=True, queries=queries)
            for ind in range(0, vid.shape[1] - cotracker.step, cotracker.step):
                pt, pv = cotracker(video_chunk=vid[:, ind : ind + cotracker.step * 2])
            return pt, pv  # B T N 2 ; B T N 1

        if query_frame_idx == 0:
            pred_tracks, pred_visibility = _run_online(video, query_pixels[None])
        else:
            # Forward: query at query_frame_idx, track to end
            fwd_tracks, fwd_vis = _run_online(video, query_pixels[None])
            # Backward: reverse video, remap query frame index, run forward, then un-reverse
            video_rev = torch.flip(video, dims=[1])
            T = video.shape[1]
            q_rev = query_pixels.clone()
            q_rev[:, 0] = T - 1 - query_frame_idx
            bwd_tracks_rev, bwd_vis_rev = _run_online(video_rev, q_rev[None])
            bwd_tracks = torch.flip(bwd_tracks_rev, dims=[1])
            bwd_vis = torch.flip(bwd_vis_rev, dims=[1])
            # Stitch: frames [0..query_frame_idx-1] from backward, [query_frame_idx..] from forward
            pred_tracks = torch.cat(
                [bwd_tracks[:, :query_frame_idx], fwd_tracks[:, query_frame_idx:]],
                dim=1,
            )
            pred_visibility = torch.cat(
                [bwd_vis[:, :query_frame_idx], fwd_vis[:, query_frame_idx:]],
                dim=1,
            )
        vis = Visualizer(
            save_dir=f"{base_path}/{case_name}/cotracker", pad_value=0, linewidth=3
        )
        vis.visualize(video, pred_tracks, pred_visibility, filename=f"{i}")
        # Save the tracking data into npz
        track_to_save = pred_tracks[0].cpu().numpy()[:, :, ::-1]
        visibility_to_save = pred_visibility[0].cpu().numpy()
        np.savez(
            f"{base_path}/{case_name}/cotracker/{i}.npz",
            tracks=track_to_save,
            visibility=visibility_to_save,
        )
