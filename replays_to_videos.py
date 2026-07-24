#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}

# colors settled on for warehouse classes (unknown labels get a fallback below)
CLASS_COLORS = {
    "BACKGROUND": [0, 0, 0],
    "UNLABELLED": [90, 90, 90],
    "wall": [70, 130, 180],
    "floor": [34, 139, 34],
    "ceiling": [200, 200, 200],
    "pillar": [205, 133, 63],
    "rack": [139, 69, 19],
    "box": [255, 140, 0],
    "pallet": [160, 82, 45],
    "crate": [184, 134, 11],
    "forklift": [0, 100, 0],
    "cart": [65, 105, 225],
    "robot": [0, 255, 255],
}

FALLBACK_COLORS = np.array(
    [
        [0, 191, 255],
        [255, 105, 180],
        [50, 205, 50],
        [255, 215, 0],
        [72, 61, 139],
        [0, 206, 209],
        [255, 99, 71],
    ],
    dtype=np.uint8,
)


def color_from_name(name):
    if name in CLASS_COLORS:
        # CLASS_COLORS is RGB, OpenCV wants BGR
        return np.array(CLASS_COLORS[name][::-1], dtype=np.uint8)
    digest = hashlib.md5(name.encode()).digest()
    return FALLBACK_COLORS[digest[0] % len(FALLBACK_COLORS)]


def build_seg_lut(info):
    lut = np.zeros((65536, 3), dtype=np.uint8)
    lut[:] = color_from_name("UNLABELLED")
    if not info:
        return lut
    for idx, label in info.get("idToLabels", {}).items():
        lut[int(idx)] = color_from_name(label.get("class", "UNLABELLED"))
    return lut


def load_seg_info(traj, stream):
    folder = traj / "state" / "common"
    if not folder.exists():
        return None

    files = sorted(folder.glob("*.npy"))
    if not files:
        return None

    try:
        data = np.load(files[0], allow_pickle=True).item()
    except Exception:
        return None

    key = stream.replace(".segmentation_image", ".segmentation_info")
    return data.get(key)


def list_frames(folder):
    return sorted(
        [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS],
        key=lambda x: x.name,
    )


def enhance(frame):
    # slight contrast + sharpen (just for viewing, doesn't change the trajectory)
    frame = cv2.convertScaleAbs(frame, alpha=1.08, beta=3)
    sharp = cv2.GaussianBlur(frame, (0, 0), 2)
    return cv2.addWeighted(frame, 1.12, sharp, -0.12, 0)


def read_rgb(path):
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def read_depth(path):
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth.dtype == np.uint16:
        depth = (depth.astype(np.float32) / 65535 * 255).astype(np.uint8)
    return cv2.cvtColor(depth, cv2.COLOR_GRAY2BGR)


def read_seg(path, lut):
    seg = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if len(seg.shape) == 3:
        seg = seg[:, :, 0]
    return lut[seg.astype(np.int64)]


def encode_video(frames, output, fps):
    # write frames to a temp dir then let ffmpeg pack them (keeps quality decent)
    temp = Path(tempfile.mkdtemp())
    try:
        for i, frame in enumerate(frames):
            cv2.imwrite(str(temp / f"{i:06d}.png"), frame)

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", str(temp / "%06d.png"),
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            str(output),
        ]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(temp)


def create_video(folder, output, mode, fps, lut=None):
    frames = list_frames(folder)
    if not frames:
        return

    print(f"{mode}: {len(frames)} frames")
    processed = []
    for frame_path in tqdm(frames):
        if mode == "rgb":
            frame = read_rgb(frame_path)
        elif mode == "depth":
            frame = read_depth(frame_path)
        else:
            frame = read_seg(frame_path, lut)
        processed.append(enhance(frame))

    encode_video(processed, output, fps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=int, default=5)  
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    trajectories = [x for x in args.input.iterdir() if x.is_dir()]

    for traj in trajectories:
        print("\nTrajectory:", traj.name)
        state = traj / "state"
        out = args.output / traj.name
        out.mkdir(exist_ok=True)

        rgb_dir = state / "rgb"
        if rgb_dir.exists():
            for cam in rgb_dir.iterdir():
                create_video(cam, out / f"RGB_{cam.name}.mp4", "rgb", args.fps)

        depth_dir = state / "depth"
        if depth_dir.exists():
            for cam in depth_dir.iterdir():
                create_video(cam, out / f"DEPTH_{cam.name}.mp4", "depth", args.fps)

        seg_dir = state / "segmentation"
        if seg_dir.exists():
            for cam in seg_dir.iterdir():
                info = load_seg_info(traj, cam.name)
                lut = build_seg_lut(info)
                create_video(cam, out / f"SEG_{cam.name}.mp4", "seg", args.fps, lut)

    print("\nFinished.")


if __name__ == "__main__":
    main()
