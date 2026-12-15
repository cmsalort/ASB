#!/usr/bin/env python3
"""Extract JPG frames from videos in a directory at a chosen rate."""

import argparse
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}


def extract_frames(video_path: Path, output_dir: Path, sample_fps: float) -> int:
	capture = cv2.VideoCapture(str(video_path))
	if not capture.isOpened():
		print(f"Skipping unreadable video: {video_path}")
		return 0

	source_fps = capture.get(cv2.CAP_PROP_FPS)
	if source_fps <= 0:
		print(f"Skipping video with unknown frame rate: {video_path}")
		capture.release()
		return 0

	output_dir.mkdir(parents=True, exist_ok=True)
	frame_step = source_fps / sample_fps
	next_frame = 0.0
	frame_number = 0
	saved = 0

	while True:
		success, frame = capture.read()
		if not success:
			break
		if frame_number >= next_frame:
			if cv2.imwrite(str(output_dir / f"{video_path.name}_frame_{saved:06d}.jpg"), frame):
				saved += 1
			next_frame += frame_step
		frame_number += 1

	capture.release()
	return saved


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("input_dir", type=Path, help="Directory containing videos")
	parser.add_argument("output_dir", type=Path, help="Directory for extracted JPGs")
	parser.add_argument("--fps", type=float, required=True, help="Frames to extract per second")
	args = parser.parse_args()

	if args.fps <= 0:
		parser.error("--fps must be greater than zero")
	if not args.input_dir.is_dir():
		parser.error(f"Input directory does not exist: {args.input_dir}")

	videos = sorted(
		path for path in args.input_dir.iterdir()
		if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
	)
	for video_path in videos:
		count = extract_frames(video_path, args.output_dir, args.fps)
		print(f"{video_path.name}: saved {count} frame(s)")


if __name__ == "__main__":
	main()
