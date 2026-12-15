from collections import Counter
from pathlib import Path
import re

IMAGES_DIR = IMAGES_DIR = Path(__file__).resolve().parents[2] / "Dataset" / "images"
DATA_INFO_DIR = IMAGES_DIR / "data_info"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
FRAME_SUFFIX = re.compile(r"(?:[_-]frame[_-]?\d+|_f\d+|_\d+)$", re.IGNORECASE)


def source_video_name(image_path: Path) -> str:
    """Get the source video's .mp4 name from an extracted frame filename."""
    stem = FRAME_SUFFIX.sub("", image_path.stem)

    # Also handle names that retain ".mp4" before the frame suffix.
    if stem.lower().endswith(".mp4"):
        return stem

    return f"{stem}.mp4"


def main() -> None:
    if not IMAGES_DIR.is_dir():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_DIR}")

    DATA_INFO_DIR.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted(
        folder for folder in IMAGES_DIR.iterdir()
        if folder.is_dir() and folder != DATA_INFO_DIR
    )

    for class_dir in class_dirs:
        frame_counts: Counter[str] = Counter()

        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                frame_counts[source_video_name(image_path)] += 1

        output_path = DATA_INFO_DIR / f"{class_dir.name}.txt"
        total_frames = sum(frame_counts.values())

        with output_path.open("w", encoding="utf-8", newline="\n") as output:
            for video_name, count in sorted(frame_counts.items()):
                output.write(f"{video_name} {count}\n")

            output.write(f"\nTotal videos referenced: {len(frame_counts)}\n")
            output.write(f"Total frames in class: {total_frames}\n")

        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()