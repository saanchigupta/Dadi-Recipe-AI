
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SAMPLE_RATE = 16000
CHANNELS = 1

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def check_ffmpeg_installed():
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(
                f"ERROR: {tool} was not found. "
                "Check your FFmpeg installation and PATH."
            )


def make_video_id(video_path):
    name = video_path.stem.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_") or "video"


def get_video_info(video_path):
    command = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"FFprobe failed:\n{result.stderr}")

    data = json.loads(result.stdout)

    video_stream = next(
        (s for s in data["streams"] if s.get("codec_type") == "video"),
        None
    )
    audio_stream = next(
        (s for s in data["streams"] if s.get("codec_type") == "audio"),
        None
    )

    fps = None
    if video_stream:
        rate = video_stream.get("avg_frame_rate", "0/0")
        if rate != "0/0":
            numerator, denominator = rate.split("/")
            if int(denominator) != 0:
                fps = round(int(numerator) / int(denominator), 2)

    return {
        "duration_s": round(float(data["format"].get("duration", 0)), 2),
        "fps": fps,
        "width": video_stream.get("width") if video_stream else None,
        "height": video_stream.get("height") if video_stream else None,
        "has_audio": audio_stream is not None,
        "original_audio_codec": (
            audio_stream.get("codec_name") if audio_stream else None
        ),
    }


def extract_audio(video_path, output_dir=DEFAULT_OUTPUT_DIR, overwrite=False):
    check_ffmpeg_installed()

    video_path = Path(video_path).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    video_id = make_video_id(video_path)
    run_dir = Path(output_dir) / video_id
    run_dir.mkdir(parents=True, exist_ok=True)

    audio_path = run_dir / "audio.wav"
    meta_path = run_dir / "meta.json"

    info = get_video_info(video_path)

    if not info["has_audio"]:
        raise RuntimeError("This video has no audio track.")

    if audio_path.exists() and not overwrite:
        print("audio.wav already exists. Skipping extraction.")
    else:
        command = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-vn",
            "-ac", str(CHANNELS),
            "-ar", str(SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            str(audio_path),
        ]

        print("Extracting audio with FFmpeg...")

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed:\n{result.stderr[-1500:]}")

    meta = {
        "video_id": video_id,
        "video_path": str(video_path),
        "audio_path": str(audio_path),
        "sample_rate": SAMPLE_RATE,
        "channels": CHANNELS,
        "audio_size_mb": round(audio_path.stat().st_size / (1024 * 1024), 2),
        **info,
    }

    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    meta["meta_path"] = str(meta_path)
    return meta


def main():
    parser = argparse.ArgumentParser(
        description="Extract 16 kHz mono audio from a cooking video."
    )

    parser.add_argument("video", help="Path to the input video")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR)
    )
    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    meta = extract_audio(
        args.video,
        args.output_dir,
        args.overwrite
    )

    print("\nAudio extraction completed!")
    print(f"Video ID   : {meta['video_id']}")
    print(f"Duration   : {meta['duration_s']} seconds")
    print(f"Resolution : {meta['width']}x{meta['height']}")
    print(f"FPS        : {meta['fps']}")
    print(f"Audio file : {meta['audio_path']}")
    print(f"Audio size : {meta['audio_size_mb']} MB")
    print(f"Meta file  : {meta['meta_path']}")


if __name__ == "__main__":
    main()
