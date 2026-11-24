"""Render a frozen news-post manifest and cache TRIBE responses to its narration."""

import argparse
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_tribe_clips import sha256_file, write_json
from run_tribe_validation import configure_environment, predict_audio


def render(posts_path: Path, output: Path) -> None:
    posts = json.loads(posts_path.read_bytes())
    if len(posts) != len({post["id"] for post in posts}):
        raise ValueError("Each post must have a distinct ID")
    output.mkdir(exist_ok=False)
    audio = output / "audio"
    audio.mkdir()

    def render_post(post):
        source_id = post["id"]
        if re.fullmatch(r"[A-Za-z0-9_-]+", source_id) is None:
            raise ValueError(f"Invalid post ID {source_id!r}")
        file = audio / f"{source_id}.flac"
        narration = post["text"].replace(" • ", ". ").replace("\n", ". ")
        with tempfile.TemporaryDirectory(dir=audio) as temporary:
            pcm = Path(temporary) / "narration.aiff"
            subprocess.run(["/usr/bin/say", "-v", "Samantha", "-r", "208", "-o", str(pcm), narration], check=True)
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(pcm), "-ac", "1", "-ar", "16000", str(file),
            ], check=True)
        duration = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(file)], text=True,
        )
        if float(duration) < 2:
            raise ValueError(f"Expected audible narration for {source_id}")
        return source_id, sha256_file(file)

    with ThreadPoolExecutor(max_workers=4) as workers:
        digests = dict(workers.map(render_post, posts))
    write_json(output / "manifest.json", {"posts_sha256": sha256_file(posts_path), "audio_sha256": digests})
    print(f"Rendered {len(digests)} posts", flush=True)


def infer(manifest: Path, expected_sha256: str, output: Path, root: Path) -> None:
    if sha256_file(manifest) != expected_sha256:
        raise ValueError("Audio manifest differs from the frozen SHA-256")
    inputs = json.loads(manifest.read_bytes())
    hashes = inputs["audio_sha256"]
    if not hashes or any(re.fullmatch(r"[A-Za-z0-9_-]+", key) is None for key in hashes):
        raise ValueError("Audio manifest needs valid source IDs")
    files = [manifest.parent / "audio" / f"{key}.flac" for key in hashes]
    for file in files:
        if sha256_file(file) != hashes[file.stem]:
            raise ValueError(f"Audio differs from the frozen stimulus for {file.stem}")
    output.mkdir(exist_ok=False)
    transcripts = output / "transcripts"
    transcripts.mkdir()
    # The audio builder discovers the WhisperX word table beside the audio.
    configure_environment(root)
    predict_audio(files, transcripts, root, output, expected_sha256, time.monotonic(), audio_hashes=hashes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("render")
    make.add_argument("--posts", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("infer")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--expected-sha", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--tribe-root", type=Path, default=Path.home() / ".local/share/prescience-tribev2")
    args = parser.parse_args()
    if args.command == "render":
        render(args.posts, args.output)
    else:
        infer(args.manifest.resolve(), args.expected_sha, args.output.resolve(), args.tribe_root.resolve())


if __name__ == "__main__":
    main()
