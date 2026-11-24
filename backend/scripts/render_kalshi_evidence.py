"""Render archived Kalshi source summaries as narrated cards for exploratory TRIBE."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from run_tribe_clips import sha256_file, write_json

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
BATCH_SIZE = 8


def _lines(draw, text, font, width):
    lines = [""]
    for word in text.split():
        next_line = f"{lines[-1]} {word}".strip()
        if draw.textlength(next_line, font=font) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = next_line
    return "\n".join(lines)


def _card(path: Path, source: dict) -> None:
    image = Image.new("RGB", (768, 768), "#f3f5f6")
    draw = ImageDraw.Draw(image)
    bold, regular = FONT_DIR / "Arial Bold.ttf", FONT_DIR / "Arial.ttf"
    ink, accent = "#142533", "#254c60"
    label_font = ImageFont.truetype(str(bold), 23)
    title_font = ImageFont.truetype(str(bold), 42)
    body_font = ImageFont.truetype(str(regular), 31)
    draw.rectangle((0, 0, 768, 18), fill=accent)
    label = f"{source['publisher']}  •  {source['published_on']}"
    draw.multiline_text((42, 68), _lines(draw, label, label_font, 684), fill=accent, font=label_font, spacing=7)
    headline = _lines(draw, source["title"], title_font, 684)
    draw.multiline_text((42, 161), headline, font=title_font, fill=ink, spacing=11)
    _, _, _, bottom = draw.multiline_textbbox((42, 161), headline, font=title_font, spacing=11)
    draw.line((42, bottom + 28, 726, bottom + 28), fill=accent, width=2)
    body = _lines(draw, source["post"].partition("\n")[2], body_font, 684)
    body_position = (42, bottom + 61)
    if draw.multiline_textbbox(body_position, body, font=body_font, spacing=12)[3] > 725:
        raise ValueError(f"Source card text is too long for {source['source_id']}")
    draw.multiline_text(body_position, body, font=body_font, fill=ink, spacing=12)
    image.save(path)


def _render(source: dict, batch: Path) -> dict:
    source_id = source["source_id"]
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source_id) is None:
        raise ValueError(f"Invalid source identifier {source_id!r}")
    content = source["post"]
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != source["sha256"]:
        raise ValueError(f"The archived evidence changed for {source_id}")
    card = batch / "media" / f"{source_id}.png"
    audio = card.with_suffix(".aiff")
    video = card.with_suffix(".mp4")
    _card(card, source)
    spoken = content.replace(" • ", ". ").replace("\n", ". ")
    subprocess.run(["/usr/bin/say", "-v", "Samantha", "-r", "208", "-o", str(audio), spoken], check=True)
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(audio),
    ], text=True))
    if not 6 <= duration <= 30:
        raise ValueError(f"Unexpected narration duration for {source_id}: {duration}")
    seconds = math.ceil(duration + 1)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(card),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-vf", "scale=384:384,fps=24",
        "-af", "loudnorm=I=-20:TP=-2:LRA=7,apad", "-t", str(seconds), "-threads", "2",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", "-ac", "1", "-ar", "48000", str(video),
    ], check=True)
    return {
        "source_id": source_id, "role": "source", "video": str(video.relative_to(batch)),
        "sha256": sha256_file(video), "content": content, "source_url": source["url"],
        "published_on": source["published_on"], "seconds": seconds,
        "card_sha256": sha256_file(card), "narration_sha256": sha256_file(audio),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neutral-manifest", type=Path, required=True)
    args = parser.parse_args()
    splits = [json.loads((args.benchmark / f"{name}.json").read_bytes())
              for name in ("development", "held-out")]
    events = [event for split in splits for event in split["events"]]
    sources = {}
    for event in events:
        for source in event["sources"]:
            if sources.setdefault(source["source_id"], source) != source:
                raise ValueError("A source ID refers to more than one archived post")
    neutral = next(row for row in json.loads(args.neutral_manifest.read_bytes())["clips"]
                   if row["role"] == "neutral_baseline")
    neutral_path = args.neutral_manifest.parent / neutral["video"]
    if sha256_file(neutral_path) != neutral["sha256"]:
        raise ValueError("The calibration anchor video changed")
    rows = list(sources.values())
    # The sources for the first development contract form the first GPU batch.
    first_count = len(events[0]["sources"])
    batches = [rows[:first_count], *(rows[n:n + BATCH_SIZE] for n in range(first_count, len(rows), BATCH_SIZE))]
    for index, batch_rows in enumerate(batches, 1):
        batch = args.output / f"batch-{index:02d}"
        if (batch / "FROZEN-SHA256.txt").exists():
            continue
        (batch / "media").mkdir(exist_ok=True, parents=True)
        anchor = batch / "media" / (neutral["source_id"] + ".mp4")
        shutil.copyfile(neutral_path, anchor)
        with ThreadPoolExecutor(max_workers=3) as threads:
            clips = list(threads.map(lambda source: _render(source, batch), batch_rows))
        clips.append({**neutral, "video": str(anchor.relative_to(batch)),
                      "role": "neutral_reference"})
        manifest = batch / "clips.json"
        write_json(manifest, {"design": "exploratory_narrated_kalshi_sources", "clips": clips})
        (batch / "FROZEN-SHA256.txt").write_text(sha256_file(manifest) + "\n", encoding="ascii")
        print(f"{batch}: froze {len(batch_rows)} archived source clips", flush=True)


if __name__ == "__main__":
    main()
