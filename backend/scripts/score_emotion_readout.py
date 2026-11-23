"""Export a harness-ready source_readouts mapping from an averaged TRIBE array."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.emotion_readout import HEMISPHERE_ORDER, VERTICES_PER_HEMISPHERE, score_response
from app.prescience.state_engine import EMOTIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response", type=Path, required=True, help="Averaged TRIBE fsaverage5 .npy array")
    parser.add_argument("--maps", type=Path, required=True, help="Aligned .npz bundle from prepare_emotion_maps.py")
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.source_id.strip():
        parser.error("source-id must be nonempty")

    response_bytes = args.response.read_bytes()
    bundle_bytes = args.maps.read_bytes()
    response = np.load(io.BytesIO(response_bytes), allow_pickle=False)
    with np.load(io.BytesIO(bundle_bytes), allow_pickle=False) as bundle:
        if (
            tuple(bundle["emotions"]) != EMOTIONS
            or tuple(bundle["hemispheres"]) != HEMISPHERE_ORDER
            or bundle["space"].item() != "fsaverage5"
        ):
            parser.error("Aligned maps must use fsaverage5, L/R hemispheres, and the state engine's emotion order")
        mask = bundle["cortex_mask"]
        result = score_response(response, bundle["maps"], mask)

    readouts = {args.source_id: result.scores}
    audit = {
        "source_id": args.source_id,
        "response_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "map_bundle_sha256": hashlib.sha256(bundle_bytes).hexdigest(),
        "emotion_order": EMOTIONS,
        "space": "fsaverage5",
        "hemisphere_order": HEMISPHERE_ORDER,
        "kept_vertices": {
            "L": int(mask[:VERTICES_PER_HEMISPHERE].sum()),
            "R": int(mask[VERTICES_PER_HEMISPHERE:].sum()),
        },
        "pearson_r": dict(zip(EMOTIONS, result.correlations, strict=True)),
        "scores": dict(zip(EMOTIONS, result.scores, strict=True)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (("source_readouts.json", readouts), ("readout-audit.json", audit)):
        (args.output_dir / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
