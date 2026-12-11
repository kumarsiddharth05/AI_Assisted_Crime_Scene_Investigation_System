
import os
import json
import base64
import time
import hashlib
from pathlib import Path
from collections import Counter

import httpx
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image, ImageOps
from pycocotools import mask as mask_utils
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ROBOFLOW_API_KEY")
assert API_KEY, "ROBOFLOW_API_KEY not configured"

DATASET_DIR = Path(
    "data/models/evaluation/Mock_Crime_Scene_Photos"
)

OUTPUT_DIR = Path("reports/roboflow_sam3_evaluation")

ENDPOINT = (
    "https://serverless.roboflow.com/sam3/concept_segment"
)

CONCEPTS = [
    "handgun", "rifle", "knife", "scissors",
    "hammer", "bullet casing", "bloodstain",
    "shoe print", "broken glass", "rope",
    "disposable glove", "numbered evidence marker",
    "paper banknote", "clipboard", "pen", "wallet",
    "bottle", "drinking glass", "mobile phone",
    "laptop", "backpack", "handbag", "person",
    "shoe", "chair", "table", "couch", "bed",
    "book", "key"
]

THRESHOLD = 0.25
MAX_BATCH_SIZE = 16

CONFIG = {
    "endpoint": ENDPOINT,
    "concepts": CONCEPTS,
    "threshold": THRESHOLD,
    "format": "rle",
    "batch_size": MAX_BATCH_SIZE
}

CONFIG_HASH = hashlib.sha256(
    json.dumps(CONFIG, sort_keys=True).encode()
).hexdigest()

BATCHES = [
    CONCEPTS[i:i + MAX_BATCH_SIZE]
    for i in range(0, len(CONCEPTS), MAX_BATCH_SIZE)
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    label: plt.get_cmap("tab20")(i % 20)
    for i, label in enumerate(CONCEPTS)
}


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )
    temp.replace(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def draw_predictions(image, detections, masks, path, mode):
    fig, ax = plt.subplots(figsize=(16, 10))

    ax.imshow(image)

    height, width = image.shape[:2]

    for detection, mask in zip(detections, masks):
        label = detection["label"]
        confidence = detection["confidence"]
        x1, y1, x2, y2 = detection["bbox_xyxy"]

        color = COLORS[label]

        if mode == "segmentation":
            overlay = np.zeros(
                (height, width, 4),
                dtype=np.float32
            )

            overlay[mask, :3] = color[:3]
            overlay[mask, 3] = 0.40

            ax.imshow(overlay)

            ax.contour(
                mask.astype(float),
                levels=[0.5],
                colors=[color],
                linewidths=0.8
            )

        else:
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=1.5,
                    edgecolor=color,
                    facecolor="none"
                )
            )

        ax.text(
            x1,
            max(0, y1 - 3),
            f"{label} {confidence:.2f}",
            fontsize=8,
            color="white",
            bbox={
                "facecolor": color,
                "edgecolor": "none",
                "pad": 1
            }
        )

    ax.set_title(
        f"Roboflow SAM 3 — {mode.replace('_', ' ').title()}"
        f"\n{len(detections)} raw detection candidates"
    )

    ax.axis("off")

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def process_photo(client, photo_path, photo_id):
    folder = OUTPUT_DIR / photo_id
    folder.mkdir(parents=True, exist_ok=True)

    image_bytes = photo_path.read_bytes()
    original_hash = sha256(image_bytes)

    with Image.open(photo_path) as source:
        image = np.array(
            ImageOps.exif_transpose(source).convert("RGB")
        )

    height, width = image.shape[:2]

    record_path = folder / "record.json"

    required_files = [
        "response.json",
        "original.png",
        "bounding_boxes.png",
        "segmentation.png",
        "masks.npz"
    ]

    if record_path.exists():
        previous = json.loads(
            record_path.read_text(encoding="utf-8")
        )

        if (
            previous.get("status") == "completed"
            and previous.get("source_sha256") == original_hash
            and previous.get("config_hash") == CONFIG_HASH
            and previous.get("source_path") == str(photo_path)
            and all(
                (folder / name).is_file()
                for name in required_files
            )
        ):
            print("  Already completed — skipping")
            return previous

    start = time.perf_counter()

    raw = {
        "source_path": str(photo_path),
        "source_sha256": original_hash,
        "config_hash": CONFIG_HASH,
        "prompt_results": [],
        "batch_responses": []
    }

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    batch_latencies = []

    for index, batch in enumerate(BATCHES, start=1):

        batch_path = folder / f"batch_{index}.json"
        batch_result = None
        latency: float | None = None

        if batch_path.exists():
            checkpoint = json.loads(
                batch_path.read_text(encoding="utf-8")
            )

            if (
                checkpoint.get("source_sha256") == original_hash
                and checkpoint.get("config_hash") == CONFIG_HASH
                and checkpoint.get("concepts") == batch
            ):
                batch_result = checkpoint["response"]
                latency = float(checkpoint["latency_seconds"])

                print(f"  Batch {index}: resumed")

        if batch_result is None:
            payload = {
                "image": {
                    "type": "base64",
                    "value": encoded_image
                },
                "prompts": [
                    {"type": "text", "text": label}
                    for label in batch
                ],
                "output_prob_thresh": THRESHOLD,
                "format": "rle"
            }

            batch_start = time.perf_counter()

            response = client.post(
                ENDPOINT,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json"
                },
                json=payload
            )

            latency = time.perf_counter() - batch_start

            print(
                f"  Batch {index}/{len(BATCHES)}:"
                f" HTTP {response.status_code}"
                f" | {latency:.3f}s"
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: "
                    f"{response.text}"
                )

            batch_result = response.json()

            returned_concepts = [
                group["echo"]["text"]
                for group in batch_result["prompt_results"]
            ]

            assert returned_concepts == batch, (
                "Returned concepts do not match request"
            )

            save_json(
                batch_path,
                {
                    "source_sha256": original_hash,
                    "config_hash": CONFIG_HASH,
                    "concepts": batch,
                    "latency_seconds": latency,
                    "response": batch_result
                }
            )

        assert latency is not None, "Batch latency was not recorded"
        batch_latencies.append(latency)

        raw["batch_responses"].append(batch_result)
        raw["prompt_results"].extend(
            batch_result["prompt_results"]
        )

    assert [
        group["echo"]["text"]
        for group in raw["prompt_results"]
    ] == CONCEPTS

    save_json(folder / "response.json", raw)

    detections = []
    masks = []

    for group in raw["prompt_results"]:
        label = group["echo"]["text"]

        for prediction in group["predictions"]:

            assert prediction["format"] == "rle"

            confidence = float(prediction["confidence"])

            assert np.isfinite(confidence)
            assert 0 <= confidence <= 1

            rle = prediction["masks"]

            assert rle["size"] == [height, width], (
                "Mask dimensions do not match photograph"
            )

            mask = mask_utils.decode({
                "size": rle["size"],
                "counts": rle["counts"].encode("ascii")
            }).astype(bool)

            assert mask.shape == (height, width)
            assert mask.any(), "Empty segmentation mask"

            ys, xs = np.where(mask)

            bbox = [
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1
            ]

            x1, y1, x2, y2 = bbox

            detections.append({
                "detection_id": f"d{len(detections) + 1}",
                "label": label,
                "confidence": confidence,
                "bbox_xyxy": bbox,
                "bbox_normalized": [
                    x1 / width,
                    y1 / height,
                    x2 / width,
                    y2 / height
                ],
                "mask_index": len(masks),
                "mask_area_pixels": int(mask.sum()),
                "disposition": "unreviewed"
            })

            masks.append(mask)

    mask_array = (
        np.stack(masks)
        if masks
        else np.empty(
            (0, height, width),
            dtype=bool
        )
    )

    np.savez_compressed(
        folder / "masks.npz",
        masks=mask_array
    )

    Image.fromarray(image).save(
        folder / "original.png"
    )

    draw_predictions(
        image,
        detections,
        masks,
        folder / "bounding_boxes.png",
        "bounding_boxes"
    )

    draw_predictions(
        image,
        detections,
        masks,
        folder / "segmentation.png",
        "segmentation"
    )

    assert sha256(photo_path.read_bytes()) == original_hash

    record = {
        "photo_id": photo_id,
        "source_path": str(photo_path),
        "source_sha256": original_hash,
        "config_hash": CONFIG_HASH,
        "width": width,
        "height": height,
        "status": "completed",
        "detection_count": len(detections),
        "api_latency_seconds": sum(batch_latencies),
        "processing_seconds": time.perf_counter() - start,
        "detections": detections
    }

    save_json(record_path, record)

    print(
        f"  Completed: {len(detections)} detections"
        f" | API: {sum(batch_latencies):.3f}s"
        " | Integrity: PASS"
    )

    return record


def main():
    assert DATASET_DIR.is_dir(), "Dataset not found"

    photos = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    )

    assert len(photos) == 27, (
        f"Expected 27 photographs, found {len(photos)}"
    )

    save_json(OUTPUT_DIR / "config.json", CONFIG)

    print("Photographs:", len(photos))
    print("Concepts per photograph:", len(CONCEPTS))
    print("Maximum planned API requests:", len(photos) * len(BATCHES))
    print("Output directory:", OUTPUT_DIR)

    records = []
    failures = []
    start = time.perf_counter()

    with httpx.Client(timeout=120.0) as client:

        for index, photo in enumerate(photos, start=1):

            photo_id = f"P{index:03d}"

            print(
                f"\n[{index}/{len(photos)}]"
                f" {photo_id} — {photo.name}"
            )

            try:
                record = process_photo(
                    client,
                    photo,
                    photo_id
                )

                records.append(record)

            except Exception as exc:
                failure = {
                    "photo_id": photo_id,
                    "source_path": str(photo),
                    "error": str(exc)
                }

                failures.append(failure)

                print("FAILED:", exc)
                print("Stopping to avoid unnecessary API usage.")
                break

    counts = Counter(
        detection["label"]
        for record in records
        for detection in record["detections"]
    )

    summary = {
        "backend": "Roboflow SAM 3",
        "config": CONFIG,
        "total_photographs": len(photos),
        "completed": len(records),
        "failed": len(failures),
        "unprocessed": (
            len(photos) - len(records) - len(failures)
        ),
        "total_detections": sum(counts.values()),
        "detections_by_class": dict(counts.most_common()),
        "total_api_latency_seconds": sum(
            record["api_latency_seconds"]
            for record in records
        ),
        "mean_api_latency_seconds": (
            sum(
                record["api_latency_seconds"]
                for record in records
            ) / len(records)
            if records else None
        ),
        "current_session_seconds": time.perf_counter() - start,
        "failures": failures
    }

    save_json(OUTPUT_DIR / "results.json", records)
    save_json(OUTPUT_DIR / "summary.json", summary)

    print("\n===== EVALUATION SUMMARY =====")
    print(json.dumps(summary, indent=2))

    if failures:
        print("\nRerun the script to resume.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
