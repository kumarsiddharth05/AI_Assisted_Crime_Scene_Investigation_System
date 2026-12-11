import os
import json
import base64
import time
import hashlib
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ROBOFLOW_API_KEY")
assert API_KEY, "ROBOFLOW_API_KEY not configured"

IMAGE = Path(
    r"data\models\evaluation\Mock_Crime_Scene_Photos\Unlabelled\Screenshot 2026-12-10 195820.png"
)

assert IMAGE.is_file(), "Photograph not found"

image_bytes = IMAGE.read_bytes()
original_hash = hashlib.sha256(image_bytes).hexdigest()

concepts = [
    "handgun",
    "rifle",
    "knife",
    "scissors",
    "hammer",
    "bullet casing",
    "bloodstain",
    "shoe print",
    "broken glass",
    "rope",
    "disposable glove",
    "numbered evidence marker",
    "paper banknote",
    "clipboard",
    "pen",
    "wallet",
    "bottle",
    "drinking glass",
    "mobile phone",
    "laptop",
    "backpack",
    "handbag",
    "person",
    "shoe",
    "chair",
    "table",
    "couch",
    "bed",
    "book",
    "key"
]

MAX_BATCH_SIZE = 16

batches = [
    concepts[i:i + MAX_BATCH_SIZE]
    for i in range(0, len(concepts), MAX_BATCH_SIZE)
]

result = {
    "prompt_results": [],
    "batch_responses": []
}

start = time.perf_counter()

with httpx.Client(timeout=120.0) as client:
    for index, batch in enumerate(batches, start=1):

        payload = {
            "image": {
                "type": "base64",
                "value": base64.b64encode(
                    image_bytes
                ).decode("utf-8")
            },
            "prompts": [
                {"type": "text", "text": concept}
                for concept in batch
            ],
            "output_prob_thresh": 0.25,
            "format": "rle"
        }

        print(
            f"Submitting batch {index}/{len(batches)} "
            f"({len(batch)} concepts)..."
        )

        batch_start = time.perf_counter()

        response = client.post(
            "https://serverless.roboflow.com/sam3/concept_segment",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json=payload
        )

        print("HTTP status:", response.status_code)
        print(
            "Batch latency:",
            round(time.perf_counter() - batch_start, 3),
            "seconds"
        )

        if response.status_code != 200:
            print("Error details:", response.text)
            raise SystemExit(1)

        batch_result = response.json()

        result["batch_responses"].append(batch_result)
        result["prompt_results"].extend(
            batch_result["prompt_results"]
        )

elapsed = time.perf_counter() - start

print("Total latency:", round(elapsed, 3), "seconds")

assert len(result["prompt_results"]) == len(concepts), (
    "Incomplete concept results"
)

output = Path("reports/roboflow_smoke_rle_02")
output.mkdir(parents=True, exist_ok=True)

(output / "response.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

total = 0

for group in result["prompt_results"]:
    label = group.get("echo", {}).get("text", "unknown")
    predictions = group.get("predictions", [])

    total += len(predictions)

    print(f"\n{label}: {len(predictions)} detections")

    for prediction in predictions:
        print("  Confidence:", prediction.get("confidence"))
        print("  Fields:", list(prediction.keys()))

print("\nTotal detections:", total)

assert hashlib.sha256(
    IMAGE.read_bytes()
).hexdigest() == original_hash

print("Original photograph integrity: PASS")
print("Response saved:", output / "response.json")
