
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image, ImageOps
from pycocotools import mask as mask_utils


# Set this to the exact photograph used in test_roboflow.py
IMAGE_PATH = Path(r"C:\Users\Admin\Desktop\User\Project\AI_Assisted_CrimeInvestigation_and_Evidence_Analysis\data\models\evaluation\Mock_Crime_Scene_Photos\Unlabelled\Screenshot 2026-12-10 195820.png")

OUTPUT_DIR = Path("reports/roboflow_smoke_rle_02")
RESPONSE_PATH = OUTPUT_DIR / "response.json"

with RESPONSE_PATH.open("r", encoding="utf-8") as f:
    result = json.load(f)

with Image.open(IMAGE_PATH) as source:
    image = np.array(
        ImageOps.exif_transpose(source).convert("RGB")
    )

height, width = image.shape[:2]

detections = []

for prompt in result["prompt_results"]:
    label = prompt["echo"]["text"]

    for prediction in prompt["predictions"]:
        rle = prediction["masks"]

        assert prediction["format"] == "rle"
        assert rle["size"] == [height, width]

        mask = mask_utils.decode({
            "size": rle["size"],
            "counts": rle["counts"].encode("ascii")
        }).astype(bool)

        assert mask.shape == (height, width)
        assert mask.any()

        ys, xs = np.where(mask)

        detections.append({
            "label": label,
            "confidence": prediction["confidence"],
            "mask": mask,
            "bbox": (
                int(xs.min()),
                int(ys.min()),
                int(xs.max()) + 1,
                int(ys.max()) + 1
            )
        })

print(f"Image dimensions: {width} x {height}")
print(f"Decoded detections: {len(detections)}")

labels = sorted({d["label"] for d in detections})
cmap = plt.get_cmap("tab20")

colors = {
    label: cmap(i % 20)[:3]
    for i, label in enumerate(labels)
}


def draw_predictions(mode):
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.imshow(image)

    for detection in detections:
        label = detection["label"]
        confidence = detection["confidence"]
        color = colors[label]
        x1, y1, x2, y2 = detection["bbox"]

        if mode == "segmentation":
            overlay = np.zeros((height, width, 4))
            overlay[detection["mask"]] = (*color, 0.45)
            ax.imshow(overlay)

            ax.contour(
                detection["mask"].astype(float),
                levels=[0.5],
                colors=[color],
                linewidths=0.8
            )

        elif mode == "bounding_boxes":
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
                "alpha": 0.9,
                "edgecolor": "none",
                "pad": 2
            }
        )

    ax.set_title(
        f"Roboflow SAM 3 — {mode.replace('_', ' ').title()}"
        f"\n{len(detections)} raw detection candidates",
        fontsize=14
    )

    ax.axis("off")
    fig.tight_layout()

    path = OUTPUT_DIR / f"{mode}.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.1
    )

    plt.close(fig)
    print(f"Saved: {path}")


Image.fromarray(image).save(OUTPUT_DIR / "original.png")

draw_predictions("bounding_boxes")
draw_predictions("segmentation")

print("Visualization complete.")
