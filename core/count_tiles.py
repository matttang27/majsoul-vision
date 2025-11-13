import cv2
import numpy as np
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def load_sample_image(filename: str):
    
    img_bgr = cv2.imread(BASE_DIR / "samples" / filename)
    if img_bgr is None:
        raise RuntimeError(f"Could not read image at {filename}")
    # convert to grayscale for template matching
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return img_bgr, img_gray

def load_tile_templates():
    tiles_path = BASE_DIR / "templates" / "tiles"
    if not tiles_path.exists():
        raise RuntimeError(f"Tiles folder not found: {tiles_path}")

    templates = {}  # name -> grayscale image

    for entry in tiles_path.iterdir():
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in [".png", ".jpg", ".jpeg", ".webp"]:
            continue

        name = entry.stem  # e.g. "1m" from "1m.png"

        if (name == "5z"):
            continue #skip white dragon for now
        tpl = cv2.imread(str(entry), cv2.IMREAD_GRAYSCALE)
        if tpl is None:
            print(f"Warning: could not read template {entry}")
            continue
        templates[name] = tpl

    if not templates:
        raise RuntimeError("No templates loaded from tiles/")

    print(f"Loaded {len(templates)} templates:", ", ".join(sorted(templates.keys())))
    return templates

def match_single_tile_multiscale(
    img_gray,
    template_gray,
    threshold,
    min_distance,
    scales,
):
    """
    Try matching this tile template at several scales.
    Returns list of (x, y, score, w_tpl, h_tpl).
    (x, y) is top-left corner of the match in the image.
    """
    h_img, w_img = img_gray.shape[:2]
    detections = []  # (x, y, score, w_tpl, h_tpl)

    for s in scales:
        # Resize template
        h_tpl_orig, w_tpl_orig = template_gray.shape[:2]
        new_w = int(w_tpl_orig * s)
        new_h = int(h_tpl_orig * s)

        # Skip if scaled template is too small or too big
        if new_w < 5 or new_h < 5:
            continue
        if new_w > w_img or new_h > h_img:
            continue

        tpl_scaled = cv2.resize(template_gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Run template matching
        res = cv2.matchTemplate(img_gray, tpl_scaled, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(res >= threshold)

        for (x, y) in zip(xs, ys):
            score = float(res[y, x])
            detections.append((x, y, score, new_w, new_h))

    # Sort all detections (from all scales) by score descending
    detections.sort(key=lambda d: d[2], reverse=True)

    # Non-max suppression across all scales
    kept = []
    for x, y, score, w_tpl, h_tpl in detections:
        too_close = False
        for kx, ky, kscore, kw, kh in kept:
            # distance between top-left corners
            if (kx - x) ** 2 + (ky - y) ** 2 < min_distance ** 2:
                too_close = True
                break
        if not too_close:
            kept.append((x, y, score, w_tpl, h_tpl))

    return kept


def count_tiles_in_image(img_gray, templates, threshold):
    counts = {}
    all_detections = {}

    for name, tpl_gray in templates.items():
        detections = match_single_tile_multiscale(
            img_gray,
            tpl_gray,
            threshold=threshold,
            min_distance=10,
            scales=(1.1,2.0),
        )
        all_detections[name] = detections
        counts[name] = len(detections)
        print(f"{name}: {len(detections)} matches")

    return counts, all_detections


def draw_detections(img_bgr, all_detections, out_path="debug_output.png"):
    debug_img = img_bgr.copy()

    for name, detections in all_detections.items():
        for (x, y, score, w_tpl, h_tpl) in detections:
            cv2.rectangle(debug_img, (x, y), (x + w_tpl, y + h_tpl), (0, 255, 0), 2)
            cv2.putText(
                debug_img,
                name,
                (x, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_img,
                f"{score:.2f}",
                (x, y + h_tpl + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_img,
                f"{w_tpl}x{h_tpl}",
                (x, y + h_tpl + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(out_path, debug_img)
    print(f"Saved debug image to {out_path}")


def main():
    sample_path = "sample0.webp"

    img_bgr, img_gray = load_sample_image(sample_path)
    templates = load_tile_templates()

    # You can tweak the threshold if it misses / over-detects
    counts, detections = count_tiles_in_image(img_gray, templates, threshold=0.80)

    print("\nFinal counts (non-zero):")
    for name, count in sorted(counts.items()):
        if count > 0:
            print(f"{name}: {count}")

    # Optional: draw a debug image to see boxes
    draw_detections(img_bgr, detections, out_path="debug_output.png")


if __name__ == "__main__":
    main()
