import cv2
import numpy as np
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
AKA_REDNESS_THRESHOLDS = {
    # Threshold is the minimum red pixel ratio required to treat the tile as aka
    "m": 0.15,
    "p": 0.10,
    "s": 0.20,
}
RED_HSV_RANGES = (
    (np.array([0, 70, 60]), np.array([10, 255, 255])),
    (np.array([170, 70, 60]), np.array([180, 255, 255])),
)

def load_sample_image(filename: str):
    
    img_bgr = cv2.imread(BASE_DIR / "samples" / filename)
    if img_bgr is None:
        raise RuntimeError(f"Could not read image at {filename}")
    # convert to grayscale for template matching
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return img_bgr, img_gray


def _clip_bbox(x, y, w, h, width, height):
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + w)
    y1 = min(height, y + h)
    return x0, y0, x1, y1


def calculate_red_ratio(img_bgr, x, y, w, h):
    h_img, w_img = img_bgr.shape[:2]
    x0, y0, x1, y1 = _clip_bbox(x, y, w, h, w_img, h_img)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    region = img_bgr[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0

    region_hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    red_mask = np.zeros(region.shape[:2], dtype=np.uint8)
    for lower, upper in RED_HSV_RANGES:
        red_mask |= cv2.inRange(region_hsv, lower, upper)

    red_ratio = cv2.countNonZero(red_mask) / red_mask.size
    return float(red_ratio)


def _should_check_redness(tile_name):
    return tile_name and len(tile_name) >= 2 and tile_name[0] in {"0", "5"}


def _get_threshold_for_tile(tile_name):
    if not tile_name or len(tile_name) < 2:
        return None
    suit = tile_name[1]
    return AKA_REDNESS_THRESHOLDS.get(suit)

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


def verify_red_detections(img_bgr, detections_by_name):
    adjusted = {}

    for name, detection_list in detections_by_name.items():
        for detection in detection_list:
            x, y, score, w_tpl, h_tpl = detection
            new_name = name
            red_ratio = None

            if _should_check_redness(name):
                threshold = _get_threshold_for_tile(name)
                if threshold is not None:
                    red_ratio = calculate_red_ratio(img_bgr, x, y, w_tpl, h_tpl)
                    if name.startswith("0") and red_ratio < threshold:
                        print(
                            f"Removed supposed aka {name} at ({x},{y}) (red ratio {red_ratio:.2f} < {threshold:.2f})"
                        )
                        continue
                    elif name.startswith("5") and red_ratio >= threshold:
                        print(
                            f"Removed normal {name} at ({x},{y}) (red ratio {red_ratio:.2f} >= {threshold:.2f})"
                        )
                        continue

            adjusted.setdefault(new_name, []).append((x, y, score, w_tpl, h_tpl, red_ratio))

    return adjusted


def count_tiles_in_image(img_bgr, img_gray, templates, threshold):
    counts = {name: 0 for name in templates.keys()}
    raw_detections = {}

    for name, tpl_gray in templates.items():
        detections = match_single_tile_multiscale(
            img_gray,
            tpl_gray,
            threshold=threshold,
            min_distance=10,
            scales=(0.64,1.17),
        )
        raw_detections[name] = detections

    verified_detections = verify_red_detections(img_bgr, raw_detections)
    for name, dets in verified_detections.items():
        counts[name] = len(dets)

    for name in sorted(counts.keys()):
        print(f"{name}: {counts[name]} matches")

    return counts, verified_detections


def draw_detections(img_bgr, all_detections, out_path="debug_output.png"):
    
    debug_img = img_bgr.copy()

    for name, detections in all_detections.items():
        for detection in detections:
            if len(detection) == 5:
                x, y, score, w_tpl, h_tpl = detection
                red_ratio = None
            else:
                x, y, score, w_tpl, h_tpl, red_ratio = detection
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
                (x, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_img,
                f"{w_tpl}x{h_tpl}",
                (x, y - 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            if red_ratio is not None:
                cv2.putText(
                    debug_img,
                    f"R:{red_ratio:.2f}",
                    (x, y - 39),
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
    counts, detections = count_tiles_in_image(img_bgr, img_gray, templates, threshold=0.80)

    print("\nFinal counts (non-zero):")
    for name, count in sorted(counts.items()):
        if count > 0:
            print(f"{name}: {count}")

    # Optional: draw a debug image to see boxes
    draw_detections(img_bgr, detections, out_path=BASE_DIR / "debug_output.png")


if __name__ == "__main__":
    main()
