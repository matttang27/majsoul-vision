import cv2
import numpy as np
from PIL import Image
from transformers import pipeline
import torch

# ---------- MODEL SETUP ----------

if torch.cuda.is_available():
    print("Using CUDA")
    device_id = 0
else:
    print("Using CPU")
    device_id = -1

# Hugging Face image classifier
pipe = pipeline(
    "image-classification",
    model="krmin/mahjong_soul_vision",
    device=device_id,
    model_kwargs={"local_files_only": False}  # Will cache after first download
)

print("SETUP DONE")
# ---------- CONSTANTS (SAME REGIONS AS BEFORE) ----------

PLAYER_HAND_X = 300
PLAYER_HAND_Y = 1048 - 200
PLAYER_HAND_W = 1250
PLAYER_HAND_H = 200

PLAYER_PON_X = 300 + PLAYER_HAND_W
PLAYER_PON_Y = 1048 - 200
PLAYER_PON_W = 200
PLAYER_PON_H = 200

PLAYER_THROW_X = 790
PLAYER_THROW_Y = 1048 - 490
PLAYER_THROW_W = 350
PLAYER_THROW_H = 250

RIGHT_PLAYER_THROW_X = 1125
RIGHT_PLAYER_THROW_Y = 1048 - 715
RIGHT_PLAYER_THROW_W = 280
RIGHT_PLAYER_THROW_H = 220

LEFT_PLAYER_THROW_X = 530
LEFT_PLAYER_THROW_Y = 1048 - 715
LEFT_PLAYER_THROW_W = 280
LEFT_PLAYER_THROW_H = 220

OPPOSITE_PLAYER_THROW_X = 820
OPPOSITE_PLAYER_THROW_Y = 1048 - 850
OPPOSITE_PLAYER_THROW_W = 300
OPPOSITE_PLAYER_THROW_H = 160

ASPECT_RATIO_1 = 0.6
ASPECT_RATIO_2 = 1.5
BUFFER = 0.1


# ---------- TILE DETECTION IN A REGION ----------

def analyze_region(frame, x, y, w, h, lower=150, upper=255, debug=False):
    """Return (boxes, labels, probs) for tiles detected in a rectangular region."""
    roi = frame[y:y + h, x:x + w]
    if roi is None or roi.size == 0:
        return [], [], []

    # Convert to RGB once for the entire ROI
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_threshed = cv2.threshold(roi_gray, lower, upper, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(roi_threshed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    boxes_temp = []

    for contour in contours:
        if cv2.contourArea(contour) > 1000:
            #if debug:
                #draw_contours(frame, [contour], x, y)
            x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
            aspect_ratio = w_rect / h_rect

            if ((ASPECT_RATIO_1 - BUFFER <= aspect_ratio <= ASPECT_RATIO_1 + BUFFER) or
                (ASPECT_RATIO_2 - BUFFER <= aspect_ratio <= ASPECT_RATIO_2 + BUFFER) or True):
                # Extract from pre-converted RGB image
                roi_tile_rgb = roi_rgb[y_rect:y_rect + h_rect, x_rect:x_rect + w_rect]
                roi_img = Image.fromarray(roi_tile_rgb)
                rois.append(roi_img)
                boxes_temp.append([x + x_rect, y + y_rect,
                                   x + x_rect + w_rect, y + y_rect + h_rect])

    boxes = []
    labels = []
    probs = []

    if len(rois) == 0:
        return boxes, labels, probs

    # Batch process all tiles at once for much faster inference
    all_predictions = pipe(rois)
    
    for idx, predictions in enumerate(all_predictions):
        label = predictions[0]["label"]
        prob = predictions[0]["score"]

        if prob > 0.00:
            boxes.append(boxes_temp[idx])
            labels.append(label)
            probs.append(prob)

    return boxes, labels, probs


# ---------- VISUALIZATION HELPERS (OPTIONAL) ----------

def get_color_based_on_probability(prob):
    # prob = 0 → red, prob = 1 → green
    return (int(255 * (1 - prob)), int(255 * prob), 0)


def draw_boxes(frame, boxes, labels, probs):
    for box, label, prob in zip(boxes, labels, probs):
        startX, startY, endX, endY = box
        color = get_color_based_on_probability(prob)

        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

        text = f"{label} ({prob:.2f})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

        cv2.rectangle(frame, (startX, startY - th - 4),
                      (startX + tw, startY - 2), (0, 0, 0), -1)
        cv2.putText(frame, text, (startX, startY - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def draw_contours(frame, contours, x_offset=0, y_offset=0):
    for contour in contours:
        x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
        startX, startY, endX, endY = (
            x_rect + x_offset,
            y_rect + y_offset,
            x_rect + w_rect + x_offset,
            y_rect + h_rect + y_offset,
        )
        cv2.rectangle(frame, (startX, startY), (endX, endY), (255, 0, 0), 1)
        
        text = f"Area: {cv2.contourArea(contour):.0f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

        cv2.rectangle(frame, (startX, startY - th - 4),
                      (startX + tw, startY - 2), (0, 0, 0), -1)
        cv2.putText(frame, text, (startX, startY - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


# ---------- MAIN: ANALYZE A SINGLE PNG ----------

def analyze_screenshot(image_path, show_window=True):
    frame = cv2.imread(image_path)
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    tile_boxes, tile_labels, tile_probs = analyze_region(
        frame, 0, 0, frame.shape[1], frame.shape[0], debug=True
    )

    # Optional visualization
    if show_window:
        
        
        # Draw tile detection boxes
        draw_boxes(frame, tile_boxes, tile_labels, tile_probs)
        

        cv2.imwrite("screenshot_annotated.png", frame)
        print("Annotated screenshot saved to screenshot_annotated.png")

    return tile_labels


if __name__ == "__main__":
    # change this to your PNG path
    labels = analyze_screenshot("../samples/sample0.webp", show_window=True)
