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
)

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

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_threshed = cv2.threshold(roi_gray, lower, upper, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(roi_threshed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois = []
    boxes_temp = []

    for contour in contours:
        if cv2.contourArea(contour) > 500:
            x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
            aspect_ratio = w_rect / h_rect

            if ((ASPECT_RATIO_1 - BUFFER <= aspect_ratio <= ASPECT_RATIO_1 + BUFFER) or
                (ASPECT_RATIO_2 - BUFFER <= aspect_ratio <= ASPECT_RATIO_2 + BUFFER) or True):
                roi_tile = roi[y_rect:y_rect + h_rect, x_rect:x_rect + w_rect]
                roi_img = Image.fromarray(roi_tile)
                rois.append(roi_img)
                boxes_temp.append([x + x_rect, y + y_rect,
                                   x + x_rect + w_rect, y + y_rect + h_rect])

    boxes = []
    labels = []
    probs = []

    for idx, roi_img in enumerate(rois):
        predictions = pipe(roi_img)
        label = predictions[0]["label"]
        prob = predictions[0]["score"]

        if prob > 0.0:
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


# ---------- MAIN: ANALYZE A SINGLE PNG ----------

def analyze_screenshot(image_path, show_window=True):
    frame = cv2.imread(image_path)
    if frame is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    # If your PNG is just the game window, the coordinates above should line up.
    # If it's a full desktop screenshot, you may need to crop first.

    # Hand + pon area may shift depending on number of melds
    PLAYER_PON_X_TEMP = PLAYER_PON_X
    PLAYER_PON_W_TEMP = PLAYER_PON_W

    # First detect PON/melds to know how much horizontal space to subtract from hand.
    player_pon_boxes, player_pon_labels, player_pon_probs = analyze_region(
        frame, PLAYER_PON_X_TEMP, PLAYER_PON_Y, PLAYER_PON_W_TEMP, PLAYER_PON_H
    )

    pon_width_increase = len(player_pon_labels) * 60
    PLAYER_HAND_W_TEMP = PLAYER_HAND_W - pon_width_increase
    PLAYER_PON_X_TEMP = PLAYER_PON_X - pon_width_increase
    PLAYER_PON_W_TEMP = PLAYER_PON_W + pon_width_increase

    # Now analyze each pool
    player_hand_boxes, player_hand_labels, player_hand_probs = analyze_region(
        frame, PLAYER_HAND_X, PLAYER_HAND_Y, PLAYER_HAND_W_TEMP, PLAYER_HAND_H
    )

    player_throw_boxes, player_throw_labels, player_throw_probs = analyze_region(
        frame, PLAYER_THROW_X, PLAYER_THROW_Y, PLAYER_THROW_W, PLAYER_THROW_H
    )

    right_player_throw_boxes, right_player_throw_labels, right_player_throw_probs = analyze_region(
        frame, RIGHT_PLAYER_THROW_X, RIGHT_PLAYER_THROW_Y,
        RIGHT_PLAYER_THROW_W, RIGHT_PLAYER_THROW_H
    )

    left_player_throw_boxes, left_player_throw_labels, left_player_throw_probs = analyze_region(
        frame, LEFT_PLAYER_THROW_X, LEFT_PLAYER_THROW_Y,
        LEFT_PLAYER_THROW_W, LEFT_PLAYER_THROW_H
    )

    opposite_player_throw_boxes, opposite_player_throw_labels, opposite_player_throw_probs = analyze_region(
        frame, OPPOSITE_PLAYER_THROW_X, OPPOSITE_PLAYER_THROW_Y,
        OPPOSITE_PLAYER_THROW_W, OPPOSITE_PLAYER_THROW_H
    )

    # Collect everything in a dict for you to use programmatically
    all_labels = {
        "player_hand": player_hand_labels,
        "player_pon": player_pon_labels,
        "player_discard": player_throw_labels,
        "right_discard": right_player_throw_labels,
        "opposite_discard": opposite_player_throw_labels,
        "left_discard": left_player_throw_labels,
    }

    print("Player hand:", player_hand_labels)
    print("Player pon/melds:", player_pon_labels)
    print("Player discard pool:", player_throw_labels)
    print("Right player's discards:", right_player_throw_labels)
    print("Opposite player's discards:", opposite_player_throw_labels)
    print("Left player's discards:", left_player_throw_labels)

    # Optional visualization
    if show_window:
        # Draw pool region bounding boxes
        cv2.rectangle(frame, (PLAYER_HAND_X, PLAYER_HAND_Y), 
                      (PLAYER_HAND_X + PLAYER_HAND_W_TEMP, PLAYER_HAND_Y + PLAYER_HAND_H), 
                      (255, 0, 255), 2)  # Magenta for player hand
        cv2.rectangle(frame, (PLAYER_PON_X_TEMP, PLAYER_PON_Y), 
                      (PLAYER_PON_X_TEMP + PLAYER_PON_W_TEMP, PLAYER_PON_Y + PLAYER_PON_H), 
                      (255, 165, 0), 2)  # Orange for player pon
        cv2.rectangle(frame, (PLAYER_THROW_X, PLAYER_THROW_Y), 
                      (PLAYER_THROW_X + PLAYER_THROW_W, PLAYER_THROW_Y + PLAYER_THROW_H), 
                      (0, 255, 255), 2)  # Cyan for player discard
        cv2.rectangle(frame, (RIGHT_PLAYER_THROW_X, RIGHT_PLAYER_THROW_Y), 
                      (RIGHT_PLAYER_THROW_X + RIGHT_PLAYER_THROW_W, RIGHT_PLAYER_THROW_Y + RIGHT_PLAYER_THROW_H), 
                      (255, 255, 0), 2)  # Yellow for right player
        cv2.rectangle(frame, (LEFT_PLAYER_THROW_X, LEFT_PLAYER_THROW_Y), 
                      (LEFT_PLAYER_THROW_X + LEFT_PLAYER_THROW_W, LEFT_PLAYER_THROW_Y + LEFT_PLAYER_THROW_H), 
                      (0, 255, 0), 2)  # Green for left player
        cv2.rectangle(frame, (OPPOSITE_PLAYER_THROW_X, OPPOSITE_PLAYER_THROW_Y), 
                      (OPPOSITE_PLAYER_THROW_X + OPPOSITE_PLAYER_THROW_W, OPPOSITE_PLAYER_THROW_Y + OPPOSITE_PLAYER_THROW_H), 
                      (255, 0, 0), 2)  # Blue for opposite player
        
        # Draw tile detection boxes
        draw_boxes(frame, player_hand_boxes, player_hand_labels, player_hand_probs)
        draw_boxes(frame, player_pon_boxes, player_pon_labels, player_pon_probs)
        draw_boxes(frame, player_throw_boxes, player_throw_labels, player_throw_probs)
        draw_boxes(frame, right_player_throw_boxes, right_player_throw_labels, right_player_throw_probs)
        draw_boxes(frame, left_player_throw_boxes, left_player_throw_labels, left_player_throw_probs)
        draw_boxes(frame, opposite_player_throw_boxes, opposite_player_throw_labels, opposite_player_throw_probs)

        cv2.imwrite("screenshot_annotated.png", frame)
        print("Annotated screenshot saved to screenshot_annotated.png")

    return all_labels


if __name__ == "__main__":
    # change this to your PNG path
    labels = analyze_screenshot("../samples/sample0.webp", show_window=True)
