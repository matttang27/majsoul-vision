# %%

# %%
import time

import cv2
from PIL import Image, ImageGrab
import pygetwindow as gw
import numpy as np
import pyautogui
from transformers import pipeline
from tools import make_prediction
from tools import translate_to_vision
from tools import create_reverse_translation_dict
import keyboard
import torch
import torch.nn as nn
from safetensors.torch import load_file
# Load model directly
from transformers import AutoModel
class ImprovedNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(ImprovedNN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.PReLU(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.PReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.PReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.PReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.model(x)


if torch.cuda.is_available():
    print("CUDA available")
    device = torch.device("cuda")
else:
    print("No CUDA")
    device = torch.device("cpu")

pipe = pipeline("image-classification", model="pjura/mahjong_soul_vision", device=device)

input_dim = 204
output_dim = 34
model = ImprovedNN(input_dim=input_dim, output_dim=output_dim)

model_path = "model.safetensors"
state_dict = load_file(model_path)

model.load_state_dict(state_dict)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

global_debug = False
model.to(device)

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


use_gpu = torch.cuda.is_available()

ASPECT_RATIO_1 = 0.6
ASPECT_RATIO_2 = 1.5
BUFFER = 0.1

if use_gpu:
    print("Using CUDA")


def nothing(x):
    pass


# Get the window by its title. Adjust this to the title of the window you want to capture.
window_title = "MahjongSoul"
try:
    window = gw.getWindowsWithTitle(window_title)[0]
except IndexError:
    raise Exception(f"No window with title '{window_title}' found.")

if global_debug:
    cv2.namedWindow('Trackbars')
    cv2.createTrackbar('Lower', 'Trackbars', 0, 255, nothing)
    cv2.createTrackbar('Upper', 'Trackbars', 255, 255, nothing)


def analyze_region(frame, x, y, w, h, lower=150, upper=255, debug=False):
    if global_debug:
        lower = cv2.getTrackbarPos('Lower', 'Trackbars')
        upper = cv2.getTrackbarPos('Upper', 'Trackbars')

    # Extract the region
    roi = frame[y:y + h, x:x + w]

    # Debugging: Überprüfen Sie die Größe und den Inhalt der ROI
    if roi.size == 0:
        print(f"ROI is empty for coordinates x: {x}, y: {y}, w: {w}, h: {h}")
        return [], [], []

    # Überprüfen Sie, ob die ROI leer ist
    if roi is None or roi.size == 0:
        return [], [], []

    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, roi_threshed = cv2.threshold(roi_gray, lower, upper, cv2.THRESH_BINARY)
    rois = []  # Liste zur Sammlung von Regionen von Interesse (ROIs)
    boxes_temp = []  # Temporäre Liste zur Sammlung von Bounding-Box-Koordinaten
    contours, _ = cv2.findContours(roi_threshed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) > 500:
            x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contour)
            aspect_ratio = w_rect / h_rect

            if (ASPECT_RATIO_1 - BUFFER <= aspect_ratio <= ASPECT_RATIO_1 + BUFFER) or \
                    (ASPECT_RATIO_2 - BUFFER <= aspect_ratio <= ASPECT_RATIO_2 + BUFFER) or True:
                # Extract the region of interest and predict
                roi_tile = roi[y_rect:y_rect + h_rect, x_rect:x_rect + w_rect]
                roi_img = Image.fromarray(roi_tile)
                if debug:
                    cv2.imshow("tile_watcher", roi_tile)

                rois.append(roi_img)
                boxes_temp.append([x + x_rect, y + y_rect, x + x_rect + w_rect, y + y_rect + h_rect])  # Add the offset

    boxes = []
    probs = []
    labels = []
    if rois:
        for idx, roi_img in enumerate(rois):  # idx hinzugefügt
            predictions = pipe(roi_img)

            label = predictions[0]['label']
            prob = predictions[0]['score']

            if prob > 0.0:
                boxes.append(boxes_temp[idx])  # idx wird hier verwendet
                probs.append(prob)
                labels.append(label)
    return boxes, labels, probs


def translate_boxes_to_tensors(all_boxes):
    # Ein leeres Array mit der Größe 6x34 erstellen
    tensor_array = torch.zeros((6, 34))

    # Konvertierungsfunktion für die Labels
    def label_to_index(label):
        return create_reverse_translation_dict().get(label, "Invalid label")

    # POVs Hand
    player_hand_labels = all_boxes.get("player_hand_labels", [])
    for label in player_hand_labels:
        tensor_array[0, label_to_index(label)] += 1

    # POVs Meldungen
    player_pon_labels = all_boxes.get("player_pon_labels", [])
    for label in player_pon_labels:
        tensor_array[1, label_to_index(label)] += 1

    # Pools der vier Spieler
    pools_labels = [
        all_boxes.get("player_throw_labels", []),
        all_boxes.get("right_player_throw_labels", []),
        all_boxes.get("opposite_player_throw_labels", []),
        all_boxes.get("left_player_throw_labels", [])
    ]
    for i, pool_labels in enumerate(pools_labels):
        for label in pool_labels:
            tensor_array[2 + i, label_to_index(label)] += 1

    return tensor_array


def draw_transparent_box(image, box, color, alpha):
    # Zeichnen eines transparenten Rechtecks auf das Bild
    overlay = image.copy()
    cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), color, -1)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)


def click_hand_tile(all_boxes, frame):
    player_hand_boxes = all_boxes.get("player_hand", [])
    player_hand_labels = all_boxes.get("player_hand_labels", [])
    player_pon_boxes = all_boxes.get("player_pon", [])
    player_pon_labels = all_boxes.get("player_pon_labels", [])
    player_throw_boxes = all_boxes.get("player_throw", [])
    player_throw_labels = all_boxes.get("player_throw_labels", [])
    right_player_throw_boxes = all_boxes.get("right_player_throw", [])
    right_player_throw_labels = all_boxes.get("right_player_throw_labels", [])
    left_player_throw_boxes = all_boxes.get("left_player_throw", [])
    left_player_throw_labels = all_boxes.get("left_player_throw_labels", [])
    opposite_player_throw_boxes = all_boxes.get("opposite_player_throw", [])
    opposite_player_throw_labels = all_boxes.get("opposite_player_throw_labels", [])

    if not player_hand_boxes or not player_hand_labels:
        return

    translated_tensor = translate_boxes_to_tensors(all_boxes)
    # Stellen Sie sicher, dass Ihre make_prediction Funktion die Rohwahrscheinlichkeiten zurückgibt
    probs = make_prediction(model, translated_tensor)

    # Sortieren Sie die Wahrscheinlichkeiten in absteigender Reihenfolge und erhalten Sie die Indizes
    sorted_indices = probs.argsort(descending=True)
    sorted_indices = sorted_indices.squeeze()

    guess_count = 0
    # Überprüfen Sie die Top-n Vorhersagen
    for idx in sorted_indices:
        idx = idx.item()
        predicted_tile_str = translate_to_vision(idx)
        # print("Player hand labels:", player_hand_labels)
        # print("Top 5 predicted indices:", sorted_indices[:5])
        # print("Top 5 predicted tiles:", [translate_to_vision(idx) for idx in sorted_indices[:5]])
        guess_count = guess_count + 1
        if predicted_tile_str in player_hand_labels:
            # Wenn Sie eine Übereinstimmung gefunden haben, brechen Sie ab und führen Sie Ihre Aktionen aus
            tile_idx = player_hand_labels.index(predicted_tile_str)
            box = player_hand_boxes[tile_idx]
            label = player_hand_labels[tile_idx]

            # Drucken des ausgewählten Labels
            print(f"Selected tile: {label} at {guess_count} guess.")

            startX, startY, endX, endY = box

            # Berechnen Sie die Mitte der Box
            center_x = startX + (endX - startX) // 2 + window.left  # add the window's left coordinate
            center_y = startY + (endY - startY) // 2 + window.top  # add the window's top coordinate

            # Verschieben Sie die Maus zur Position der Mitte und führen Sie einen Klick aus

            # Überprüfen Sie den Status der Num Lock-Taste
            if keyboard.is_pressed('space'):
                pyautogui.moveTo(center_x, center_y)
                pyautogui.sleep(0.3)
                # Führen Sie einen Klick aus, wenn Num Lock aktiviert ist
                pyautogui.click(center_x, center_y)

            else:
                draw_transparent_box(frame, (startX, startY, endX, endY), (0, 0, 255), 0.3)
            break
    else:
        print("No matching tile found in player_hand_labels")


def get_color_based_on_probability(prob):
    # Umwandeln des Wahrscheinlichkeitswertes in eine Farbe von Grün zu Rot
    # Bei prob=1, wird es grün sein, bei prob=0 wird es rot sein
    return (int(255 * (1 - prob)), int(255 * prob), 0)


def draw_boxes(frame, boxes, labels, probs):
    for box, label, prob in zip(boxes, labels, probs):
        startX, startY, endX, endY = box
        color = get_color_based_on_probability(prob)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
        text = f"{label} ({prob:.2f})"  # Zeigt das Label und die Wahrscheinlichkeit in der Form "label (0.99)"

        # Text background
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.rectangle(frame, (startX, startY - 20), (startX + text_width, startY - 20 + text_height), (0, 0, 0), -1)

        # Draw text with white color
        cv2.putText(frame, text, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


PLAYER_PON_X_TEMP = PLAYER_PON_X
PLAYER_PON_W_TEMP = PLAYER_PON_W
while True:
    screenshot = ImageGrab.grab(bbox=(window.left, window.top, window.right, window.bottom), all_screens=True)
    frame = np.array(screenshot)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Analyze regions and get boxes, labels, and probabilities
    player_pon_boxes, player_pon_labels, player_pon_probs = analyze_region(frame, PLAYER_PON_X_TEMP, PLAYER_PON_Y,
                                                                           PLAYER_PON_W_TEMP, PLAYER_PON_H)
    pon_width_increase = len(player_pon_labels) * 60
    PLAYER_HAND_W_TEMP = PLAYER_HAND_W - pon_width_increase
    PLAYER_PON_X_TEMP = PLAYER_PON_X - pon_width_increase
    PLAYER_PON_W_TEMP = PLAYER_PON_W + pon_width_increase

    player_hand_boxes, player_hand_labels, player_hand_probs = analyze_region(frame, PLAYER_HAND_X, PLAYER_HAND_Y,
                                                                              PLAYER_HAND_W_TEMP, PLAYER_HAND_H)
    player_throw_boxes, player_throw_labels, player_throw_probs = analyze_region(frame, PLAYER_THROW_X, PLAYER_THROW_Y,
                                                                                 PLAYER_THROW_W, PLAYER_THROW_H)
    right_player_throw_boxes, right_player_throw_labels, right_player_throw_probs = analyze_region(frame,
                                                                                                   RIGHT_PLAYER_THROW_X,
                                                                                                   RIGHT_PLAYER_THROW_Y,
                                                                                                   RIGHT_PLAYER_THROW_W,
                                                                                                   RIGHT_PLAYER_THROW_H)
    left_player_throw_boxes, left_player_throw_labels, left_player_throw_probs = analyze_region(frame,
                                                                                                LEFT_PLAYER_THROW_X,
                                                                                                LEFT_PLAYER_THROW_Y,
                                                                                                LEFT_PLAYER_THROW_W,
                                                                                                LEFT_PLAYER_THROW_H)
    opposite_player_throw_boxes, opposite_player_throw_labels, opposite_player_throw_probs = analyze_region(frame,
                                                                                                            OPPOSITE_PLAYER_THROW_X,
                                                                                                            OPPOSITE_PLAYER_THROW_Y,
                                                                                                            OPPOSITE_PLAYER_THROW_W,
                                                                                                            OPPOSITE_PLAYER_THROW_H)
    # Draw bounding boxes, labels, and probabilities
    draw_boxes(frame, player_hand_boxes, player_hand_labels, player_hand_probs)
    draw_boxes(frame, player_pon_boxes, player_pon_labels, player_pon_probs)
    draw_boxes(frame, player_throw_boxes, player_throw_labels, player_throw_probs)
    draw_boxes(frame, right_player_throw_boxes, right_player_throw_labels, right_player_throw_probs)
    draw_boxes(frame, left_player_throw_boxes, left_player_throw_labels, left_player_throw_probs)
    draw_boxes(frame, opposite_player_throw_boxes, opposite_player_throw_labels, opposite_player_throw_probs)

    cv2.rectangle(frame, (PLAYER_HAND_X, PLAYER_HAND_Y),
                  (PLAYER_HAND_X + PLAYER_HAND_W_TEMP, PLAYER_HAND_Y + PLAYER_HAND_H),
                  (0, 255, 0), 2)
    cv2.rectangle(frame, (PLAYER_PON_X_TEMP, PLAYER_PON_Y),
                  (PLAYER_PON_X_TEMP + PLAYER_PON_W_TEMP, PLAYER_PON_Y + PLAYER_PON_H),
                  (255, 255, 0), 2)

    cv2.rectangle(frame, (PLAYER_THROW_X, PLAYER_THROW_Y),
                  (PLAYER_THROW_X + PLAYER_THROW_W, PLAYER_THROW_Y + PLAYER_THROW_H),
                  (0, 0, 255), 2)

    # Zeichnen Sie die Boxen für die anderen Spieler
    cv2.rectangle(frame, (RIGHT_PLAYER_THROW_X, RIGHT_PLAYER_THROW_Y),
                  (RIGHT_PLAYER_THROW_X + RIGHT_PLAYER_THROW_W, RIGHT_PLAYER_THROW_Y + RIGHT_PLAYER_THROW_H),
                  (255, 0, 0), 2)  # Blaue Farbe für den rechten Spieler
    cv2.rectangle(frame, (LEFT_PLAYER_THROW_X, LEFT_PLAYER_THROW_Y),
                  (LEFT_PLAYER_THROW_X + LEFT_PLAYER_THROW_W, LEFT_PLAYER_THROW_Y + LEFT_PLAYER_THROW_H),
                  (0, 255, 255), 2)  # Gelbe Farbe für den linken Spieler
    cv2.rectangle(frame, (OPPOSITE_PLAYER_THROW_X, OPPOSITE_PLAYER_THROW_Y),
                  (
                      OPPOSITE_PLAYER_THROW_X + OPPOSITE_PLAYER_THROW_W,
                      OPPOSITE_PLAYER_THROW_Y + OPPOSITE_PLAYER_THROW_H),
                  (255, 0, 255), 2)  # Violette Farbe für den gegenüberliegenden Spieler

    all_boxes = {
        "player_hand": player_hand_boxes,
        "player_hand_labels": player_hand_labels,
        "player_pon": player_pon_boxes,
        "player_pon_labels": player_pon_labels,
        "player_throw": player_throw_boxes,
        "player_throw_labels": player_throw_labels,
        "right_player_throw": right_player_throw_boxes,
        "right_player_throw_labels": right_player_throw_labels,
        "left_player_throw": left_player_throw_boxes,
        "left_player_throw_labels": left_player_throw_labels,
        "opposite_player_throw": opposite_player_throw_boxes,
        "opposite_player_throw_labels": opposite_player_throw_labels
    }

    if len(player_hand_labels) + len(player_pon_labels) >= 14:
        print("Your turn!")
        click_hand_tile(all_boxes, frame)
        time.sleep(1)

    if global_debug:
        # Erstellt die Trackbars
        lower = cv2.getTrackbarPos('Lower', 'Trackbars')
        upper = cv2.getTrackbarPos('Upper', 'Trackbars')

    if global_debug:
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Graustufen-Frame
        _, frame_threshed = cv2.threshold(frame_gray, lower, upper, cv2.THRESH_BINARY)
        cv2.imshow("Full Frame Gray", frame_gray)  # Zeigt den grauen Frame
        cv2.imshow("Full Frame Threshold", frame_threshed)
    else:
        cv2.imshow("Mahjong Tile Recognition v2", frame)
    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    # time.sleep(2)
cv2.destroyAllWindows()

# %%

# %%
