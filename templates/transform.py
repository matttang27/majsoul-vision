import cv2
import numpy as np

# load your base tile
base = cv2.imread("discards/2m.png")           # your first picture
h, w = base.shape[:2]

# source points: corners of the flat tile
src = np.float32([
    [0, 0],      # top-left
    [w-1, 0],    # top-right
    [w-1, h-1],  # bottom-right
    [0, h-1]     # bottom-left
])

# destination points: shape of a discard tile in perspective
# tweak these numbers until it visually matches your screenshot
top_margin  = int(0.1 * w)   # how much narrower the top is
side_shift  = int(0.1 * w)   # how much the top is shifted sideways
vertical_squish = int(0.23 * h)  # how much shorter the height is
dst = np.float32([
    [0 + side_shift,         0],                 # new top-left
    [w-1 - top_margin + side_shift, 0],          # new top-right
    [w-1,                   h-1 - vertical_squish],                # bottom-right
    [0,                     h-1 - vertical_squish]                 # bottom-left
])

# 3x3 perspective transform matrix
M = cv2.getPerspectiveTransform(src, dst)

# warp the tile
warped = cv2.warpPerspective(base, M, (w, h))

cv2.imwrite("tile_perspective.png", warped)
