
from pathlib import Path
from PIL import Image
import argparse
import sys

"""Split mjp.png (grid of mahjong tile patterns) into individual tile PNGs.

Each tile is 80x129 pixels. Grid is 10 columns (wide) by 4 rows (tall) => 40 slots,
but only the first 37 contain tiles (the last 3 are empty).

Order: left-to-right, top-to-bottom. Labels to produce (in order):
  0m..9m, 0p..9p, 0s..9s, 1z..7z  (total 10+10+10+7 = 37)

Saves files named like: 0m.png, 1m.png, ..., 7z.png into output directory.
"""


TILE_W = 40.8
TILE_H = 56.6
COLUMNS = 7  # width (long)
ROWS = 6     # height (wide)
TOTAL_TILES = 37


def make_labels():
    labels = [f"{i}m" for i in range(10)]
    labels += [f"{i}p" for i in range(10)]
    labels += [f"{i}s" for i in range(10)]
    
    
    labels += [f"{i}z" for i in range(1, 8)]
    assert len(labels) == TOTAL_TILES
    return labels


def split_image(input_path: Path, out_dir: Path):
    if not input_path.exists():
        print(f"Input image not found: {input_path}")
        sys.exit(2)

    out_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(input_path)
    img_w, img_h = img.size
    expected_w = COLUMNS * TILE_W
    expected_h = ROWS * TILE_H
    if img_w < expected_w or img_h < expected_h:
        print(f"Warning: image smaller than expected grid size ({img_w}x{img_h} < {expected_w}x{expected_h}).")

    labels = make_labels()
    idx = 0
    for row in range(ROWS):
        for col in range(COLUMNS):
            if idx >= len(labels):
                break
            left = col * TILE_W
            upper = row * TILE_H
            right = left + TILE_W
            lower = upper + TILE_H
            cropped = img.crop((left, upper, right, lower))
            label = labels[idx]
            out_path = out_dir / f"{label}.png"
            # Ensure PNG and preserve alpha if present
            cropped.save(out_path, format="PNG")
            print(f"Saved {out_path}")
            idx += 1
        if idx >= len(labels):
            break

    print(f"Done: saved {idx} tiles to {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Split hand_ui.png into individual mahjong tile PNGs")
    parser.add_argument("input", nargs="?", default="mjp.png", help="Input image path (default: hand_ui.png)")
    parser.add_argument("--out", "-o", default="discards", help="Output directory (default: ./tiles)")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    out_dir = Path(args.out)
    split_image(input_path, out_dir)


if __name__ == "__main__":
    main()
