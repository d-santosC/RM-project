"""
Make the printable markers (A4 PDF, print at 100% / "actual size", NOT "fit to page").

    python markers.py                 -> markers_a4.pdf (+ PNG)

Page contents: the 4 corner markers (IDs 0..3) and the robot marker (ID 10),
each with its white border, ID label and an arrow showing which way is "up",
plus a 100 mm line to check the printer didn't scale the page.

Where they go:
  * corners: centres at the corners of the drawing area, ALL with the arrow
    pointing the same way (towards marker 3 / the top of the paper), in this order
        3 ---- 2
        |      |
        0 ---- 1
    then measure the distance between centres -> PAPER_W, PAPER_H in config.py
  * robot: on top of the Thymio, behind the pen hole, arrow pointing to the
    robot's FRONT. calibrate.py measures exactly where it ended up.
"""
import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

import config
from common import aruco_marker_image

DPI = 300
MM = DPI / 25.4


def font(size_px):
    try:
        return ImageFont.load_default(size=size_px)
    except TypeError:                     # old Pillow
        return ImageFont.load_default()


def marker_tile(dictionary, mid, size_mm, label):
    side = int(round(size_mm * MM))
    quiet = int(round(6 * MM))           # white border the detector needs
    img = aruco_marker_image(dictionary, mid, side)
    tile = Image.new("L", (side + 2 * quiet, side + 2 * quiet + int(14 * MM)), 255)
    tile.paste(Image.fromarray(img), (quiet, quiet))
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, tile.width - 1, side + 2 * quiet - 1], outline=170, width=2)   # cut line
    y = side + 2 * quiet + int(2 * MM)
    d.text((int(2 * MM), y), label, fill=0, font=font(int(3.2 * MM)))
    # "up" arrow
    ax = tile.width - int(6 * MM)
    d.line([ax, y + int(10 * MM), ax, y], fill=0, width=6)
    d.polygon([(ax - int(2 * MM), y + int(3 * MM)), (ax + int(2 * MM), y + int(3 * MM)), (ax, y)], fill=0)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="markers_a4")
    args = ap.parse_args()

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
    page = Image.new("L", (int(210 * MM), int(297 * MM)), 255)
    d = ImageDraw.Draw(page)
    d.text((int(12 * MM), int(8 * MM)), f"Thymio M3 markers ({config.ARUCO_DICT}) - print at 100% (actual size)",
           fill=0, font=font(int(4 * MM)))

    names = {config.CORNER_IDS[0]: "bottom-left", config.CORNER_IDS[1]: "bottom-right",
             config.CORNER_IDS[2]: "top-right", config.CORNER_IDS[3]: "top-left"}
    tiles = [marker_tile(dictionary, i, config.CORNER_MARKER_MM, f"ID {i} corner {names[i]}")
             for i in config.CORNER_IDS]
    tiles.append(marker_tile(dictionary, config.ROBOT_ID, config.ROBOT_MARKER_MM,
                             f"ID {config.ROBOT_ID} ROBOT (arrow = front)"))
    x0, y0 = int(12 * MM), int(20 * MM)
    gap = int(8 * MM)
    x, y = x0, y0
    for t in tiles:
        if x + t.width > page.width - x0:
            x, y = x0, y + t.height + gap
        page.paste(t, (x, y))
        x += t.width + gap

    # scale check
    yl = page.height - int(25 * MM)
    d.line([x0, yl, x0 + int(100 * MM), yl], fill=0, width=4)
    for k in range(11):
        xx = x0 + int(k * 10 * MM)
        d.line([xx, yl - int(3 * MM), xx, yl], fill=0, width=3)
    d.text((x0, yl + int(2 * MM)), "this line must measure exactly 100 mm", fill=0, font=font(int(3.5 * MM)))
    d.text((x0, yl - int(12 * MM)),
           f"corner markers {config.CORNER_MARKER_MM:.0f} mm, robot marker {config.ROBOT_MARKER_MM:.0f} mm "
           f"(black square side)", fill=0, font=font(int(3.2 * MM)))

    out = Path(args.out)
    page.save(out.with_suffix(".pdf"), resolution=DPI)
    page.save(out.with_suffix(".png"), dpi=(DPI, DPI))
    print("saved", out.with_suffix(".pdf"), "and", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
