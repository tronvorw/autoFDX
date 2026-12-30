"""Identify the mode label above the centre of the expanded speed control."""

from functools import lru_cache

import cv2
import numpy as np


# A saved box may be much smaller than the expanded control, and may be
# slightly off-centre. The scan extends above the click point, never below it.
_SCAN_X_RADIUS = 1.25
_SCAN_Y_ABOVE = 1.25
_LABEL_X_TOLERANCE = .20
_LABEL_Y_FARTHEST = 1.05
_LABEL_Y_NEAREST = .10


def _glyphs(rows, width):
    packed = bytes.fromhex(rows)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(-1, (width + 7) // 8 * 8)
    return bits[:, :width] * 255


# The light letters from the two expanded controls; no hexagon, cursor, or scene pixels.
_MODE_GLYPHS = {
    "manual": _glyphs("""
        0000000000000000000000 0000000000000000000000
        1e0701c0f0660303c0c000 1f0f81e0f0e70703c0c000
        1f0f83e0f8e70703e0c000 1f0f8360f8e70706e0c000
        1f9b8370fce7070660c000 1d9b8730ece7070e70c000
        1dbb8630eee7070c30c000 1df38e38e6e7070c30c000
        1cf38ff8e6e7071ff8c000 1cf38ffce3e7071ff8c000
        1ce39c1ce3e707381cc000 1c039c0ce3e38e381cfe00
        1c03980ee1e3fe380cfe00 18031004c1c0f8300cfe00
        0000000000000000000000 0000000000000000000000
        """, 82),
    "auto": _glyphs("""
        0000000000000000 0000000000000000
        01c0c067fc07c000 01e0e0e7fe1ff000
        03e0e0e0f03c7800 0360e0e060303800
        0370e0e060701c00 0630e0e060701c00
        0630e0e060701c00 0e38e0e060701c00
        0ff8e0e060701c00 0ff8e0e060701c00
        1c1ce0e060301800 180c71c0603c7800
        180e3f80601ff000 10041f006007c000
        0000000000000000 0000000000000000
        """, 58),
}


def speed_mode_scan_bounds(center, size, frame_size):
    cx, cy = center
    width, height = size
    frame_width, frame_height = frame_size
    radius = round(width * _SCAN_X_RADIUS)
    return (max(0, cx - radius), max(0, cy - round(height * _SCAN_Y_ABOVE)),
            min(frame_width, cx + radius + 1), min(frame_height, cy))


@lru_cache(maxsize=256)
def _scaled_glyphs(mode, width, height):
    glyphs = _MODE_GLYPHS[mode]
    return cv2.resize(glyphs, (width, height),
                      interpolation=cv2.INTER_AREA if width < glyphs.shape[1] else cv2.INTER_LINEAR)


def detect_speed_mode(gray, center, size):
    """Return 'manual', 'auto', or None (including collapsed or unreadable).

    Both expanded labels are centred *above* the pointer. The compact AUTO label
    sits below the centre and must never authorize a toggle or wheel event.
    """
    cx, cy = center
    width, height = size
    if min(width, height) < 16:
        return None

    left, top, right, bottom = speed_mode_scan_bounds(center, size, gray.shape[::-1])
    band = gray[top:bottom, left:right]
    if band.size == 0:
        return None

    scores = {}
    for mode, glyphs in _MODE_GLYPHS.items():
        best = 0.0
        # A tight compact box can be under one third of the expanded width.
        for glyph_width in range(max(10, round(width * glyphs.shape[1] / 235)),
                                 round(width * glyphs.shape[1] / 47) + 1):
            height_floor = glyph_width * glyphs.shape[0] // glyphs.shape[1]
            for glyph_height in {max(4, height_floor), max(4, height_floor + 1)}:
                # Limit candidate centres without cutting off the edges of the word.
                x_tolerance = round(width * _LABEL_X_TOLERANCE)
                x1 = max(0, cx - left - x_tolerance - glyph_width // 2)
                x2 = min(band.shape[1], cx - left + x_tolerance + (glyph_width + 1) // 2 + 1)
                y1 = max(0, cy - top - round(height * _LABEL_Y_FARTHEST) - glyph_height // 2)
                y2 = min(band.shape[0], cy - top - round(height * _LABEL_Y_NEAREST) + (glyph_height + 1) // 2 + 1)
                area = band[y1:y2, x1:x2]
                if area.shape[0] < glyph_height or area.shape[1] < glyph_width:
                    continue
                scaled = _scaled_glyphs(mode, glyph_width, glyph_height)
                response = cv2.matchTemplate(area, scaled, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(response)
                if score > best and score >= .70:
                    patch = area[y:y + glyph_height, x:x + glyph_width]
                    # Contrast normalization alone could also match very faint scene texture.
                    light = patch[scaled >= int(scaled.max()) * .7]
                    dark = patch[scaled <= 40]
                    if light.size and dark.size and light.mean() >= 115 and light.mean() - dark.mean() >= 36:
                        best = score
        scores[mode] = best

    best = max(scores, key=scores.get)
    other = "auto" if best == "manual" else "manual"
    return best if scores[best] >= .75 and scores[best] - scores[other] >= .09 else None
