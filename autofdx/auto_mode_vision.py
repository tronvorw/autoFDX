"""Read the game's ON/OFF toggle below the male progress bar."""

from functools import lru_cache

import cv2
import numpy as np


def auto_mode_search_rect(male_bar):
    """Scale and position the search using the current layout's calibrated bar."""
    x1, y1, x2, y2 = male_bar
    width = x2 - x1
    cy = (y1 + y2) / 2
    return (x1 - round(.16 * width), round(cy + .21 * width),
            x1 + round(.31 * width), round(cy + .46 * width))


@lru_cache(maxsize=64)
def _toggle_template(mode, width):
    """Approximate the pill outline, text and knob without including scene pixels."""
    on = mode == "on"
    edge, interior, ink = (240, 72, 255) if on else (136, 50, 138)
    tmpl = np.full((28, 80), interior, dtype=np.uint8)
    for level, color in ((0, edge), (2, interior)):
        r = 13 - level
        cv2.rectangle(tmpl, (13, level), (66, 27 - level), color, -1)
        for x in (13, 66):
            cv2.circle(tmpl, (x, 13), r, color, -1, cv2.LINE_AA)
    cv2.circle(tmpl, (65 if on else 13, 14), 10, ink, -1, cv2.LINE_AA)
    cv2.putText(tmpl, mode.upper(), (17 if on else 29, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .58, ink, 2, cv2.LINE_AA)
    # Exclude the corners of the capsule, where only the game scene is visible.
    mask = np.ones_like(tmpl, dtype=np.uint8)
    for y, row in enumerate(mask):
        trim = 13 - int((13 ** 2 - min(abs(y - 13.5), 13) ** 2) ** .5)
        if trim:
            row[:trim] = row[-trim:] = 0
    size = (width, round(width * .35))
    return (cv2.resize(tmpl, size, interpolation=cv2.INTER_AREA),
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))


def detect_auto_mode(bgr, bar_width):
    """Return 'on', 'off' or None; a bright round blob alone is not enough."""
    if bgr is None or min(bgr.shape[:2]) < 8:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    responses = {}
    for mode in ("on", "off"):
        best = 0.0
        widths = {round(bar_width * fraction) for fraction in (.21, .229, .246, .265, .285)}
        for width in widths:
            if width < 22 or width > gray.shape[1]:
                continue
            template, mask = _toggle_template(mode, width)
            height = template.shape[0]
            if height > gray.shape[0]:
                continue
            response = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED, mask=mask)
            valid = cv2.inRange(response, -1.001, 1.001)
            if not cv2.countNonZero(valid):
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(response, mask=valid)
            if score <= max(.61, best):
                continue
            patch = gray[y + height // 3:y + 2 * height // 3, x:x + width]
            left = np.median(patch[:, round(.12 * width):round(.23 * width)])
            right = np.median(patch[:, round(.75 * width):round(.87 * width)])
            if mode == "on" and right >= 228 and right - left >= 60:
                best = score
            elif mode == "off" and 95 <= left <= 180 and left - right >= 44:
                best = score
        # A below-threshold lookalike should not veto the other valid state.
        threshold = .70 if mode == "on" else .68
        responses[mode] = best if best >= threshold else 0.0

    if responses["on"] - responses["off"] >= .10:
        return "on"
    if responses["off"] - responses["on"] >= .10:
        return "off"
    return None
