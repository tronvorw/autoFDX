"""Foreground features for the player list, independent of the scene behind it."""

import cv2
import numpy as np


PLAYER_LIST_MARKER_KEYS = frozenset(("player_list_open", "player_list_closed"))


def marker_pixels(bgr, key):
    """Keep only the light chevron or the green heart; signal bars are not needed."""
    colors = bgr[:, :, :3]
    if colors.dtype == np.uint16:
        colors = (colors >> 8).astype(np.uint8)
    hsv = cv2.cvtColor(colors, cv2.COLOR_BGR2HSV)
    if key == "player_list_open":
        mask = cv2.inRange(hsv, (0, 0, 180), (179, 65, 255))
    else:
        mask = cv2.inRange(hsv, (55, 70, 105), (90, 255, 255))
    if bgr.shape[2] == 4:
        mask[bgr[:, :, 3] == 0] = 0
    return mask


def _marker_component(mask, key, *, allow_tight=False):
    h, w = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i, (x, y, cw, ch, area) in enumerate(stats[1:], 1):
        if min(cw, ch) < 3 or area < 8 or (not allow_tight and (cw == w or ch == h)):
            continue
        ratio = float(cw) / ch
        if key == "player_list_open":
            shape_ok = 1.1 <= ratio <= 3.2 and 0.16 <= area / (cw * ch) <= 0.66
        else:
            shape_ok = 0.67 <= ratio <= 1.65 and 0.35 <= area / (cw * ch) <= 0.94
        if not shape_ok:
            continue
        offset = abs((x + cw / 2) / w - 0.5) + abs((y + ch / 2) / h - 0.5)
        candidates.append((area / (1 + offset * 3), i))
    if not candidates:
        return None
    return (labels == max(candidates)[1]).astype(np.uint8) * 255


def marker_template(bgr, key):
    """Extract the icon from the stored crop; works with existing rectangular templates."""
    return _marker_component(marker_pixels(bgr, key), key, allow_tight=True)


def find_player_list_bounds(roi, key):
    """Fit the visible text at the window edge, or fit just the foreground icon."""
    h, w = roi.shape[:2]
    if min(h, w) < 5:
        return None
    if key == "player_list_tab":
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # The tab is pale and opaque. Keep dark strokes surrounded horizontally by pale pixels,
        # without requiring the tab's outer border (it often touches the window edge).
        bright = (gray >= 115).astype(np.uint8)
        kernel = np.ones((1, max(5, min(25, w // 2))), dtype=np.uint8)
        backed = cv2.dilate(bright, kernel, anchor=(0, 0)) & cv2.dilate(
            bright, kernel, anchor=(kernel.shape[1] - 1, 0),
        )
        foreground = ((gray <= 95) & (backed != 0)).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        selected = [
            i for i, (x, y, cw, ch, area) in enumerate(stats[1:], 1)
            if area >= 4 and ch <= min(w * 1.6, h * 0.6)
            and x > 0 and x + cw < w
        ]
        if len(selected) < 2:
            return None
        mask = np.isin(labels, selected).astype(np.uint8)
    else:
        mask = _marker_component(marker_pixels(roi, key), key)
        if mask is None:
            return None
    x, y, cw, ch = cv2.boundingRect(mask)
    if key == "player_list_tab" and not (cw >= 5 and ch >= 1.6 * cw):
        return None
    pad = max(2, round(min(cw, ch) * 0.12))
    return max(0, x - pad), max(0, y - pad), min(w, x + cw + pad), min(h, y + ch + pad)
