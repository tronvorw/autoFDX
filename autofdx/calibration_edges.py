"""在粗选区域内寻找单个按钮或图标的外轮廓。"""

from typing import NamedTuple

import cv2
import numpy as np


class ButtonOutline(NamedTuple):
    bounds: tuple[int, int, int, int]
    vertices: np.ndarray | None  # 相对于粗选区域的六个顶点；普通矩形为 None。


class ChargeRing(NamedTuple):
    bounds: tuple[int, int, int, int]
    width_ratio: float


def _outer_contours(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _color_edges(blurred):
    edges = np.zeros(blurred.shape[:2], dtype=np.uint8)
    for channel in cv2.split(blurred):
        edges |= cv2.Canny(channel, 20, 55)
    return edges


def _hexagon_vertices(contour, x, y, w, h):
    polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
    if len(polygon) != 6 or not cv2.isContourConvex(polygon):
        return None
    # 三对相对顶点应该在相近的中心相遇，排除被提示框粘连或截断的轮廓。
    vertices = polygon.reshape(6, 2)
    opposite_sums = vertices[:3] + vertices[3:]
    if np.all(np.abs(opposite_sums - (2 * x + w - 1, 2 * y + h - 1)) <= (0.22 * w, 0.22 * h)):
        return vertices
    return None


def _rank_candidates(contours, width, height, *, hexagonal):
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue  # 轮廓贴边，可能没有框全。
        if w < max(8, 0.28 * width) or h < max(8, 0.28 * height):
            continue
        area_ratio = w * h / (width * height)
        if area_ratio < 0.14 or cv2.contourArea(contour) < 0.53 * w * h:
            continue  # 避免把文字碎片或未闭合的线条当成按钮。
        vertices = _hexagon_vertices(contour, x, y, w, h) if hexagonal else None
        if hexagonal and vertices is None:
            continue
        offset = max(abs((x + w / 2) / width - 0.5), abs((y + h / 2) / height - 0.5))
        if offset <= 0.30:
            candidates.append((area_ratio * (1 - offset), (x, y, w, h), vertices))
    return candidates


def find_button_outline(roi: np.ndarray, *, hexagonal: bool = False) -> ButtonOutline | None:
    """返回 ROI 内的裁剪坐标（右、下为开区间）和实际轮廓；证据不足时返回 None。"""
    height, width = roi.shape[:2]
    if min(width, height) < 12:
        return None
    blurred = cv2.GaussianBlur(roi, (3, 3), 0)
    candidates = []
    if hexagonal:
        # 光晕会放大彩色边缘。先按亮度分割六边形本体，忽略外发光和内部图标。
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        contours = _outer_contours(mask) + _outer_contours(cv2.bitwise_not(mask))
        candidates = _rank_candidates(contours, width, height, hexagonal=True)

    if not candidates:
        # 逐通道检测保留亮度接近、颜色不同的边界；小尺度闭合只连接轻微断边。
        edges = _color_edges(blurred)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        candidates = _rank_candidates(_outer_contours(edges), width, height, hexagonal=hexagonal)

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] >= 0.70 * candidates[0][0]):
        return None
    _, (x, y, w, h), vertices = candidates[0]
    # 六边形模板尽量贴近本体，避免把角落里的快捷键提示带进模板。
    pad = 1 if hexagonal else 2
    bounds = (max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad))
    return ButtonOutline(bounds, vertices)


def _closed_edges(roi):
    if min(roi.shape[:2]) < 8:
        return []
    edges = _color_edges(cv2.GaussianBlur(roi, (3, 3), 0))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return _outer_contours(closed)


def find_charge_ring(roi):
    """由红心约束搜索范围，拟合亮外缘和实际充能带的内边界。"""
    height, width = roi.shape[:2]
    if min(width, height) < 22:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 75, 45), (12, 255, 255)) | cv2.inRange(hsv, (168, 75, 45), (179, 255, 255))
    count, _, stats, centers = cv2.connectedComponentsWithStats(red)
    heart_ids = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if (min(w, h) >= max(6, min(width, height) * 0.095)
                and max(w, h) <= min(width, height) * 0.52
                and min(w, h) >= 0.6 * max(w, h) and area >= 0.45 * w * h
                and 0 < x < x + w < width and 0 < y < y + h < height):
            heart_ids.append(i)
    if len(heart_ids) != 1:
        return None

    i = heart_ids[0]
    heart_w = int(stats[i, cv2.CC_STAT_WIDTH])
    hx, hy = (round(v) for v in centers[i])
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False, dtype=np.float32)
    radii = np.arange(min(round(heart_w * 1.65), min(width, height) // 2 + 1), dtype=np.float32)[:, None]
    dx, dy = radii * np.cos(angles), radii * np.sin(angles)
    step = max(1, round(heart_w * 0.045))
    spread = 3 * step
    strongest = None
    for cy in range(hy - spread, hy + spread + 1, step):
        for cx in range(hx - spread, hx + spread + 1, step):
            radial = cv2.remap(gray, dx + cx, dy + cy, cv2.INTER_LINEAR)
            for r in range(round(heart_w * 0.85), min(len(radii), cx, cy, width - cx, height - cy) - 2 * step):
                rim = radial[r]
                prominence = np.minimum(rim - radial[r - 2 * step], rim - radial[r + 2 * step])
                support = float(np.mean(prominence > 22))
                if support < 0.65:
                    continue
                score = float(np.median(prominence)) * support
                if strongest is None or score > strongest[0]:
                    strongest = (score, cx, cy, r, radial)
    if strongest is None:
        return None

    _, cx, cy, rim_r, radial = strongest
    # 亮色装饰边不参与蓝色计数。向内找跃升至亮边的位置作为充能带外缘。
    profile = np.median(radial, axis=1)
    rim_floor = float(np.min(profile[max(0, rim_r - 5 * step):rim_r]))
    cutoff = rim_floor + 0.33 * (float(profile[rim_r]) - rim_floor)
    outer = rim_r
    while outer > rim_r - 4 * step and profile[outer] >= cutoff:
        outer -= 1
    inner_candidates = np.arange(max(step, round(outer * 0.50)), min(outer - step, round(outer * 0.84)) + 1)
    if not len(inner_candidates):
        return None
    delta = radial[inner_candidates + step] - radial[inner_candidates - step]
    support = np.mean(delta >= 5, axis=1)
    scores = np.median(delta, axis=1) * support
    inner_index = int(np.argmax(scores))
    if support[inner_index] < 0.60 or scores[inner_index] < 4:
        return None
    inner = int(inner_candidates[inner_index])
    diameter = 2 * outer + 1
    return ChargeRing((cx - outer, cy - outer, cx + outer + 1, cy + outer + 1), (outer - inner) / diameter)


def find_bar_bounds(roi, *, preferred_y=None, expected_height=None):
    """按成对的横向色差定位细长进度槽，返回槽内像素的开区间。"""
    height, width = roi.shape[:2]
    if width < 24 or height < 5:
        return None
    # 用原像素的纵向色差。细灰槽不一定能过 Canny 高阈值，而彩色填充与灰色空槽
    # 可以同时支持同一对边：每列只要求进槽、出槽的色差方向相反。
    changes = np.diff(roi.astype(np.int16), axis=0)
    strength = np.abs(changes).max(axis=2)
    intensity_change = np.diff(roi.max(axis=2).astype(np.int16), axis=0)
    strong = strength >= 10
    min_run = max(18, round(0.67 * width))
    boundary_rows = np.flatnonzero(np.count_nonzero(strong, axis=1) >= 0.82 * min_run)
    gap = max(3, min(14, round(width * 0.035)))

    candidates = []
    center_y = height / 2 if preferred_y is None else preferred_y
    limit = height - 2 if expected_height is None else expected_height * 1.5
    max_height = min(max(5, round(width * 0.095)), max(4, round(limit)))
    for first_index, upper in enumerate(boundary_rows):
        for last_index in range(first_index + 1, len(boundary_rows)):
            lower = boundary_rows[last_index]
            depth = lower - upper
            if depth > max_height:
                break
            if depth < 2:
                continue
            # 不跨过另一条有效横边拼出一个假槽位；容许紧贴边界的抗锯齿像素。
            inside = boundary_rows[first_index + 1:last_index]
            if np.any((inside > upper + 1) & (inside < lower - 1)):
                continue
            dot = np.einsum("ij,ij->i", changes[upper], changes[lower], dtype=np.int32)
            # 游戏的槽比暗面板亮。取最亮通道可保留纯蓝/纯红填充；
            # 相邻灰槽间的暗缝虽也有相反色差，却不符合先亮后暗。
            entering = intensity_change[upper] >= 6
            leaving = intensity_change[lower] <= -6
            paired = np.flatnonzero(strong[upper] & strong[lower] & entering & leaving & (dot < -100))
            for run in np.split(paired, np.flatnonzero(np.diff(paired) > gap + 1) + 1):
                if len(run) < 0.82 * min_run:
                    continue
                left, right = int(run[0]), int(run[-1]) + 1
                span = right - left
                if span < min_run or len(run) < 0.82 * span:
                    continue
                if expected_height is None and (left == 0 or right == width):
                    continue  # 没有包含完整端点时保留人工标定。
                y1, y2 = int(upper) + 1, int(lower) + 1
                contrast = min(float(np.median(np.minimum(strength[upper, run], strength[lower, run]))), 80)
                score = len(run) / width + 0.0015 * contrast - abs((y1 + y2) / 2 - center_y) / height
                if expected_height is not None:
                    score -= 0.35 * abs(depth - expected_height) / expected_height
                candidates.append((score, (left, y1, right, y2)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    score, bounds = candidates[0]
    for alternate_score, alternate in candidates[1:]:
        if score - alternate_score > 0.10:
            break
        if max(abs(bounds[1] - alternate[1]), abs(bounds[3] - alternate[3])) > 2:
            return None
    return bounds


def find_grid_bounds(roi, rows, columns):
    """仅在找到完整、均匀排列的一组控件时，返回网格中心的定位框。"""
    height, width = roi.shape[:2]
    boxes = []
    for contour in _closed_edges(roi):
        x, y, w, h = cv2.boundingRect(contour)
        if not (x > 0 and y > 0 and x + w < width and y + h < height):
            continue
        if not (max(6, width / (columns * 3.2)) <= w <= width / columns * 1.2):
            continue
        if not (max(6, height / (rows * 4)) <= h <= height / rows * 1.2):
            continue
        if cv2.contourArea(contour) >= 0.47 * w * h:
            boxes.append((x + w / 2, y + h / 2, w, h))
    if len(boxes) != rows * columns:
        return None
    grid = np.array(sorted(boxes, key=lambda box: box[1])).reshape(rows, columns, 4)
    grid = np.stack([row[np.argsort(row[:, 0])] for row in grid])
    col_centers = grid[:, :, 0].mean(axis=0)
    row_centers = grid[:, :, 1].mean(axis=1)
    typical_w, typical_h = np.median(grid[:, :, 2:], axis=(0, 1))
    if (np.max(np.abs(grid[:, :, 2] - typical_w)) > 0.25 * typical_w
            or np.max(np.abs(grid[:, :, 3] - typical_h)) > 0.25 * typical_h):
        return None
    dx, dy = np.diff(col_centers), np.diff(row_centers)
    if dx.min() < 0.8 * typical_w or np.ptp(dx) > 0.2 * np.mean(dx):
        return None
    if rows > 1 and (dy.min() < 0.8 * typical_h or np.ptp(dy) > 0.2 * np.mean(dy)):
        return None
    if (np.max(np.abs(grid[:, :, 0] - col_centers)) > 0.2 * typical_w
            or np.max(np.abs(grid[:, :, 1] - row_centers[:, None])) > 0.2 * typical_h):
        return None
    top = row_centers[0] if rows > 1 else row_centers[0] - typical_h / 2
    bottom = row_centers[-1] if rows > 1 else row_centers[-1] + typical_h / 2
    return tuple(round(v) for v in (col_centers[0], top, col_centers[-1], bottom))


def find_group_bounds(roi):
    """收拢一组文字或图标的整体边缘，不替用户挑其中一个控件。"""
    height, width = roi.shape[:2]
    if min(width, height) < 12:
        return None
    edges = _color_edges(cv2.GaussianBlur(roi, (3, 3), 0))
    count, _, stats, _ = cv2.connectedComponentsWithStats(edges)
    parts = [(x, y, w, h) for x, y, w, h, area in stats[1:count]
             if area >= max(6, height // 5) and h >= 4]
    if not parts:
        return None
    left, top = min(p[0] for p in parts), min(p[1] for p in parts)
    right, bottom = max(x + w for x, y, w, h in parts), max(y + h for x, y, w, h in parts)
    if min(left, top, width - right, height - bottom) < 2:
        return None
    if right - left < 0.45 * width or bottom - top < 0.18 * height:
        return None
    if not (left < width / 2 < right and top < height / 2 < bottom):
        return None
    return tuple(int(v) for v in (left - 2, top - 2, right + 2, bottom + 2))
