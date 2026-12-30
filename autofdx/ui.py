import logging
import os
import threading
import tkinter as tk
import webbrowser
from tkinter import font as tkfont
from tkinter import messagebox
from tkinter import scrolledtext
from tkinter import ttk
from pathlib import Path
from time import monotonic, sleep
from typing import NamedTuple

import cv2
import numpy as np

from .calibration_edges import (
    ButtonOutline, find_bar_bounds, find_button_outline, find_grid_bounds,
    find_charge_ring, find_group_bounds,
)
from .capture import shared_capture
from .layout_adapt import LayoutAdapter, PROFILE_WIDTH, save_layout_profile_from_config
from .config import APP_VERSION
from .config import CALIBRATION_ITEMS
from .config import EXPERIMENT_RESET_TEMPLATE, PLAYER_LIST_TEMPLATES
from .player_list_vision import PLAYER_LIST_MARKER_KEYS, find_player_list_bounds, marker_template
from .config import PROJECT_ROOT
from .config import UPDATE_CHECK_GITHUB_REPO
from . import log_codes as C
from .reference_layout import REFERENCE_PULL_DISTANCE_DOWN
from .reference_layout import layout_adapt_note
from .reference_layout import norm_rect_to_pixels
from .reference_layout import reference_rect_for
from .run_log import log
from .self_update import prepare_tag_source_folder
from .self_update import spawn_post_exit_apply
from .ui_panel import CALIBRATION_GROUPS, CALIBRATION_LABELS, ControlPanel
from .ui_theme import (
    BG_APP, BG_CARD, BG_SUBCARD, FG_MAIN, FG_MUTED,
    button, install_icon, install_theme, label,
)
from .update_check import fetch_latest_update_candidate
from .update_check import github_tree_url_for_tag
from .update_check import is_remote_newer
from .vision_service import (
    like_pool_annulus_radii, load_template_pixels, resize_masked_template,
    resolve_custom_template_path, resolve_template_path, sample_hsv_profile,
)
from .win_window import focus_console, identify_console_app, set_overlay_z_order, show_in_taskbar

_HEXAGON_TEMPLATE_ITEMS = frozenset({"start", "finish", "cum2", "cum_single"})
_HEXAGON_CALIBRATION_ITEMS = _HEXAGON_TEMPLATE_ITEMS | {"scroll_area"}
_TEMPLATE_CALIBRATION_ITEMS = _HEXAGON_TEMPLATE_ITEMS | {
    EXPERIMENT_RESET_TEMPLATE,
    "experiment_selected_flag", "recover_stamina_button", "stamina_insufficient_icon",
    "stamina_supplement_button", "special_action_button",
    "game_pause_menu", "game_settings", "sensitive_progress_bar", "body_part_switch",
} | frozenset(PLAYER_LIST_TEMPLATES)
_REFINABLE_ITEMS = frozenset(key for key, _ in CALIBRATION_ITEMS)
_BAR_ITEMS = frozenset({"sensitive_progress_bar", "bar_female", "bar_male"})
_REFINE_HINT = "框住单个目标并留少量余量；可从空白处拖出新框，或按住 Shift 重框"
_POINT_REFINE_HINT = "先点在目标附近；精修仅吸附到附近唯一可辨的控件中心"


def _calibration_template_paths(layout, config, window_service):
    done = config.get("calibration_done", {})
    keys = [key for key in _TEMPLATE_CALIBRATION_ITEMS if done.get(key)]
    if not keys:
        return {}
    try:
        _, _, width, height = window_service.get_visible_game_region()
    except RuntimeError:
        width = height = None
    paths = {}
    for key in keys:
        path = resolve_custom_template_path(layout, config, key, width, height, use_layout=width is not None)
        if path is not None:
            paths[key] = path
    return paths


class _RefinedSelection(NamedTuple):
    original: tuple[int, int, int, int]
    bounds: tuple[int, int, int, int]
    crop: np.ndarray | None
    vertices: np.ndarray | None  # 相对于裁剪后的图像。
    mask: np.ndarray | None
    original_ring_width: float | None = None


def _draw_like_pool_annulus_on_canvas(canvas, x1, y1, x2, y2, rw, outer_color="#00ff88", inner_color="#c084fc"):
    """
    按与 vision 相同的圆环几何，在画布上画外圆 + 内圆（紫虚线表示内边界）。
    返回外接圆包围盒 [左,上,右,下]，供标签避让；几何无效时返回 None。
    """
    ax1, ax2 = min(x1, x2), max(x1, x2)
    ay1, ay2 = min(y1, y2), max(y1, y2)
    ow, oh = ax2 - ax1, ay2 - ay1
    g = like_pool_annulus_radii(ow, oh, rw)
    if g is None:
        return None
    cx, cy, rout, rin = g
    cx_abs = ax1 + cx
    cy_abs = ay1 + cy
    canvas.create_oval(cx_abs - rout, cy_abs - rout, cx_abs + rout, cy_abs + rout, outline=outer_color, width=3)
    canvas.create_oval(cx_abs - rin, cy_abs - rin, cx_abs + rin, cy_abs + rin, outline=inner_color, width=2, dash=(5, 4))
    return [cx_abs - rout, cy_abs - rout, cx_abs + rout, cy_abs + rout]


class CalibrationOverlay:
    """单项标定层：按标定类型绘制矩形或圆点。"""

    def __init__(self, root, config_store, state, window_service, replay_scroll=None, *, layout=None):
        self.root = root
        self.config_store = config_store
        self.state = state
        self.window_service = window_service
        self.replay_scroll = replay_scroll
        self.layout = layout if layout is not None else LayoutAdapter(window_service)
        self.win = None
        self.canvas = None
        self.item_key = None
        self.item_label = None
        self.rect = [50, 50, 150, 120]
        self.point = [100, 100]
        self.point_radius = 8
        # “拉出新实验滚动”专用输入：向下滚动距离（步数）。
        self.scroll_distance_var = None
        # 「赞池」专用：环宽比例滑块（与 like_pool_ring_width_ratio 同步）。
        self.ring_width_var = None
        self._initial_refined_ring_rect = None
        self.drag_mode = None
        self.last_xy = (0, 0)
        self.game_left = self.game_top = self.game_width = self.game_height = 0
        self.edge_threshold = 12
        self._refinement: _RefinedSelection | None = None
        self._refine_button = self._refine_tip = None
        # 女/男进度条：与「敏感进度条」同宽同高、横坐标对齐，仅允许整体上下平移；见 open_for_item / clamp。
        self._bar_lock = None
        # 用户1/2/3、点赞用户1/2/3：同列横坐标一致，后标的点只允许上下移动。
        self._like_x_lock = None
        self._like_x_source_label = None
        # 本次打开是否用参考布局预放了框（未写入配置，确认保存后才落盘）。
        self._placed_from_reference = False

    @property
    def config(self):
        return self.config_store.data

    def is_open(self):
        return self.win is not None and self.win.winfo_exists()

    def _can_refine_edges(self):
        return self.item_key in _REFINABLE_ITEMS

    def _can_reselect_rect(self):
        return self._can_refine_edges() and not self._is_point_mode_item() and self._bar_lock is None

    def _refine_hint(self):
        if self._is_pull_new_experiment_scroll_item():
            return f"{_POINT_REFINE_HINT}。填写向下滚动距离，可按 F11 重播"
        if self._is_like_item() and self._like_x_lock is not None:
            return f"{_POINT_REFINE_HINT}。横坐标与{self._like_x_source_label}对齐，仅调整纵向"
        if self._is_point_mode_item():
            return _POINT_REFINE_HINT
        if self._is_experiment_switch_item():
            return "粗框覆盖 12 张完整卡片；精修会核对 3 行 × 4 列的中心"
        if self._is_body_part_item():
            return "粗框覆盖 7 个完整部位控件；精修会核对一整行的中心"
        if self._is_like_pool_item():
            return "粗框覆盖红心和完整外圈；精修定位实际充能环带，环宽仍可手调"
        if self._bar_lock is not None:
            return "将框上下移到进度槽附近；精修只调纵向，宽高和横坐标保持锁定"
        if self.item_key in _BAR_ITEMS:
            return "粗框覆盖完整进度槽和左右端点；精修找上下两条长边"
        if self.item_key in ("game_pause_menu", "game_settings"):
            return "粗框覆盖需要识别的整组图标或文字；精修只收紧组外的留白"
        return _REFINE_HINT

    def _set_refine_tip(self, text):
        if self._refine_tip is not None:
            self._refine_tip.configure(text=text)

    def _clear_refinement(self):
        self._refinement = None
        if self._refine_button is not None:
            self._refine_button.configure(text="边缘精修")
        self._set_refine_tip(self._refine_hint())

    def _show_refinement(self, refinement, hint):
        self._refinement = refinement
        if self._refine_button is not None:
            self._refine_button.configure(text="撤销精修")
        self._set_refine_tip(hint)
        self.redraw()

    def _ring_width(self):
        try:
            value = self.ring_width_var.get() if self.ring_width_var is not None else self.config.get(
                "like_pool_ring_width_ratio", 0.14
            )
            return max(0.05, min(0.45, float(value)))
        except (TypeError, ValueError):
            return 0.14

    def _capture_game_frame(self):
        """抓取不含标定遮罩的画面；无论截图是否成功，都恢复编辑窗口。"""
        win = self.win
        win.withdraw()
        try:
            win.update_idletasks()
            sleep(0.05)
            frame = shared_capture().grab_bgr(
                self.game_left, self.game_top, self.game_width, self.game_height
            )
            if frame.shape != (self.game_height, self.game_width, 3):
                raise ValueError(f"标定截图尺寸不符: {frame.shape}")
            return frame
        except Exception:
            logging.getLogger(__name__).exception("标定截图失败: %s", self.item_key)
            return None
        finally:
            win.deiconify()
            win.focus_force()

    def refine_edges(self):
        if not self._can_refine_edges() or not self.is_open():
            return
        if self._refinement is not None:
            self.rect = list(self._refinement.original)
            if self._refinement.original_ring_width is not None and self.ring_width_var is not None:
                self.ring_width_var.set(self._refinement.original_ring_width)
            if self._is_point_mode_item():
                x1, y1, x2, y2 = self.rect
                self.point = [(x1 + x2) // 2, (y1 + y2) // 2]
            self._clear_refinement()
            self.redraw()
            return

        self.clamp()
        frame = self._capture_game_frame()
        if frame is None:
            self._set_refine_tip("截图失败，标定未改；请确认游戏可见后重试")
            return
        if self._is_point_mode_item():
            self._refine_point(frame)
            return

        x1, y1, x2, y2 = self.rect
        original = tuple(self.rect)
        if self._is_like_pool_item():
            # 已精修的框只包住充能带；再次精修时借用少量外侧像素找装饰亮边。
            pad = max(3, round(min(x2 - x1, y2 - y1) * 0.095))
            left, top = max(0, x1 - pad), max(0, y1 - pad)
            right, bottom = min(self.game_width, x2 + pad), min(self.game_height, y2 + pad)
            ring = find_charge_ring(frame[top:bottom, left:right])
            if ring is None:
                self._set_refine_tip("未找到红心和完整充能环，原圈未改；请框住整个赞池")
                return
            refined = tuple(a + b for a, b in zip((left, top, left, top), ring.bounds))
            previous_width = self._ring_width()
            if self.ring_width_var is not None:
                self.ring_width_var.set(round(ring.width_ratio, 2))
            self.rect = list(refined)
            self._show_refinement(
                _RefinedSelection(original, refined, None, None, None, previous_width),
                "绿圈和紫圈之间为充能采样区；环宽可微调，确认后按 Enter 保存",
            )
            return
        if self.item_key in _BAR_ITEMS:
            # 即使已有框紧贴槽位，也要看到槽外的一圈像素，才能量出真实边界。
            x_pad = max(4, min(18, round((x2 - x1) * 0.035)))
            y_pad = max(4, y2 - y1) if self._bar_lock is not None else max(3, min(6, (y2 - y1) // 3))
            x1, x2 = max(0, x1 - x_pad), min(self.game_width, x2 + x_pad)
            y1, y2 = max(0, y1 - y_pad), min(self.game_height, y2 + y_pad)
        roi = frame[y1:y2, x1:x2]
        hexagonal = self.item_key in _HEXAGON_CALIBRATION_ITEMS
        outline = self._refine_region(roi, preferred_y=(original[1] + original[3]) / 2 - y1)
        if outline is None:
            tips = {
                "player_list_tab": "未找到竖排文字；请框住左侧浅色标签上的「玩家列表」四字",
                "player_list_open": "未找到亮色下箭头；请只框箭头，并在四周留少量空隙",
                "player_list_closed": "未找到绿色心形；请只框「研究员」右侧的绿心",
            }
            fallback = (
                "未找到完整的单个六边形，原框未改；请在轮廓外留少量余量"
                if hexagonal else "未找到可靠的边缘，原框未改；可调整框选后重试"
            )
            self._set_refine_tip(tips.get(self.item_key, fallback))
            return
        lx, ty, rx, by = outline.bounds
        refined = (x1 + lx, y1 + ty, x1 + rx, y1 + by)
        if self._bar_lock is not None:
            h = self._bar_lock["h"]
            top = max(0, min(self.game_height - h, round((refined[1] + refined[3] - h) / 2)))
            refined = (original[0], top, original[2], top + h)
        if refined == original and outline.vertices is None:
            self._set_refine_tip("当前标定已贴合检测结果")
            return
        l, t, r, b = refined
        crop = frame[t:b, l:r]
        vertices = mask = None
        template_crop = None
        if outline.vertices is not None:
            vertices = outline.vertices - np.array((lx, ty), dtype=np.int32)
        if self.item_key in _TEMPLATE_CALIBRATION_ITEMS:
            if vertices is not None:
                mask = np.zeros(crop.shape[:2], dtype=np.uint8)
                cv2.fillConvexPoly(mask, vertices, 255)
            # 敏感条的空槽也是有效区域；没有纹理时，运行时靠轨道边缘判定可见性。
            # 列表状态靠颜色前景；其余模板有掩膜时只检查实际参与匹配的像素。
            if self.item_key != "sensitive_progress_bar" and self.item_key not in PLAYER_LIST_MARKER_KEYS:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if cv2.meanStdDev(gray, mask=mask)[1][0, 0] < 3.0:
                    self._set_refine_tip("精修区域的灰度对比不足，原框未改")
                    return
            template_crop = crop.copy()
        elif self.item_key in _BAR_ITEMS:
            template_crop = crop.copy()  # 女/男条保存时还需从同一帧采样颜色。
        self.rect = list(refined)
        self._show_refinement(
            _RefinedSelection(original, refined, template_crop, vertices, mask),
            "绿框为识别结果，虚线为原框；确认后按 Enter 保存",
        )

    def _refine_region(self, roi, *, preferred_y):
        if self.item_key in _BAR_ITEMS:
            bounds = find_bar_bounds(
                roi, preferred_y=preferred_y, expected_height=self._bar_lock["h"] if self._bar_lock else None,
            )
        elif self._is_experiment_switch_item():
            bounds = find_grid_bounds(roi, 3, 4)
        elif self._is_body_part_item():
            bounds = find_grid_bounds(roi, 1, 7)
        elif self.item_key in ("game_pause_menu", "game_settings"):
            bounds = find_group_bounds(roi)
        elif self.item_key in PLAYER_LIST_TEMPLATES:
            bounds = find_player_list_bounds(roi, self.item_key)
        else:
            return find_button_outline(roi, hexagonal=self.item_key in _HEXAGON_CALIBRATION_ITEMS)
        return ButtonOutline(bounds, None) if bounds is not None else None

    def _refine_point(self, frame):
        px, py = self.point
        radius = max(18, min(56, round(self.game_width * 0.02)))
        x1, x2 = max(0, px - radius), min(self.game_width, px + radius + 1)
        y1, y2 = max(0, py - radius), min(self.game_height, py + radius + 1)
        outline = find_button_outline(frame[y1:y2, x1:x2])
        if outline is not None:
            left, top, right, bottom = outline.bounds
            left, top, right, bottom = left + x1, top + y1, right + x1, bottom + y1
            if left <= px < right and top <= py < bottom:
                original = tuple(self.rect)
                self.point = [(left + right) // 2, (top + bottom) // 2]
                self.clamp()
                if tuple(self.rect) == original:
                    self._set_refine_tip("当前点已在检测位置")
                    return
                self._show_refinement(
                    _RefinedSelection(original, tuple(self.rect), None, None, None),
                    "绿点为精修位置，虚线为原点；确认后按 Enter 保存",
                )
                return
        self._set_refine_tip("附近没有唯一可辨的完整控件，原点未改")

    def _is_like_item(self):
        # like_pool 为圆环区域（外接矩形标定），不走点赞圆点模式。
        return bool(self.item_key and self.item_key.startswith("like") and self.item_key != "like_pool")

    def _is_like_pool_item(self):
        return self.item_key == "like_pool"

    def _is_pull_new_experiment_scroll_item(self):
        return self.item_key == "pull_new_experiment_scroll"

    def _is_use_gel_confirm_item(self):
        """「使用凝胶确认」：仅单点坐标，与点赞点位模式一致。"""
        return self.item_key == "use_gel_confirm"

    def _is_point_mode_item(self):
        """
        点位模式项：
        - 点赞项：只标定点击点
        - 拉出新实验滚动：标定滚轮执行点
        - 使用凝胶确认：单点点击位
        """
        return (
            self._is_like_item()
            or self._is_pull_new_experiment_scroll_item()
            or self._is_use_gel_confirm_item()
        )

    _LIKE_X_GROUPS = {
        "like1": ("like1", "like2", "like3"),
        "like2": ("like1", "like2", "like3"),
        "like3": ("like1", "like2", "like3"),
        "like4": ("like4", "like5", "like6"),
        "like5": ("like4", "like5", "like6"),
        "like6": ("like4", "like5", "like6"),
    }
    _LIKE_X_LABELS = {
        "like1": "用户1",
        "like2": "用户2",
        "like3": "用户3",
        "like4": "点赞用户1",
        "like5": "点赞用户2",
        "like6": "点赞用户3",
    }

    def _like_column_anchor(self):
        """同列里更早标定过的点，作为横坐标锚点。当前项自己是锚点时返回 None。"""
        group = self._LIKE_X_GROUPS.get(self.item_key)
        if group is None:
            return None
        done = self.config.get("calibration_done", {})
        rects = self.config.get("calibration_rects", {})
        for key in group:
            if not done.get(key):
                continue
            if key == self.item_key:
                return None
            rect = rects.get(key)
            if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
                continue
            try:
                return key, float(rect[0])
            except Exception:
                continue
        return None

    def _apply_like_column_x_lock(self, width):
        self._like_x_lock = None
        self._like_x_source_label = None
        anchor = self._like_column_anchor()
        if anchor is None:
            return
        key, x_norm = anchor
        px = int(round(float(x_norm) * width))
        px = max(0, min(max(0, self.game_width - 1), px))
        py = int(self.point[1])
        self.point = [px, py]
        self.rect = [px - 1, py - 1, px + 1, py + 1]
        self._like_x_lock = px
        self._like_x_source_label = self._LIKE_X_LABELS.get(key, key)

    def _sync_like_column_x(self, x_norm):
        """保存同列任一点时，把已标定的其余点横坐标改成同一个值，纵坐标保留。"""
        group = self._LIKE_X_GROUPS.get(self.item_key)
        if group is None:
            return
        done = self.config.get("calibration_done", {})
        rects = self.config.setdefault("calibration_rects", {})
        x = float(x_norm)
        for key in group:
            if key == self.item_key or not done.get(key):
                continue
            rect = rects.get(key)
            if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
                continue
            y = float(rect[1])
            rects[key] = [x, y, x, y]

    def _is_experiment_switch_item(self):
        return self.item_key == "experiment_switch"

    def _is_body_part_item(self):
        return self.item_key == "body_part_switch"

    def _build_experiment_grid_points(self):
        """
        基于当前矩形生成 3x4 联合网格点（像素坐标）。
        约定：
        - 横向 4 列（0~3），纵向 3 行（0~2）
        - 从左到右、从上到下编号为 1~12
        """
        x1, y1, x2, y2 = self.rect
        points = []
        for row in range(3):
            y = y1 + (y2 - y1) * (row / 2.0)
            for col in range(4):
                x = x1 + (x2 - x1) * (col / 3.0)
                points.append([int(round(x)), int(round(y))])
        return points

    def _build_body_part_points(self):
        """
        生成“身体部位”单行 7 点中心坐标（像素坐标）。
        点位按从左到右编号 1~7，对应顶部身体部位按钮序列。
        """
        x1, y1, x2, y2 = self.rect
        cy = int(round((y1 + y2) / 2.0))
        points = []
        for col in range(7):
            x = x1 + (x2 - x1) * (col / 6.0)
            points.append([int(round(x)), cy])
        return points

    def _estimate_pull_scroll_distance_from_experiment_points(self, game_height):
        """
        基于“实验卡片 3x4 标定点”估算“向下滚动距离”默认值。

        估算思路（尽量稳健）：
        1) 实验卡片固定为 3 行：1~4、5~8、9~12；
        2) 分别计算三行 y 的均值（归一化 -> 像素）；
        3) 使用“两两行距”推导单行步长：
           - d12 = row2-row1
           - d23 = row3-row2
           - d13/2 作为跨两行的折算步长
        4) 取三者平均得到目标“单行像素位移”；
        5) 按当前滚轮标定比例（1档=10滚轮单位）换算默认档位。

        说明：
        - 这是“默认值估算”，用于减少手工试错，不覆盖用户已保存的手填值。
        - 若点位不完整或异常，返回 0 让输入框保持可手填。
        """
        points = self.config.get("experiment_points", [])
        if (not isinstance(points, list)) or len(points) != 12:
            return 0

        row_y_means = []
        for row_idx in range(3):
            row = points[row_idx * 4 : row_idx * 4 + 4]
            ys = []
            for p in row:
                if (not isinstance(p, list)) or len(p) != 2:
                    return 0
                y_norm = p[1]
                if not isinstance(y_norm, (int, float)):
                    return 0
                ys.append(float(y_norm) * float(game_height))
            row_y_means.append(sum(ys) / 4.0)

        d12 = abs(row_y_means[1] - row_y_means[0])
        d23 = abs(row_y_means[2] - row_y_means[1])
        d13_half = abs(row_y_means[2] - row_y_means[0]) / 2.0
        step_px = (d12 + d23 + d13_half) / 3.0
        if step_px <= 0.0:
            return 0

        # 当前实现按“1档=10滚轮单位”执行，因此默认值也按同一比例换算。
        estimated = int(round(step_px / 10.0))
        return max(1, estimated)

    def _build_center_rect_by_item(self, width, height):
        """
        为“未标定项”生成居中默认框，避免默认框落在边缘导致用户看不到。
        按标定类型给出不同尺寸，保证可见性与可操作性。
        """
        if self._is_experiment_switch_item():
            rw, rh = 0.45, 0.35
        elif self._is_body_part_item():
            rw, rh = 0.60, 0.16
        elif self.item_key == "like_pool":
            # 外接矩形默认略扁，便于包住圆形赞池 UI；外圆为矩形内接圆。
            rw, rh = 0.24, 0.14
        else:
            rw, rh = 0.20, 0.14

        w = max(20, int(width * rw))
        h = max(20, int(height * rh))
        cx, cy = width // 2, height // 2
        x1 = max(0, cx - w // 2)
        y1 = max(0, cy - h // 2)
        x2 = min(width, x1 + w)
        y2 = min(height, y1 + h)
        return [x1, y1, x2, y2]

    def open_for_item(self, item_key, item_label):
        if self.is_open():
            self.cancel()
        self.state.calibration_active = True
        self.item_key = item_key
        self.item_label = item_label
        self.scroll_distance_var = None
        self.ring_width_var = None
        self._initial_refined_ring_rect = None
        self.drag_mode = None
        self._refinement = None
        self._refine_button = self._refine_tip = None
        # 女/男条锁定状态在下方按敏感进度条结果设置；未进入锁定时必须为 None。
        self._bar_lock = None
        self._like_x_lock = None
        self._like_x_source_label = None
        self._placed_from_reference = False

        left, top, width, height = self.window_service.get_visible_game_region()
        self.game_left, self.game_top, self.game_width, self.game_height = left, top, width, height
        done_map = self.config.get("calibration_done", {})
        item_done = bool(done_map.get(item_key, False))
        adapted = self.layout.rect(item_key, width, height)
        if item_done:
            r = adapted or self.config["calibration_rects"].get(item_key, [0.4, 0.4, 0.5, 0.5])
            self.rect = [int(r[0] * width), int(r[1] * height), int(r[2] * width), int(r[3] * height)]
        else:
            # 未标定：优先用 16:9 / 16:10 两套标定插值到当前窗口。
            if adapted is None:
                adapted = reference_rect_for(item_key, width, height)
            if adapted is not None:
                self.rect = norm_rect_to_pixels(adapted, width, height)
                self._placed_from_reference = True
            else:
                self.rect = self._build_center_rect_by_item(width, height)
        if self._is_point_mode_item():
            # 点赞点位标定改为“单圆点模式”：
            # 兼容历史矩形数据，默认取矩形中心作为初始圆点位置。
            cx = int((self.rect[0] + self.rect[2]) / 2)
            cy = int((self.rect[1] + self.rect[3]) / 2)
            self.point = [cx, cy]
            self.rect = [cx - 1, cy - 1, cx + 1, cy + 1]
            if self._is_pull_new_experiment_scroll_item():
                action = self.layout.pull_scroll_action(width, height)
                # 只有已经标定过才回读历史点。未标定时配置里的 (0.5, 0.5) 是占位值，
                # 不能盖掉刚刚适配好的参考点。
                if item_done:
                    ax = action.get("x")
                    ay = action.get("y")
                    if isinstance(ax, (int, float)) and isinstance(ay, (int, float)):
                        self.point = [int(ax * width), int(ay * height)]
                        self.rect = [self.point[0] - 1, self.point[1] - 1, self.point[0] + 1, self.point[1] + 1]
                raw_dist = action.get("distance_down", action.get("distance", 0))
                try:
                    dist = max(0.0, float(raw_dist))
                except Exception:
                    dist = 0.0
                if item_done:
                    # 已保存过则沿用手填值；缺失时再用实验卡片行距估算。
                    if dist <= 0:
                        dist = float(self._estimate_pull_scroll_distance_from_experiment_points(height))
                elif self._placed_from_reference:
                    dist = float(REFERENCE_PULL_DISTANCE_DOWN)
                elif dist <= 0:
                    dist = float(self._estimate_pull_scroll_distance_from_experiment_points(height))
                dist_text = f"{dist:.2f}".rstrip("0").rstrip(".")
                self.scroll_distance_var = tk.StringVar(value=dist_text)
        elif self._is_experiment_switch_item():
            # 若历史已存在 12 点实验网格，优先用历史点位反推矩形，
            # 让用户二次标定时能在上次结果基础上微调。
            exp_points = self.layout.points("experiment_points", width, height)
            if isinstance(exp_points, list) and len(exp_points) == 12:
                px = [int(p[0] * width) for p in exp_points if isinstance(p, list) and len(p) == 2]
                py = [int(p[1] * height) for p in exp_points if isinstance(p, list) and len(p) == 2]
                if len(px) == 12 and len(py) == 12:
                    self.rect = [min(px), min(py), max(px), max(py)]
                    self._placed_from_reference = False
        elif self._is_body_part_item():
            # 身体部位模式读取历史 7 点，便于二次标定时直接微调。
            part_points = self.layout.points("body_part_points", width, height)
            if isinstance(part_points, list) and len(part_points) == 7:
                px = [int(p[0] * width) for p in part_points if isinstance(p, list) and len(p) == 2]
                py = [int(p[1] * height) for p in part_points if isinstance(p, list) and len(p) == 2]
                if len(px) == 7 and len(py) == 7:
                    self.rect = [min(px), min(py), max(px), max(py)]
                    self._placed_from_reference = False
        elif item_key in ("bar_female", "bar_male"):
            # 与「敏感进度条」完全同宽、同高、左右对齐；仅保留纵向位置由用户调整（整体上下平移）。
            # 游戏布局自上而下：敏感(蓝) → 女(红) → 男(红)。首次打开时默认纵向错开，减少框到蓝条或与另一条重叠。
            sr = self.layout.rect("sensitive_progress_bar", width, height)
            if sr is None:
                sr = self.config["calibration_rects"].get("sensitive_progress_bar")
            done_sens = bool(self.config.get("calibration_done", {}).get("sensitive_progress_bar", False))
            if isinstance(sr, (list, tuple)) and len(sr) == 4 and done_sens:
                sx1 = int(sr[0] * width)
                sy1 = int(sr[1] * height)
                sx2 = int(sr[2] * width)
                sy2 = int(sr[3] * height)
                if sx1 > sx2:
                    sx1, sx2 = sx2, sx1
                if sy1 > sy2:
                    sy1, sy2 = sy2, sy1
                bar_h = max(2, sy2 - sy1)
                if sx2 - sx1 >= 2 and bar_h >= 2:
                    gap_px = max(4, int(height * 0.008))
                    done_f = bool(done_map.get("bar_female", False))
                    done_m = bool(done_map.get("bar_male", False))
                    if item_key == "bar_female" and not done_f:
                        ny1 = min(max(0, height - bar_h), sy2 + gap_px)
                        ny2 = ny1 + bar_h
                        self.rect = [sx1, ny1, sx2, ny2]
                    elif item_key == "bar_male" and not done_m:
                        frn = self.config["calibration_rects"].get("bar_female")
                        if isinstance(frn, (list, tuple)) and len(frn) == 4 and done_f:
                            fy1 = int(min(frn[1], frn[3]) * height)
                            fy2 = int(max(frn[1], frn[3]) * height)
                            ny1 = min(max(0, height - bar_h), fy2 + gap_px)
                        else:
                            # 尚未标定女条时，退化为敏感条下方第二格位置，避免与蓝条同高。
                            ny1 = min(max(0, height - bar_h), sy2 + gap_px + bar_h + gap_px)
                        ny2 = ny1 + bar_h
                        self.rect = [sx1, ny1, sx2, ny2]
                    else:
                        ox1, oy1, ox2, oy2 = self.rect
                        mid_y = (oy1 + oy2) / 2.0
                        ny1 = int(round(mid_y - bar_h / 2.0))
                        ny2 = ny1 + bar_h
                        max_y1 = max(0, height - bar_h)
                        ny1 = max(0, min(max_y1, ny1))
                        ny2 = ny1 + bar_h
                        self.rect = [sx1, ny1, sx2, ny2]
                    self._bar_lock = {"x1": sx1, "x2": sx2, "h": bar_h}
                    # 宽高已跟敏感条对齐，不再宣称这是参考布局原框。
                    self._placed_from_reference = False

        self._apply_like_column_x_lock(width)

        self.win = tk.Toplevel(self.root)
        self.win.title(f"标定: {item_label}")
        # 去掉系统标题栏与边框，避免窗口装饰造成坐标偏移。
        # 这样 canvas 坐标可与游戏窗口像素坐标一一对应。
        self.win.overrideredirect(True)
        self.win.geometry(f"{width}x{height}+{left}+{top}")
        self.win.attributes("-topmost", True)
        if self._is_pull_new_experiment_scroll_item():
            # 特殊规则：该标定项不使用暗色遮罩层。
            # 通过 transparentcolor 仅保留绘制元素与控制面板，背景保持透明。
            transparent_bg = "#ff00ff"
            self.win.configure(bg=transparent_bg)
            self.win.attributes("-transparentcolor", transparent_bg)
        else:
            self.win.configure(bg=BG_APP)
            # 提升标定层整体可见度，避免边框/点位/文字过淡看不清。
            self.win.attributes("-alpha", 0.48)
        self.win.protocol("WM_DELETE_WINDOW", self.cancel)
        # 让回车可直接应用，Esc 直接取消，提升标定操作效率。
        self.win.bind("<Return>", lambda _e: self.save())
        self.win.bind("<Escape>", lambda _e: self.cancel())
        self.win.focus_force()

        panel = tk.Frame(self.win, bg=BG_SUBCARD, padx=6, pady=4)
        panel.place(x=10, y=10)
        toolbar = tk.Frame(panel, bg=BG_SUBCARD)
        toolbar.pack(fill="x")
        button(toolbar, "保存  ·  Enter", self.save, "Primary.TButton").pack(side="left", padx=(0, 4))
        button(toolbar, "取消  ·  Esc", self.cancel).pack(side="left")
        if self._can_refine_edges():
            self._refine_button = button(toolbar, "边缘精修", self.refine_edges, width=9)
            self._refine_button.pack(side="left", padx=(4, 0))
        label(toolbar, item_label, bold=True).pack(side="left", padx=(8, 0))
        if self._is_pull_new_experiment_scroll_item():
            label(toolbar, "向下滚动距离：", size=9).pack(side="left", padx=(8, 4))
            entry = tk.Entry(toolbar, textvariable=self.scroll_distance_var, width=6)
            entry.pack(side="left", padx=(0, 6))
            # 打开时默认聚焦到输入框，便于直接录入距离。
            entry.focus_set()
        if self.item_key == "like_pool":
            # 环宽与运行时 vision 统计共用同一比例字段；滑块实时刷新内孔预览。
            fitted = self.layout.like_pool_fitted_width(width, height)
            rw0 = fitted if isinstance(fitted, (int, float)) else self._ring_width()
            if isinstance(fitted, (int, float)):
                self._initial_refined_ring_rect = tuple(self.rect)
            self.ring_width_var = tk.DoubleVar(value=rw0)
            label(toolbar, "环宽比例：", size=9).pack(side="left", padx=(8, 4))
            tk.Scale(
                toolbar,
                from_=0.05,
                to=0.45,
                resolution=0.01,
                orient="horizontal",
                length=min(160, max(80, width // 5)),
                variable=self.ring_width_var,
                command=lambda _v: self.redraw(),
                bg=BG_SUBCARD,
                fg=FG_MAIN,
                highlightthickness=0,
            ).pack(side="left", padx=(0, 8))
        tip_text = self._refine_hint()
        if self._placed_from_reference:
            tip_text = f"{tip_text}。{layout_adapt_note(width, height)}"
        tip = label(panel, tip_text, size=9, fg=FG_MUTED, justify="left",
                    wraplength=max(1, width - 36))
        tip.pack(anchor="w", pady=(3, 0))
        if self._can_refine_edges():
            self._refine_tip = tip
        # 避免标定操作面板遮挡目标框（特别是左上角小目标，如“实验选定标志”）。
        # 若默认左上角面板与标定框重叠，则自动挪到窗口底部。
        panel.update_idletasks()
        panel_w = panel.winfo_width()
        panel_h = panel.winfo_height()
        panel_x = 10
        panel_y = 10
        rx1, ry1, rx2, ry2 = self.rect
        overlap_x = not (panel_x + panel_w < rx1 or panel_x > rx2)
        # 画布上的名称标签可能画在框体上方，检测重叠时把框顶向上虚拟扩展一段，避免控制条挡住标签区。
        label_reserve_top = 36
        expanded_top = max(0, ry1 - label_reserve_top)
        overlap_y = not (panel_y + panel_h < expanded_top or panel_y > ry2)
        if overlap_x and overlap_y and (not self._is_pull_new_experiment_scroll_item()):
            panel_y = max(10, self.game_height - panel_h - 10)
            panel.place_configure(x=panel_x, y=panel_y)

        canvas_bg = "#ff00ff" if self._is_pull_new_experiment_scroll_item() else BG_APP
        self.canvas = tk.Canvas(self.win, bg=canvas_bg, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.redraw()
        self.canvas.bind("<ButtonPress-1>", self.on_left_down)
        if self._can_reselect_rect():
            self.canvas.bind("<Shift-ButtonPress-1>", lambda event: self.on_left_down(event, reselect=True))
        self.canvas.bind("<B1-Motion>", self.on_left_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_up)
        self.canvas.bind("<Motion>", self.on_motion)
        # 画布创建在后，可能遮住上方面板；显式提升面板层级确保输入控件可见可点。
        panel.lift()

        self.state.calibration_active = True
        self.state.manual_pause = True
        self.state.set_status(f"标定中: {item_label}")

    def _rects_overlap(self, a, b):
        """两轴对齐矩形是否相交（含贴边视为不相交，避免零宽条误判）。"""
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)

    def _draw_label_outside(self, target_rect, text):
        """
        将标签绘制在目标框/点位外侧，避免遮挡边框或定位点。
        使用字体测量计算包围盒，在多个候选位置中选取与 target_rect 不相交且尽量在窗口内的一处。
        """
        x1, y1, x2, y2 = target_rect
        gw, gh = self.game_width, self.game_height
        font_ui = ("Microsoft YaHei UI", 11, "bold")
        fobj = tkfont.Font(family="Microsoft YaHei UI", size=11, weight="bold")
        tw = int(fobj.measure(text))
        th = max(14, int(fobj.metrics("linespace")))
        margin = 8

        def bbox_nw(tx, ty):
            return (tx, ty, tx + tw, ty + th)

        def ok_pos(tx, ty):
            bb = bbox_nw(tx, ty)
            if self._rects_overlap(bb, target_rect):
                return False
            # 允许轻微贴边，整块尽量留在游戏窗口内。
            pad = 2
            if bb[0] < -pad or bb[1] < -pad or bb[2] > gw + pad or bb[3] > gh + pad:
                return False
            return True

        cx = (x1 + x2 - tw) / 2.0
        candidates = [
            (cx, y1 - th - margin),
            (cx, y2 + margin),
            (x1 - tw - margin, (y1 + y2 - th) / 2.0),
            (x2 + margin, (y1 + y2 - th) / 2.0),
            (float(x1), y1 - th - margin),
            (float(x1), y2 + margin),
        ]
        tx, ty = float(x1), float(max(4, y1 - th - margin))
        for cand in candidates:
            ctx, cty = cand
            if ok_pos(ctx, cty):
                tx, ty = ctx, cty
                break
        else:
            # 兜底：贴游戏窗口左上角或右上角文字区，仍尽量避免盖住标定框。
            for try_tx, try_ty in ((4.0, 4.0), (max(4.0, gw - tw - 4), 4.0), (4.0, max(4.0, gh - th - 4))):
                if ok_pos(try_tx, try_ty):
                    tx, ty = try_tx, try_ty
                    break

        # 先画深色描边，再画亮色正文，提升复杂背景上的可读性。
        self.canvas.create_text(
            tx + 1,
            ty + 1,
            anchor="nw",
            text=text,
            fill="#111827",
            font=font_ui,
        )
        self.canvas.create_text(
            tx,
            ty,
            anchor="nw",
            text=text,
            fill="#ffe066",
            font=font_ui,
        )

    def redraw(self):
        self.canvas.delete("all")
        if self._refinement is not None:
            original = self._refinement.original
            if self._is_point_mode_item():
                x1, y1, x2, y2 = original
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                radius = self.point_radius + 2
                self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                                        outline="#ffd38f", width=2, dash=(5, 4))
            else:
                self.canvas.create_rectangle(*original, outline="#ffd38f", width=2, dash=(5, 4))
        if self._is_point_mode_item():
            # 点位模式使用圆点可视化，仅表达“执行坐标”，不再表达区域范围。
            cx, cy = self.point
            r = self.point_radius
            self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#00ff88", width=3)
            self.canvas.create_line(cx - 16, cy, cx + 16, cy, fill="#00ff88", width=2)
            self.canvas.create_line(cx, cy - 16, cx, cy + 16, fill="#00ff88", width=2)
            label = self.item_label
            if self._is_pull_new_experiment_scroll_item():
                dist = self._get_pull_scroll_distance_from_input()
                label = f"{self.item_label} | 向下距离:{dist}"
            self._draw_label_outside([cx - r, cy - r, cx + r, cy + r], label)
            return

        if self._is_experiment_switch_item():
            x1, y1, x2, y2 = self.rect
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff88", width=3)
            points = self._build_experiment_grid_points()
            # 3x4 网格：统一横向/纵向间距，拖动矩形即可整体调整网格密度。
            for idx, (px, py) in enumerate(points, start=1):
                self.canvas.create_oval(px - 6, py - 6, px + 6, py + 6, outline="#00ff88", width=3)
                self.canvas.create_text(
                    px + 8,
                    py - 8,
                    anchor="nw",
                    text=str(idx),
                    fill="#ffe066",
                    font=("Microsoft YaHei UI", 10, "bold"),
                )
            cur_exp = self.config.get("current_experiment", [1, 1])
            self._draw_label_outside([x1, y1, x2, y2], f"{self.item_label} 当前实验: ({cur_exp[0]},{cur_exp[1]})")
            return

        if self._is_body_part_item():
            x1, y1, x2, y2 = self.rect
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff88", width=3)
            points = self._build_body_part_points()
            for idx, (px, py) in enumerate(points, start=1):
                self.canvas.create_oval(px - 6, py - 6, px + 6, py + 6, outline="#00ff88", width=3)
                self.canvas.create_text(
                    px + 8,
                    py - 8,
                    anchor="nw",
                    text=str(idx),
                    fill="#ffe066",
                    font=("Microsoft YaHei UI", 10, "bold"),
                )
            cur_part = int(self.config.get("current_body_part", 1))
            self._draw_label_outside([x1, y1, x2, y2], f"{self.item_label} 当前: {cur_part}")
            return

        if self._is_like_pool_item():
            x1, y1, x2, y2 = self.rect
            rw = self._ring_width()
            bbox = _draw_like_pool_annulus_on_canvas(self.canvas, x1, y1, x2, y2, rw)
            if bbox is None:
                self.canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff88", width=3)
                bbox = [x1, y1, x2, y2]
            pct = int(round(max(0.05, min(0.45, rw)) * 100))
            self._draw_label_outside(bbox, f"{self.item_label} 环宽比{pct}%")
            return

        x1, y1, x2, y2 = self.rect
        vertices = self._refinement.vertices if self._refinement is not None else None
        if vertices is None:
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff88", width=3)
        else:
            coords = (vertices + (x1, y1)).ravel().tolist()
            self.canvas.create_polygon(*coords, fill="", outline="#00ff88", width=3)
        if self.item_key == EXPERIMENT_RESET_TEMPLATE:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="#f59e0b", outline="")
        self._draw_label_outside([x1, y1, x2, y2], self.item_label)

    def clamp(self):
        if self._is_point_mode_item():
            # 圆点模式只需约束单点坐标，避免越界到游戏窗口外。
            px, py = self.point
            if self._like_x_lock is not None:
                px = int(self._like_x_lock)
            px = max(0, min(self.game_width - 1, px))
            py = max(0, min(self.game_height - 1, py))
            self.point = [px, py]
            self.rect = [px - 1, py - 1, px + 1, py + 1]
            return

        if self._bar_lock is not None:
            # 女/男条：宽高与左右与敏感条一致，仅钳制纵向平移。
            h = int(self._bar_lock["h"])
            x1 = int(self._bar_lock["x1"])
            x2 = int(self._bar_lock["x2"])
            y1 = int(self.rect[1])
            y1 = max(0, min(self.game_height - h, y1))
            y2 = y1 + h
            self.rect = [x1, y1, x2, y2]
            return

        x1, y1, x2, y2 = self.rect
        x1 = max(0, min(self.game_width - 2, x1))
        y1 = max(0, min(self.game_height - 2, y1))
        x2 = max(x1 + 2, min(self.game_width, x2))
        y2 = max(y1 + 2, min(self.game_height, y2))
        self.rect = [x1, y1, x2, y2]

    def in_rect(self, x, y):
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2

    def get_drag_mode(self, x, y):
        x1, y1, x2, y2 = self.rect
        if self._bar_lock is not None:
            # 仅允许框内拖动整体上下平移，不提供边角缩放（尺寸由敏感条决定）。
            if x1 <= x <= x2 and y1 <= y <= y2:
                return "move"
            return None

        # 精修后的图标可能只有十几像素，不能让边角命中区吞掉整个框。
        tx = min(self.edge_threshold, max(1, (x2 - x1) // 4))
        ty = min(self.edge_threshold, max(1, (y2 - y1) // 4))
        near_left = abs(x - x1) <= tx
        near_right = abs(x - x2) <= tx
        near_top = abs(y - y1) <= ty
        near_bottom = abs(y - y2) <= ty
        inside = self.in_rect(x, y)

        if near_left and near_top:
            return "nw"
        if near_right and near_top:
            return "ne"
        if near_left and near_bottom:
            return "sw"
        if near_right and near_bottom:
            return "se"
        if near_left and inside:
            return "w"
        if near_right and inside:
            return "e"
        if near_top and inside:
            return "n"
        if near_bottom and inside:
            return "s"
        if inside:
            return "move"
        return None

    def on_left_down(self, event, *, reselect=False):
        if self._is_point_mode_item():
            # 圆点模式：按下即更新目标点并进入拖动。
            self.drag_mode = "point"
            self._apply_point_edit(event)
            return

        mode = self.get_drag_mode(event.x, event.y)
        if self._can_reselect_rect() and (mode is None or reselect):
            mode = "select"
        if mode is None:
            return
        self.drag_mode = mode
        self.last_xy = (event.x, event.y)

    def on_left_move(self, event):
        if self.drag_mode is None:
            return

        if self._is_point_mode_item() and self.drag_mode == "point":
            self._apply_point_edit(event)
            return

        dx, dy = event.x - self.last_xy[0], event.y - self.last_xy[1]
        x1, y1, x2, y2 = self.rect

        if self.drag_mode == "select":
            # 始终使用按下点作锚，允许向任意方向拖动，再裁到游戏窗口内。
            ax, ay = self.last_xy
            lx, rx = sorted((ax, max(0, min(self.game_width, event.x))))
            ty, by = sorted((ay, max(0, min(self.game_height, event.y))))
            if rx - lx >= 4 and by - ty >= 4:
                self._apply_rect_edit([lx, ty, rx, by])
            return

        if self._bar_lock is not None and self.drag_mode == "move":
            # 忽略水平位移，避免误触导致框体漂移（左右已锁定）。
            h = int(self._bar_lock["h"])
            y1 += dy
            rect = [int(self._bar_lock["x1"]), y1, int(self._bar_lock["x2"]), y1 + h]
            self.last_xy = (event.x, event.y)
            self._apply_rect_edit(rect)
            return

        if self.drag_mode == "move":
            rect = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        else:
            if "w" in self.drag_mode:
                x1 += dx
            if "e" in self.drag_mode:
                x2 += dx
            if "n" in self.drag_mode:
                y1 += dy
            if "s" in self.drag_mode:
                y2 += dy
            rect = [x1, y1, x2, y2]

        self.last_xy = (event.x, event.y)
        self._apply_rect_edit(rect)

    def _apply_point_edit(self, event):
        old_point = self.point
        self.point = [event.x, event.y]
        self.clamp()
        if self.point != old_point:
            self._redraw_manual_edit()

    def _apply_rect_edit(self, rect):
        old_rect = self.rect
        self.rect = rect
        self.clamp()
        if self.rect != old_rect:
            self._redraw_manual_edit()

    def _redraw_manual_edit(self):
        if self._refinement is not None or (
            self._refine_tip is not None and self._refine_tip.cget("text") != self._refine_hint()
        ):
            self._clear_refinement()
        self.redraw()

    def on_left_up(self, event):
        if self.drag_mode == "select":
            self.on_left_move(event)
        self.drag_mode = None

    def on_motion(self, event):
        if self._is_point_mode_item():
            cursor = "sb_v_double_arrow" if self._like_x_lock is not None else "crosshair"
            self.canvas.configure(cursor=cursor)
            return

        if self._bar_lock is not None:
            self.canvas.configure(cursor="sb_v_double_arrow" if self.get_drag_mode(event.x, event.y) else "arrow")
            return

        mode = self.get_drag_mode(event.x, event.y)
        cursor_map = {
            "move": "fleur",
            "n": "sb_v_double_arrow",
            "s": "sb_v_double_arrow",
            "e": "sb_h_double_arrow",
            "w": "sb_h_double_arrow",
            "ne": "top_right_corner",
            "sw": "bottom_left_corner",
            "nw": "top_left_corner",
            "se": "bottom_right_corner",
        }
        self.canvas.configure(cursor=cursor_map.get(mode, "crosshair" if self._can_reselect_rect() else "arrow"))

    def _get_pull_scroll_distance_from_input(self):
        """
        读取“拉出新实验滚动”的向下滚动距离输入并做兜底清洗：
        - 空值/非法值统一回退 0；
        - 负数统一钳制为 0；
        - 支持小数（例如 8.5）。
        """
        if self.scroll_distance_var is None:
            return 0.0
        try:
            value = float(str(self.scroll_distance_var.get()).strip())
        except Exception:
            value = 0.0
        return max(0.0, value)

    def _print_bar_stack_layout_hints_after_save(self, item_key, norm):
        """
        游戏内自上而下为：敏感进度条(蓝) → 女进度条(红) → 男进度条(红)。
        若归一化矩形纵向与其它条严重交叠，运行时红色掩膜会读到错误行，表现为「总是一侧条偏高」。
        此处仅打印提示，不修改用户坐标。
        """
        eps = 0.005
        rects = self.config.get("calibration_rects", {})
        done = self.config.get("calibration_done", {})

        def bottom(nr):
            return max(float(nr[1]), float(nr[3]))

        def top(nr):
            return min(float(nr[1]), float(nr[3]))

        s = rects.get("sensitive_progress_bar")
        if item_key == "bar_female" and done.get("sensitive_progress_bar") and isinstance(s, (list, tuple)) and len(s) == 4:
            if top(norm) < bottom(s) - eps:
                log(C.CL001, reason="female_above_sensitive")
        if item_key == "bar_male":
            f = rects.get("bar_female")
            if done.get("bar_female") and isinstance(f, (list, tuple)) and len(f) == 4:
                if top(norm) < bottom(f) - eps:
                    log(C.CL001, reason="male_above_female")
        if item_key == "bar_female":
            m = rects.get("bar_male")
            if done.get("bar_male") and isinstance(m, (list, tuple)) and len(m) == 4:
                if bottom(norm) > top(m) + eps:
                    log(C.CL001, reason="female_below_male")

    def save(self):
        self.clamp()
        x1, y1, x2, y2 = self.rect
        norm = [x1 / self.game_width, y1 / self.game_height, x2 / self.game_width, y2 / self.game_height]
        save_template = self.item_key in _TEMPLATE_CALIBRATION_ITEMS
        crop = mask = None
        refinement = self._refinement if self._refinement and tuple(self.rect) == self._refinement.bounds else None
        if refinement is not None:
            # 精修确认后直接保存预览对应的帧，避免动画或悬停变化导致模板与边界不符。
            crop, mask = refinement.crop, refinement.mask
        elif save_template or self.item_key in ("bar_female", "bar_male"):
            frame = self._capture_game_frame()
            if frame is None:
                msg = f"无法截取「{self.item_label}」，请确认游戏可见后重试"
                self.state.set_status(msg)
                self._set_refine_tip(msg)
                return
            crop = frame[y1:y2, x1:x2]

        if save_template:
            # 匹配器按窗口宽度相对 PROFILE_WIDTH 缩放模板，因此新模板统一存基准尺寸。
            if self.game_width != PROFILE_WIDTH:
                scale = PROFILE_WIDTH / self.game_width
                h, w = crop.shape[:2]
                size = max(1, round(w * scale)), max(1, round(h * scale))
                if mask is None:
                    crop = cv2.resize(crop, size)
                else:
                    crop, mask = resize_masked_template(crop, mask, size)
            if self.item_key in PLAYER_LIST_MARKER_KEYS and marker_template(crop, self.item_key) is None:
                icon = "亮色下箭头" if self.item_key == "player_list_open" else "绿色心形"
                msg = f"模板中未找到{icon}，请在对应列表状态重新框选"
                self.state.set_status(msg)
                self._set_refine_tip(msg)
                return
            if mask is not None:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if cv2.meanStdDev(gray, mask=mask)[1][0, 0] < 1:
                    self._set_refine_tip("模板缩放后对比不足，请扩大游戏窗口后重试")
                    return
                crop = np.dstack((crop, mask))
                crop[mask == 0] = 0
            rel_path = str(Path("assets") / "templates" / f"custom_{self.item_key}.png")
            try:
                saved = cv2.imwrite(str(PROJECT_ROOT / rel_path), crop)
            except (cv2.error, OSError):
                saved = False
            if not saved:
                msg = f"无法保存「{self.item_label}」模板，请重试"
                self.state.set_status(msg)
                self._set_refine_tip(msg)
                return
            self.config["custom_templates"][self.item_key] = rel_path
            self.config["template_regions"][self.item_key] = norm
            if self.item_key == EXPERIMENT_RESET_TEMPLATE:
                self.config["experiment_reset_points"] = [[(norm[0] + norm[2]) / 2, (norm[1] + norm[3]) / 2]]

        if self._is_point_mode_item():
            # 点赞项只保留单点：为了复用既有数据结构，写为零面积矩形 [x,y,x,y]。
            # 后续计算中心点时仍可得到准确点击坐标。
            px, py = self.point
            nx = px / self.game_width
            ny = py / self.game_height
            norm = [nx, ny, nx, ny]
        self.config["calibration_rects"][self.item_key] = norm
        if self._is_like_item():
            self._sync_like_column_x(norm[0])

        # 赞池：同步保存环宽比例（无模板截图）。
        if self.item_key == "like_pool":
            rw_save = self._ring_width()
            self.config["like_pool_ring_width_ratio"] = rw_save
            if refinement is not None or tuple(self.rect) == self._initial_refined_ring_rect:
                self.config["like_pool_fitted_width"] = rw_save
            else:
                self.config.pop("like_pool_fitted_width", None)

        # 女进度条：bar_regions 供 detect_bars 裁切；bar_profiles 仍写入备查（运行时女/男填充率已改用固定红色掩膜）。
        if self.item_key == "bar_female":
            self.config["bar_regions"]["bar1"] = norm
            self.config["bar_profiles"]["bar1"] = sample_hsv_profile(crop)
            # 清理历史版本遗留的“bar_female 模板匹配”配置，避免与进度条纠偏混用。
            self.config["custom_templates"].pop("bar_female", None)
            self.config["template_regions"].pop("bar_female", None)
        # 男进度条：独立保存区域与颜色采样
        elif self.item_key == "bar_male":
            self.config["bar_regions"]["bar2"] = norm
            self.config["bar_profiles"]["bar2"] = sample_hsv_profile(crop)
        elif self.item_key == "scroll_area":
            self.config["scroll_region"] = norm
            if refinement is not None and refinement.vertices is not None:
                self.config["scroll_region_outline"] = (
                    (refinement.vertices + 0.5) / (x2 - x1, y2 - y1)
                ).tolist()
            else:
                self.config.pop("scroll_region_outline", None)
        elif self._is_like_item():
            # like_pool 已在上文单独保存环宽，此处仅聚合 like1~like6 为 like_points。
            points = []
            for idx in range(1, 7):
                rr = self.config["calibration_rects"][f"like{idx}"]
                points.append([(rr[0] + rr[2]) / 2, (rr[1] + rr[3]) / 2])
            self.config["like_points"] = points
        elif self._is_pull_new_experiment_scroll_item():
            # 记录滚轮执行参数：坐标 + 用户输入的“向下滚动距离”。
            self.clamp()
            px, py = self.point
            distance_down = self._get_pull_scroll_distance_from_input()
            self.config["pull_new_experiment_scroll_action"] = {
                "x": px / self.game_width,
                "y": py / self.game_height,
                "distance_down": distance_down,
            }
        elif self._is_experiment_switch_item():
            # 将矩形内 3x4 网格点保存为归一化坐标，顺序固定为 1~12：
            # 1~4 第一行，5~8 第二行，9~12 第三行。
            exp_points = []
            for px, py in self._build_experiment_grid_points():
                exp_points.append([px / self.game_width, py / self.game_height])
            self.config["experiment_points"] = exp_points
            # 若当前实验索引缺失/非法，回落到 (1,1)。
            cur_exp = self.config.get("current_experiment", [1, 1])
            if (
                (not isinstance(cur_exp, list))
                or len(cur_exp) != 2
                or (not isinstance(cur_exp[0], int))
                or (not isinstance(cur_exp[1], int))
                or cur_exp[0] < 1
                or cur_exp[0] > 3
                or cur_exp[1] < 1
                or cur_exp[1] > 4
            ):
                self.config["current_experiment"] = [1, 1]
        if self._is_body_part_item():
            part_points = []
            for px, py in self._build_body_part_points():
                part_points.append([px / self.game_width, py / self.game_height])
            self.config["body_part_points"] = part_points
            cur_part = self.config.get("current_body_part", 1)
            if (not isinstance(cur_part, int)) or cur_part < 1 or cur_part > 7:
                self.config["current_body_part"] = 1

        if self.item_key in ("bar_female", "bar_male"):
            self.config.setdefault("bar_calibrated_centers", {})[self.item_key] = (norm[1] + norm[3]) / 2
            self._print_bar_stack_layout_hints_after_save(self.item_key, norm)

        self.config["calibration_done"][self.item_key] = True
        self.config_store.save()
        save_layout_profile_from_config(self.config, self.game_width, self.game_height, item_key=self.item_key)
        self.layout.reload()
        # 标定完成后不自动恢复，等待用户点“继续运行”再进入自动流程。
        self.state.calibration_updated = True
        self.state.manual_pause = True
        self.state.set_status(f"已应用标定: {self.item_label}（等待继续运行）")
        self.win.destroy()
        self.win = None
        self._refinement = None
        self._refine_button = self._refine_tip = None
        self.state.calibration_active = False
        if self._is_pull_new_experiment_scroll_item() and self.replay_scroll is not None:
            self.replay_scroll()

    def cancel(self):
        # 不强制恢复 manual_pause：
        # 原来无条件设 False 会导致用户在标定窗口按 ESC 后自动流程立即恢复，
        # 现在只关闭窗口，由用户主动点"开始/继续"或按 F1 决定何时恢复。
        self.state.set_status("取消标定")
        if self.is_open():
            self.win.destroy()
        self.win = None
        self._refinement = None
        self._refine_button = self._refine_tip = None
        self.state.calibration_active = False


class AllCalibrationOverlay:
    """F12 调试叠加层：绘制所有标定框/点位。"""

    def __init__(self, root, config_store, state, window_service, *, layout=None):
        self.root = root
        self.config_store = config_store
        self.state = state
        self.window_service = window_service
        self.layout = layout if layout is not None else LayoutAdapter(window_service)
        self.win = None
        self.canvas = None
        self._mask_outlines = {}

    @property
    def config(self):
        return self.config_store.data

    def is_open(self):
        return self.win is not None and self.win.winfo_exists()

    def open(self):
        if self.is_open():
            return
        left, top, width, height = self.window_service.get_visible_game_region()
        self.win = tk.Toplevel(self.root)
        self.win.title("all-calibration-debug")
        self.win.overrideredirect(True)
        self.win.geometry(f"{width}x{height}+{left}+{top}")
        self.win.attributes("-topmost", True)
        self.win.configure(bg=BG_APP)
        # 提升 F12 调试叠加层可见度，避免边框/点位/文字过淡看不清。
        self.win.attributes("-alpha", 0.48)
        self.canvas = tk.Canvas(self.win, bg=BG_APP, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.redraw()

    def close(self):
        if self.is_open():
            self.win.destroy()
        self.win = None
        self.canvas = None
        self._mask_outlines.clear()

    def _draw_mask_outline(self, key, rect, width, height, color):
        path = resolve_template_path(self.layout, self.config, key, width, height)
        if path not in self._mask_outlines:
            outline = None
            pixels = load_template_pixels(path) if Path(path).is_file() else None
            if pixels is not None and pixels[1] is not None:
                mask = pixels[1]
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    points = cv2.approxPolyDP(contour, 0.006 * cv2.arcLength(contour, True), True)
                    if len(points) >= 3:
                        outline = (points.reshape(-1, 2) + 0.5) / mask.shape[::-1]
            self._mask_outlines[path] = outline
        outline = self._mask_outlines[path]
        if outline is None:
            return False
        self._draw_relative_outline(outline, rect, color)
        return True

    def _draw_relative_outline(self, outline, rect, color):
        x1, y1, x2, y2 = rect
        coords = (np.asarray(outline) * (x2 - x1, y2 - y1) + (x1, y1)).ravel().tolist()
        self.canvas.create_polygon(*coords, fill="", outline=color, width=3)

    def _draw_label_outside(self, target_rect, text, color):
        """
        将标签绘制在目标框外侧，避免遮挡边框/定位点。
        优先放在目标上方；若空间不足则放在下方。
        """
        x1, y1, x2, y2 = target_rect
        top_y = y1 - 24
        if top_y >= 4:
            tx, ty = x1, top_y
        else:
            tx = x1
            ty = min(max(4, y2 + 8), self.win.winfo_height() - 24)
        self.canvas.create_text(
            tx + 1,
            ty + 1,
            anchor="nw",
            text=text,
            fill="#111827",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        self.canvas.create_text(
            tx,
            ty,
            anchor="nw",
            text=text,
            fill=color,
            font=("Microsoft YaHei UI", 10, "bold"),
        )

    def redraw(self):
        if not self.is_open():
            return
        left, top, width, height = self.window_service.get_visible_game_region()
        self.win.geometry(f"{width}x{height}+{left}+{top}")
        self.canvas.delete("all")
        done_map = self.config.get("calibration_done", {})
        selected_keys = list(getattr(self.state, "calibration_overlay_selected_keys", []))
        selected_set = set(selected_keys)
        for key, label in CALIBRATION_ITEMS:
            if selected_set and key not in selected_set:
                continue
            rect = self.layout.rect(key, width, height) or self.config.get("calibration_rects", {}).get(key)
            if (not isinstance(rect, list)) or len(rect) != 4:
                continue
            x1 = int(rect[0] * width)
            y1 = int(rect[1] * height)
            x2 = int(rect[2] * width)
            y2 = int(rect[3] * height)
            color = "#22c55e" if bool(done_map.get(key, False)) else "#ef4444"
            if key == "like_pool":
                rw_dbg = self.layout.like_pool_fitted_width(width, height)
                if not isinstance(rw_dbg, (int, float)):
                    rw_dbg = float(self.config.get("like_pool_ring_width_ratio", 0.14))
                bbox = _draw_like_pool_annulus_on_canvas(self.canvas, x1, y1, x2, y2, rw_dbg, outer_color=color)
                if bbox is None:
                    self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
                    bbox = [x1, y1, x2, y2]
                self._draw_label_outside(bbox, label, color)
                continue
            drew_outline = False
            if key == "scroll_area":
                outline = self.layout.scroll_region_outline(width, height, fallback=self.config.get("scroll_region_outline"))
                if outline is not None:
                    self._draw_relative_outline(outline, (x1, y1, x2, y2), color)
                    drew_outline = True
            elif key in _HEXAGON_TEMPLATE_ITEMS:
                drew_outline = self._draw_mask_outline(key, (x1, y1, x2, y2), width, height, color)
            if not drew_outline:
                self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
            if key == EXPERIMENT_RESET_TEMPLATE and done_map.get(key):
                points = self.layout.points("experiment_reset_points", width, height)
                points = points or self.config.get("experiment_reset_points", [])
                if points:
                    cx, cy = int(points[0][0] * width), int(points[0][1] * height)
                    self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill="#f59e0b", outline="")
            self._draw_label_outside([x1, y1, x2, y2], label, color)
        # 实验卡片点位（若存在）附加绘制
        if (not selected_set) or ("experiment_switch" in selected_set):
            exp_points = self.layout.points("experiment_points", width, height)
            for idx, p in enumerate(exp_points, start=1):
                if isinstance(p, list) and len(p) == 2:
                    px = int(p[0] * width)
                    py = int(p[1] * height)
                    self.canvas.create_oval(px - 4, py - 4, px + 4, py + 4, outline="#f59e0b", width=3)
                    self.canvas.create_text(px + 8, py - 10, anchor="nw", text=str(idx), fill="#f59e0b")
        # 身体部位点位（若存在）附加绘制
        if (not selected_set) or ("body_part_switch" in selected_set):
            part_points = self.layout.points("body_part_points", width, height)
            for idx, p in enumerate(part_points, start=1):
                if isinstance(p, list) and len(p) == 2:
                    px = int(p[0] * width)
                    py = int(p[1] * height)
                    self.canvas.create_oval(px - 4, py - 4, px + 4, py + 4, outline="#38bdf8", width=3)
                    self.canvas.create_text(px + 8, py - 10, anchor="nw", text=str(idx), fill="#38bdf8")


def launch_floating_window(config_store, state, window_service, replay_scroll=None, *, layout=None) -> bool:
    """Run the floating console and return whether the user requested a restart."""
    identify_console_app()
    root = tk.Tk()
    root.title("autoFDX 悬浮控制台")
    root.withdraw()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()

    def saved_pair(key, fallback):
        try:
            x, y = config_store.data.get(key, fallback)
            return int(x), int(y)
        except (TypeError, ValueError, OverflowError):
            return fallback

    win_w, win_h_collapsed = saved_pair("ui_window_size", (560, 190))
    _, win_h_expanded = saved_pair("ui_window_expanded_size", (win_w, 530))
    win_x, win_y = saved_pair("ui_window_pos", (20, 20))
    # ConfigStore still accepts saved sizes from previous versions.
    min_win_w = min(460, screen_w)
    win_w = max(min_win_w, min(screen_w, win_w))
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg=BG_APP)
    install_icon(root)
    install_theme(root)

    like_enabled_var = tk.BooleanVar(value=bool(config_store.data.get("like_enabled", True)))
    like_force_next_var = tk.BooleanVar(value=bool(config_store.data.get("like_force_next", False)))
    experiment_switch_enabled_var = tk.BooleanVar(value=bool(config_store.data.get("experiment_switch_enabled", False)))
    single_cum_mode_enabled_var = tk.BooleanVar(value=bool(config_store.data.get("single_cum_mode_enabled", False)))
    overlay_dx_var = tk.BooleanVar(value=bool(config_store.data.get("overlay_dx_hook_enabled", False)))
    auto_refill_stamina_var = tk.BooleanVar(value=bool(config_store.data.get("auto_refill_stamina_enabled", False)))
    # True=Beta 通道（含 GitHub 预发布）；False=仅正式版 Release。
    update_beta_var = tk.BooleanVar(value=(config_store.data.get("update_channel", "release") == "beta"))
    if layout is None:
        layout = LayoutAdapter(window_service)
    overlay = CalibrationOverlay(root, config_store, state, window_service, replay_scroll=replay_scroll, layout=layout)
    all_overlay = AllCalibrationOverlay(root, config_store, state, window_service, layout=layout)
    selector_win = None
    selector_vars = {}
    save_pos_after_id = None
    is_pinned_topmost = True
    update_check_busy = False
    title_drag = (0, 0)
    resize_origin = (0, 0, 0, 0)
    last_overlay_raise = float("-inf")
    last_pause_click = float("-inf")
    handled_resume = None
    restart_requested = False

    def persist_window_pos():
        nonlocal save_pos_after_id
        save_pos_after_id = None
        preferences = {
            "ui_window_pos": [root.winfo_x(), root.winfo_y()],
            "ui_window_size": [win_w, win_h_collapsed],
            "ui_window_expanded_size": [win_w, win_h_expanded],
        }
        if any(config_store.data.get(key) != value for key, value in preferences.items()):
            config_store.data.update(preferences)
            config_store.save()

    def on_root_configure(event):
        nonlocal save_pos_after_id
        if event.widget is not root:
            return
        if save_pos_after_id is not None:
            root.after_cancel(save_pos_after_id)
        save_pos_after_id = root.after(250, persist_window_pos)

    def set_geometry(width, height, x, y):
        x = max(0, min(screen_w - width, x))
        y = max(0, min(screen_h - height, y))
        root.geometry(f"{width}x{height}+{x}+{y}")

    def on_title_press(event):
        nonlocal title_drag
        title_drag = (event.x_root - root.winfo_x(), event.y_root - root.winfo_y())

    def on_title_drag(event):
        if not is_pinned_topmost:
            dx, dy = title_drag
            set_geometry(win_w, root.winfo_height(), event.x_root - dx, event.y_root - dy)

    def on_resize_press(event):
        nonlocal resize_origin
        resize_origin = (event.x_root, event.y_root, root.winfo_width(), root.winfo_height())

    def min_height():
        drawer_height = max(165, round(155 * root.winfo_fpixels("1p"))) if view.page else 0
        return min(screen_h, view.compact_height() + drawer_height)

    def on_resize_drag(event, resize_width=True):
        nonlocal win_w, win_h_collapsed, win_h_expanded
        x, y, width, height = resize_origin
        left, top = root.winfo_x(), root.winfo_y()
        if resize_width:
            win_w = max(min_win_w, min(screen_w - left, width + event.x_root - x))
        new_h = max(min_height(), min(screen_h - top, height + event.y_root - y))
        if view.page:
            win_h_expanded = new_h
        else:
            win_h_collapsed = new_h
        set_geometry(win_w, new_h, left, top)

    def show_page(page, *, position=None):
        view.show_page(page)
        height = win_h_expanded if page else win_h_collapsed
        x, y = position if position is not None else (root.winfo_x(), root.winfo_y())
        root.minsize(min_win_w, min_height())
        set_geometry(win_w, min(screen_h, max(min_height(), height)), x, y)

    def toggle_page(page):
        show_page(None if view.page == page else page)

    def on_escape(_event):
        if view.page is not None:
            page_button = view.calibration_button if view.page == "calibration" else view.settings_button
            show_page(None)
            page_button.focus_set()

    def on_toggle_pin():
        nonlocal is_pinned_topmost
        is_pinned_topmost = not is_pinned_topmost
        apply_overlay_mode(force=True)
        view.set_pin(is_pinned_topmost)

    def apply_overlay_mode(force=False):
        nonlocal last_overlay_raise
        if force:
            root.attributes("-topmost", is_pinned_topmost)
            set_overlay_z_order(root, is_pinned_topmost)
            last_overlay_raise = monotonic()
        elif (overlay_dx_var.get() and is_pinned_topmost and not overlay.is_open()
              and not all_overlay.is_open() and selector_win is None
              and not any(isinstance(child, tk.Toplevel) and child.winfo_viewable()
                          for child in root.winfo_children())
              and monotonic() - last_overlay_raise >= 1.0):
            set_overlay_z_order(root, True)
            last_overlay_raise = monotonic()

    def apply_pause_ui_text():
        view.set_status(
            state.manual_pause,
            " ".join(str(state.current_status).split()) if state.current_status != "init" else "等待开始",
            " ".join(str(getattr(state, "scene_label", "—") or "—").split()),
        )

    def toggle_pause():
        nonlocal last_pause_click
        now = monotonic()
        # 停止不能被防抖挡住；只防止双击急停后立刻恢复。
        if state.manual_pause and now - last_pause_click < 0.25:
            return
        last_pause_click = now
        if not state.manual_pause or state.resume_requested is not None:
            state.emergency_pause("手动急停")
            apply_pause_ui_text()
        elif state.calibration_active or state.pending_calibration is not None:
            state.set_status("请先保存或取消正在进行的标定")
            apply_pause_ui_text()
        else:
            request = state.request_resume("按钮")
            if request is not None:
                resume_run(request)

    def resume_run(request, tries=4):
        nonlocal handled_resume
        if request is not state.resume_requested:
            return
        handled_resume = request
        if tries == 4:
            collapse_expanded_subpanels()
        try:
            active = window_service.activate_game()
        except Exception as exc:
            if not isinstance(exc, RuntimeError):
                logging.exception("Cannot activate game window")
            reason = str(exc) if isinstance(exc, RuntimeError) else "无法切回游戏，请 Alt+Tab 后按 F1 继续"
            state.finish_resume(request, reason, success=False)
            apply_pause_ui_text()
            return
        if not active and tries > 1:
            root.after(45, lambda: resume_run(request, tries - 1))
            return
        if active:
            msg = "使用新标定运行中" if state.calibration_updated else "继续运行"
            if state.finish_resume(request, msg, success=True) and request[0] == "F1":
                log(C.HK002, action="resume")
        else:
            state.finish_resume(request, "未能切回游戏；请 Alt+Tab 切到游戏后按 F1 继续", success=False)
        apply_pause_ui_text()

    def on_exit():
        nonlocal selector_win
        state.stop_requested = True
        if overlay.is_open():
            overlay.cancel()
        if all_overlay.is_open():
            all_overlay.close()
        if selector_win is not None and selector_win.winfo_exists():
            selector_win.destroy()
            selector_win = None
        if save_pos_after_id is not None:
            root.after_cancel(save_pos_after_id)
        persist_window_pos()
        # 先 quit 再 destroy，确保 mainloop 干净退出。
        root.quit()
        root.destroy()

    def on_restart():
        nonlocal restart_requested
        restart_requested = True
        on_exit()

    def close_selector_window(reset_phase=False):
        nonlocal selector_win, selector_vars
        if selector_win is not None and selector_win.winfo_exists():
            selector_win.destroy()
        selector_win = None
        selector_vars = {}
        if reset_phase:
            state.calibration_overlay_phase = "idle"
            state.calibration_overlay_selected_keys = []

    def close_preview():
        all_overlay.close()
        state.show_all_calibration_overlay = False
        close_selector_window(reset_phase=True)
        view.preview_button.configure(text="标定预览  ·  F12")

    def toggle_preview():
        view.calibration.hide_template_preview()
        if state.calibration_active or state.pending_calibration is not None:
            state.set_status("请先保存或取消当前标定，再打开预览")
            return
        if state.show_all_calibration_overlay:
            close_preview()
            state.set_status("标定预览已关闭")
            return
        state.emergency_pause("选择要预览的标定项", focus=False)
        state.calibration_overlay_phase = "await_selection"
        open_selector_window()

    def open_selector_window():
        nonlocal selector_win, selector_vars
        if selector_win is not None and selector_win.winfo_exists():
            selector_win.lift()
            selector_win.focus_force()
            return

        selector_vars = {}
        selected_now = set(getattr(state, "calibration_overlay_selected_keys", []))
        selector_win = tk.Toplevel(root)
        selector_win.title("选择要显示的标定项")
        selector_win.attributes("-topmost", True)
        selector_win.configure(bg=BG_CARD)
        selector_win.resizable(False, False)

        card = tk.Frame(selector_win, bg=BG_CARD, padx=14, pady=12)
        card.pack(fill="both", expand=True)
        label(card, "选择要预览的标定项", size=13, bold=True).pack(anchor="w")
        hint = label(card, "勾选后点「显示预览」，按 F12 关闭覆盖层。", fg=FG_MUTED)
        hint.pack(anchor="w", pady=(3, 5))

        for title, keys in CALIBRATION_GROUPS:
            label(card, title, size=9, bold=True, fg=FG_MUTED).pack(anchor="w", pady=(4, 1))
            section = tk.Frame(card, bg=BG_CARD)
            section.pack(fill="x")
            for col in range(3):
                section.columnconfigure(col, weight=1, uniform="preview")
            for index, key in enumerate(keys):
                var = selector_vars[key] = tk.BooleanVar(value=(key in selected_now))
                chk = ttk.Checkbutton(section, text=CALIBRATION_LABELS[key], variable=var,
                                      style="Dialog.TCheckbutton", cursor="hand2")
                row, col = divmod(index, 3)
                chk.grid(row=row, column=col, sticky="w")

        btn_row = tk.Frame(card, bg=BG_CARD)
        btn_row.pack(fill="x", pady=(8, 0))

        def on_confirm():
            selected = [k for k, _ in CALIBRATION_ITEMS if selector_vars.get(k) and bool(selector_vars[k].get())]
            if not selected:
                hint.configure(text="请至少勾选一个标定项。")
                return
            state.calibration_overlay_selected_keys = selected
            try:
                all_overlay.open()
            except Exception as exc:
                all_overlay.close()
                state.calibration_overlay_selected_keys = []
                if not isinstance(exc, RuntimeError):
                    logging.exception("Cannot open calibration preview")
                reason = str(exc) if isinstance(exc, RuntimeError) else "请检查游戏窗口并使用无边框全屏"
                hint.configure(text=f"无法预览：{reason}")
                return
            state.calibration_overlay_phase = "showing"
            state.show_all_calibration_overlay = True
            state.set_status("正在预览标定区域，再按 F12 关闭")
            close_selector_window(reset_phase=False)
            view.preview_button.configure(text="关闭预览  ·  F12")
            root.lift()
            log(C.HK005, action="show", n=len(selected))

        def on_cancel():
            close_selector_window(reset_phase=True)
            log(C.HK005, action="cancel")

        button(btn_row, "显示预览", on_confirm, "Primary.TButton").pack(side="right")
        button(btn_row, "取消", on_cancel).pack(side="right", padx=(0, 6))
        selector_win.protocol("WM_DELETE_WINDOW", on_cancel)
        selector_win.bind("<Escape>", lambda _event: on_cancel())
        selector_win.lift()
        selector_win.focus_force()

    def trigger_item(item_key):
        # 女/男条依赖敏感条的宽高与水平位置，必须先完成敏感进度条标定。
        done_map = config_store.data.get("calibration_done", {})
        if item_key in ("bar_female", "bar_male") and not done_map.get("sensitive_progress_bar", False):
            state.set_status("请先完成「敏感进度条」标定（女/男条将与其同宽同高并可上下平移）")
            log(C.CL001, reason="sensitive_required")
            return
        view.calibration.hide_template_preview()
        close_preview()
        state.emergency_pause(f"正在打开标定：{CALIBRATION_LABELS[item_key]}", focus=False)
        state.calibration_active = True
        state.pending_calibration = item_key
        apply_pause_ui_text()

    def refresh_like_force_state():
        # 仅在启用点赞功能时允许「结束后强制点赞」勾选。
        view.force_like.state(["!disabled"] if like_enabled_var.get() else ["disabled"])
        if not like_enabled_var.get():
            like_force_next_var.set(False)

    def on_like_enabled_toggle():
        enabled = bool(like_enabled_var.get())
        config_store.data["like_enabled"] = enabled
        if not enabled:
            config_store.data["like_force_next"] = False
            like_force_next_var.set(False)
        config_store.save()
        refresh_like_force_state()

    def on_like_force_next_toggle():
        # 关闭点赞功能时不允许设置强制点赞。
        if not like_enabled_var.get():
            like_force_next_var.set(False)
            return
        force_next = bool(like_force_next_var.get())
        config_store.data["like_force_next"] = force_next
        # 记录「下一次主模式再来一次成功后强制点赞」意图（与赞池检测二选一优先消费此项）。
        # 点赞计数清零延后到“实际执行点赞后”再做，确保时序与业务一致。
        config_store.save()

    def refresh_feature_option_states():
        """
        单高潮模式开启时，仅禁用“实验切换”开关，避免配置语义冲突。
        点赞开关仍可用；主模式为再来一次后赞池/强制点赞，单高潮为约 5 秒赞池轮询。
        """
        single_mode = bool(single_cum_mode_enabled_var.get())
        if single_mode:
            chk_experiment_switch.configure(state="disabled")
        else:
            chk_experiment_switch.configure(state="normal")
        chk_like_enabled.configure(state="normal")
        refresh_like_force_state()

    def on_experiment_switch_toggle():
        """
        实验切换总开关：
        - 仅负责记录用户意图；
        - 具体“缺标定禁止运行”的硬约束由“继续运行”与后台流程共同兜底。
        """
        enabled = bool(experiment_switch_enabled_var.get())
        config_store.data["experiment_switch_enabled"] = enabled
        config_store.save()
        if enabled:
            state.set_status("已启用实验切换（需先完成实验相关标定）")
        else:
            state.set_status("已关闭实验切换")

    def on_single_cum_mode_toggle():
        """
        单高潮模式开关：
        - 开启后仅保留“开始 -> 单高潮 -> 再来一次”流程；
        - 点赞由赞池轮询判定（蓝占比满则 give，与再来一次无关），无计次点赞；
        - 实验切换必须关闭，防止后台误进入其他逻辑。
        """
        enabled = bool(single_cum_mode_enabled_var.get())
        config_store.data["single_cum_mode_enabled"] = enabled
        if enabled:
            # 为保证“只跑三按钮流程”，仅关闭实验切换能力。
            config_store.data["experiment_switch_enabled"] = False
            experiment_switch_enabled_var.set(False)
            state.set_status("已启用单高潮模式（点赞仅赞池满时触发）")
        else:
            state.set_status("已关闭单高潮模式")
        config_store.save()
        refresh_feature_option_states()

    def on_overlay_dx_toggle():
        # 仅提供“用户可选”开关，便于后续接入 DX Hook/Overlay 实现。
        enabled = bool(overlay_dx_var.get())
        config_store.data["overlay_dx_hook_enabled"] = enabled
        config_store.save()
        apply_overlay_mode(force=True)
        if enabled:
            state.set_status("已启用无边框全屏兼容（需要保持置顶）")
        else:
            state.set_status("已切换常规悬浮模式")

    def on_auto_refill_stamina_toggle():
        """持久化「自动补充体力」开关（需完成体力显示与凝胶确认标定后才会生效）。"""
        enabled = bool(auto_refill_stamina_var.get())
        config_store.data["auto_refill_stamina_enabled"] = enabled
        config_store.save()
        if enabled:
            state.set_status("已开启自动补充体力（需标定：体力不足图标、独立补充按钮、凝胶确认）")
        else:
            state.set_status("已关闭自动补充体力")

    def on_update_channel_toggle():
        """持久化更新通道：Release 仅正式版；Beta 包含预发布 Release。"""
        config_store.data["update_channel"] = "beta" if update_beta_var.get() else "release"
        config_store.save()
        if update_beta_var.get():
            state.set_status("检查更新：已切换到 Beta 通道（含预发布）")
        else:
            state.set_status("检查更新：已切换到正式版通道（Release）")

    def set_update_activity(text):
        btn_check_update.configure(text=text)
        btn_check_update.state(["disabled"] if update_check_busy else ["!disabled"])

    def _start_download_and_apply(tag_name: str, repo: str):
        """
        后台下载 zipball 并解压到 .update_staging；确认后拉起 apply_update 子进程并退出主程序。
        子进程会等待当前 PID 结束后再覆盖文件，从而绕过「运行中无法覆盖自身脚本」的系统限制。
        """
        nonlocal update_check_busy
        if update_check_busy:
            return
        update_check_busy = True
        set_update_activity("下载中…")

        def dl_worker():
            inner, err = prepare_tag_source_folder(repo, tag_name, PROJECT_ROOT)

            def after_dl():
                nonlocal update_check_busy
                if err:
                    update_check_busy = False
                    set_update_activity("检查更新")
                    messagebox.showerror("自动更新", err, parent=root)
                    return
                msg = (
                    f"新版本 {tag_name} 已下载完成。\n\n"
                    "即将关闭本程序，由后台进程替换本地文件并重新启动。\n"
                    "不会覆盖：data/user_config.json、已存在的 assets/templates/custom_*.png。\n\n"
                    "是否继续？"
                )
                if not messagebox.askokcancel("确认更新", msg, parent=root):
                    update_check_busy = False
                    set_update_activity("检查更新")
                    return
                ok, reason = spawn_post_exit_apply(
                    source_inner=inner,
                    project_root=PROJECT_ROOT,
                    wait_pid=os.getpid(),
                )
                if not ok:
                    update_check_busy = False
                    set_update_activity("检查更新")
                    messagebox.showerror("自动更新", reason, parent=root)
                    return
                state.set_status("正在退出以应用更新…")
                root.after(200, on_exit)

            root.after(0, after_dl)

        threading.Thread(target=dl_worker, daemon=True).start()

    def _show_new_version_dialog(repo: str, cur_ver: str, cand: dict):
        """
        展示 GitHub Release 更新说明（创建 Release 时填写的正文），由用户自行选择是否下载安装或仅浏览器查看。
        """
        tag = str(cand.get("tag_name") or "").strip()
        if not tag:
            return

        top = tk.Toplevel(root)
        top.title("发现新版本")
        top.configure(bg=BG_CARD)
        top.attributes("-topmost", True)
        top.transient(root)
        top.grab_set()
        top.minsize(520, 360)

        ch_human = "Beta / 预发布" if cand.get("is_prerelease") else "正式版（Release）"
        if cand.get("from_manifest"):
            src_human = "版本清单（raw / version_manifest.json）"
        elif cand.get("from_release"):
            src_human = "GitHub Release"
        else:
            src_human = "仅 tag（未发 Release）"

        tk.Label(
            top,
            text="发现新版本",
            fg=FG_MAIN,
            bg=BG_CARD,
            font=("Microsoft YaHei UI", 12, "bold"),
        ).pack(anchor="w", padx=12, pady=(12, 4))

        head_lines = [
            f"远程版本：{tag}",
            f"当前本地：{cur_ver}  |  通道：{ch_human}  |  来源：{src_human}",
        ]
        rtitle = str(cand.get("release_title") or "").strip()
        if rtitle:
            head_lines.insert(1, f"发布标题：{rtitle}")
        if cand.get("skipped_releases_due_to_error"):
            head_lines.append(
                "提示：GitHub Releases 接口未访问成功（常见于未认证限流），已按 tag 判断版本；"
                "可设置环境变量 GITHUB_TOKEN 或 AUTOFDX_GITHUB_TOKEN 后重试以显示发行说明。"
            )
        tk.Label(
            top,
            text="\n".join(head_lines),
            fg=FG_MUTED,
            bg=BG_CARD,
            font=("Microsoft YaHei UI", 9),
            justify="left",
        ).pack(anchor="w", padx=12, pady=(0, 8))

        wrap = tk.Frame(top, bg=BG_CARD)
        wrap.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        tk.Label(wrap, text="更新说明", fg=FG_MUTED, bg=BG_CARD, font=("Microsoft YaHei UI", 9)).pack(anchor="w")

        notes = str(cand.get("notes") or "").strip()
        if not notes:
            if cand.get("from_release"):
                notes = "（本次 Release 未填写说明。你可在 GitHub 上编辑该 Release 补充后再检查更新。）"
            else:
                notes = (
                    "（当前远程仅有 tag、未创建 GitHub Release，故无发行正文。）\n"
                    "你可在发版时创建 Release 并撰写更新说明，下次检查更新将显示在此处。\n"
                    "仍可选择「立即更新」拉取该 tag 对应源码，或先在浏览器中查看仓库。"
                )

        txt = scrolledtext.ScrolledText(
            wrap,
            height=14,
            width=62,
            wrap="word",
            font=("Microsoft YaHei UI", 10),
            bg=BG_SUBCARD,
            fg=FG_MAIN,
            insertbackground=FG_MAIN,
            relief="flat",
            padx=8,
            pady=8,
        )
        txt.pack(fill="both", expand=True, pady=(4, 0))
        txt.insert("1.0", notes)
        txt.configure(state="disabled")

        btn_row = tk.Frame(top, bg=BG_CARD)
        btn_row.pack(fill="x", padx=12, pady=(0, 12))

        def close_top():
            try:
                top.grab_release()
            except tk.TclError:
                pass
            top.destroy()

        def do_install():
            close_top()
            _start_download_and_apply(tag, repo)

        def do_browser():
            url = str(cand.get("html_url") or "").strip()
            if not url:
                url = github_tree_url_for_tag(repo, tag)
            webbrowser.open(url)

        b_install = button(btn_row, "立即更新", do_install, "Primary.TButton")
        b_open = button(btn_row, "在浏览器中打开", do_browser)
        b_close = button(btn_row, "关闭", close_top)
        b_install.pack(side="left", padx=(0, 8))
        b_open.pack(side="left", padx=(0, 8))
        b_close.pack(side="right")

        top.protocol("WM_DELETE_WINDOW", close_top)
        top.bind("<Escape>", lambda _event: close_top())

    def on_check_update():
        """按当前通道查询 GitHub Release（含说明）或回退 tag；新版本以独立窗口展示说明并可选更新。"""
        nonlocal update_check_busy
        if update_check_busy:
            return
        repo = (UPDATE_CHECK_GITHUB_REPO or "").strip()
        if not repo:
            messagebox.showwarning(
                "检查更新",
                "未配置 UPDATE_CHECK_GITHUB_REPO（见 autofdx/config.py）。",
                parent=root,
            )
            return
        update_check_busy = True
        set_update_activity("检查中…")
        ch = config_store.data.get("update_channel", "release")

        def worker():
            cand, err = fetch_latest_update_candidate(repo, ch)

            def ui_done():
                nonlocal update_check_busy
                update_check_busy = False
                set_update_activity("检查更新")
                if err:
                    messagebox.showerror("检查更新", err, parent=root)
                    return
                cur = APP_VERSION
                tag = str(cand.get("tag_name") or "").strip()
                ch_label = "Beta" if ch == "beta" else "正式版"
                if not is_remote_newer(cur, tag):
                    src = "版本清单" if cand.get("from_manifest") else "GitHub API / tag"
                    hint = ""
                    if cand.get("from_manifest") and is_remote_newer(tag, cur):
                        hint = (
                            "\n\n提示：远程清单版本低于本地（多为 raw 缓存未刷新）。"
                            "请稍后再试「检查更新」，或确认仓库 main 上 version_manifest.json 已为最新。"
                        )
                    messagebox.showinfo(
                        "检查更新",
                        f"当前已是最新（{ch_label} 通道）。\n\n"
                        f"本地：{cur}\n远程：{tag}\n来源：{src}{hint}",
                        parent=root,
                    )
                    return
                _show_new_version_dialog(repo, cur, cand)

            root.after(0, ui_done)

        threading.Thread(target=worker, daemon=True).start()

    view = ControlPanel(
        root, pause=toggle_pause, exit_app=on_exit, restart_app=on_restart,
        toggle_pin=on_toggle_pin, select_page=toggle_page,
        trigger_item=trigger_item, force_like=on_like_force_next_toggle, force_like_var=like_force_next_var,
        preview=toggle_preview,
    )
    view.set_pin(is_pinned_topmost)
    for widget in view.drag_widgets:
        widget.bind("<ButtonPress-1>", on_title_press)
        widget.bind("<B1-Motion>", on_title_drag)
    view.grip_row.configure(cursor="size_ns")
    view.grip_row.bind("<ButtonPress-1>", on_resize_press)
    view.grip_row.bind("<B1-Motion>", lambda event: on_resize_drag(event, resize_width=False))
    view.grip.configure(cursor="size_nw_se")
    view.grip.bind("<ButtonPress-1>", on_resize_press)
    view.grip.bind("<B1-Motion>", on_resize_drag)

    settings = view.settings
    settings.section("自动化")
    settings.option(
        "单高潮模式", "仅执行开始、单高潮和再来一次；与实验切换互斥。",
        single_cum_mode_enabled_var, on_single_cum_mode_toggle,
    )
    chk_experiment_switch = settings.option(
        "实验切换", "需先标定实验卡片、身体部位和恢复体力按钮。",
        experiment_switch_enabled_var, on_experiment_switch_toggle,
    )
    settings.option(
        "自动补充体力", "需要体力不足图标、独立补充按钮和使用凝胶确认三项标定。",
        auto_refill_stamina_var, on_auto_refill_stamina_toggle,
    )
    chk_like_enabled = settings.option(
        "启用点赞", "主流程可用 F3 安排一次点赞；单高潮模式按赞池检测。",
        like_enabled_var, on_like_enabled_toggle,
    )
    settings.section("悬浮窗")
    settings.option(
        "无边框全屏兼容", "游戏内请选无边框全屏。此开关维持悬浮窗置顶，不覆盖真独占全屏。",
        overlay_dx_var, on_overlay_dx_toggle,
    )
    settings.section("应用更新")
    settings.option(
        "Beta 更新通道", "开启后包含预发布版本；关闭时仅检查正式版。",
        update_beta_var, on_update_channel_toggle,
    )
    btn_check_update = settings.add_updates(on_check_update)
    refresh_feature_option_states()

    def collapse_expanded_subpanels():
        """
        继续运行或 F1 恢复后调用：收起「自定义标定」「设置」子区域，
        关闭 F12 标定项选择窗与全屏标定叠加层，避免展开的 UI 遮挡游戏区域、影响模板匹配。
        """
        show_page(None)
        view.close_details()
        close_preview()

    apply_pause_ui_text()
    root.update_idletasks()
    min_win_w = min(screen_w, max(min_win_w, view.minimum_width()))
    win_w = max(min_win_w, win_w)
    win_h_collapsed = min(screen_h, max(min_height(), win_h_collapsed))
    show_page(None, position=(win_x, win_y))
    root.bind("<Configure>", on_root_configure, add="+")
    root.bind("<Escape>", on_escape)
    root.protocol("WM_DELETE_WINDOW", on_exit)
    root.deiconify()
    root.update_idletasks()
    if not show_in_taskbar(root):
        logging.warning("Could not register the floating console with the Windows taskbar")
    root.lift()
    apply_overlay_mode(force=True)

    def try_focus_console(attempts=4):
        if not state.manual_pause or state.resume_requested is not None or state.calibration_active:
            return
        if focus_console(root, view.title):
            return
        if attempts > 1:
            root.after(45, lambda: try_focus_console(attempts - 1))
        else:
            state.set_status("输入已急停；无法自动接管光标，请 Alt+Tab 切到悬浮窗")
            apply_pause_ui_text()

    def service_controls():
        root.after(30, service_controls)
        if state.focus_console_requested:
            state.focus_console_requested = False
            try_focus_console()
        if state.resume_requested is not None and state.resume_requested is not handled_resume:
            resume_run(state.resume_requested)
        if state.preview_requested.is_set():
            state.preview_requested.clear()
            toggle_preview()
        if state.pending_calibration is not None:
            key = state.pending_calibration
            state.pending_calibration = None
            try:
                overlay.open_for_item(key, CALIBRATION_LABELS[key])
            except Exception as exc:
                if overlay.is_open():
                    overlay.cancel()
                state.calibration_active = False
                reason = str(exc) if isinstance(exc, RuntimeError) else "请检查游戏窗口及标定配置"
                if not isinstance(exc, RuntimeError):
                    logging.exception("Cannot open calibration item %s", key)
                state.set_status(f"无法打开标定：{reason}")
                apply_pause_ui_text()
                messagebox.showwarning("无法打开标定", reason, parent=root)
        apply_pause_ui_text()

    def refresh():
        apply_pause_ui_text()
        # 不再周期性强制置顶，避免和游戏窗口抢焦点。
        # 悬浮状态仅在按钮切换时生效。
        # 与后台流程保持一致：若强制点赞已被消费，UI 勾选随之回收。
        cfg_force = bool(config_store.data.get("like_force_next", False))
        if like_force_next_var.get() != cfg_force:
            like_force_next_var.set(cfg_force)
        cfg_enabled = bool(config_store.data.get("like_enabled", True))
        if like_enabled_var.get() != cfg_enabled:
            like_enabled_var.set(cfg_enabled)
        cfg_experiment_switch = bool(config_store.data.get("experiment_switch_enabled", False))
        if experiment_switch_enabled_var.get() != cfg_experiment_switch:
            experiment_switch_enabled_var.set(cfg_experiment_switch)
        cfg_single_cum_mode = bool(config_store.data.get("single_cum_mode_enabled", False))
        if single_cum_mode_enabled_var.get() != cfg_single_cum_mode:
            single_cum_mode_enabled_var.set(cfg_single_cum_mode)
        cfg_overlay_dx = bool(config_store.data.get("overlay_dx_hook_enabled", False))
        if overlay_dx_var.get() != cfg_overlay_dx:
            overlay_dx_var.set(cfg_overlay_dx)
            apply_overlay_mode(force=True)
        cfg_auto_refill = bool(config_store.data.get("auto_refill_stamina_enabled", False))
        if auto_refill_stamina_var.get() != cfg_auto_refill:
            auto_refill_stamina_var.set(cfg_auto_refill)
        refresh_feature_option_states()
        config = config_store.data
        template_paths = _calibration_template_paths(layout, config, window_service) if view.page == "calibration" else None
        view.calibration.refresh(config.get("calibration_done", {}), template_paths)
        if all_overlay.is_open():
            try:
                all_overlay.redraw()
            except Exception:
                logging.exception("Cannot refresh calibration preview")
                close_preview()
                state.set_status("预览已关闭：无法读取游戏窗口")
        apply_overlay_mode()
        root.after(250, refresh)

    refresh()
    root.after(30, service_controls)
    root.mainloop()
    return restart_requested
