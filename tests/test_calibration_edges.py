import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from autofdx.calibration_edges import (
    find_bar_bounds, find_button_outline, find_charge_ring, find_grid_bounds, find_group_bounds,
)
from autofdx.config import CALIBRATION_ITEMS, EXPERIMENT_RESET_TEMPLATE, build_default_config
from autofdx.layout_adapt import PROFILE_WIDTH
from autofdx.state import RuntimeState
from autofdx.ui import AllCalibrationOverlay, CalibrationOverlay
from autofdx.vision_service import VisionService, load_template_pixels


def _play_button_with_glow():
    vertices = np.array([(71, 25), (112, 49), (112, 92), (71, 116), (30, 92), (30, 49)])
    outside = np.full((138, 148), 255, dtype=np.uint8)
    cv2.fillConvexPoly(outside, vertices, 0)
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    glow = np.exp(-0.5 * (distance / 10) ** 2) * (outside == 255)
    image = (np.array((46, 42, 38)) + glow[:, :, None] * np.array((180, 73, 28))).astype(np.uint8)
    cv2.fillConvexPoly(image, vertices, (173, 171, 166), cv2.LINE_AA)
    cv2.fillConvexPoly(image, np.array([(57, 51), (57, 90), (90, 71)]), (36, 37, 39), cv2.LINE_AA)
    cv2.rectangle(image, (108, 116), (142, 137), (183, 183, 181), -1)
    cv2.putText(image, "J", (118, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
    return image


def _charge_ring(*, fill=0, full_rim=True):
    image = np.full((136, 146, 3), (29, 28, 26), dtype=np.uint8)
    cy, cx = 65, 73
    yy, xx = np.ogrid[:136, :146]
    r = np.hypot(xx - cx, yy - cy)
    angle = (np.arctan2(xx - cx, cy - yy) + 2 * np.pi) % (2 * np.pi)
    image[r < 44] = (35, 33, 29)
    band = (r >= 30) & (r < 44)
    image[band] = (51, 47, 43)
    image[band & (angle < 2 * np.pi * fill)] = (146, 105, 78)
    rim = (r >= 44) & (r < 49)
    if not full_rim:
        rim &= angle < np.pi * 0.6
    image[rim] = (152, 150, 146)
    heart = np.array([(54, 60), (60, 53), (68, 53), (73, 56), (80, 53),
                      (87, 55), (92, 63), (87, 73), (73, 86), (60, 74)])
    cv2.fillConvexPoly(image, heart, (37, 31, 151), cv2.LINE_AA)
    return image


class EdgeDetectionTests(unittest.TestCase):
    def test_thin_game_progress_track_is_independent_of_fill_and_markers(self):
        # 模拟截图里的暗面板、325×9 灰槽和三角刻度。刻度允许碰到槽边的一小段。
        rng = np.random.default_rng(42)
        expected = (21, 21, 346, 30)
        for fill, color in ((0, (120, 85, 12)), (97, (120, 85, 12)), (294, (32, 45, 154)), (325, (32, 45, 154))):
            with self.subTest(fill=fill):
                image = np.full((62, 370, 3), (27, 24, 20), dtype=np.uint8)
                image[21:30, 21:346] = (67, 64, 60)
                image[21:30, 21:21 + fill] = color
                cv2.fillConvexPoly(image, np.array([(179, 15), (188, 15), (184, 23)]), (150, 146, 142))
                cv2.fillConvexPoly(image, np.array([(179, 35), (188, 35), (184, 28)]), (150, 146, 142))
                image[44:53, 21:346] = (64, 61, 58)  # 临近的另一条灰槽。
                noise = rng.integers(-2, 3, size=image.shape, dtype=np.int16)
                image = (image + noise).astype(np.uint8)
                self.assertEqual(find_bar_bounds(image, preferred_y=25), expected)
                self.assertEqual(find_bar_bounds(image, preferred_y=48), (21, 44, 346, 53))
                for scale in (0.5, 1.5):
                    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    bounds = find_bar_bounds(resized, preferred_y=25 * scale)
                    self.assertIsNotNone(bounds)
                    for actual, value in zip(bounds, expected):
                        self.assertLessEqual(abs(actual - value * scale), 1.0)

    def test_no_bar_guess_when_neighboring_slots_are_equally_close_or_clipped(self):
        image = np.full((48, 350, 3), 24, dtype=np.uint8)
        image[10:18, 12:338] = 62
        image[30:38, 12:338] = 62
        self.assertIsNone(find_bar_bounds(image, preferred_y=24))
        self.assertIsNone(find_bar_bounds(image[:, 16:342], preferred_y=14))

    def test_find_full_track_not_just_filled_part(self):
        image = np.full((28, 180, 3), 25, dtype=np.uint8)
        cv2.rectangle(image, (14, 9), (164, 17), (160, 160, 160), 1)
        image[10:17, 15:115] = (195, 115, 25)
        bounds = find_bar_bounds(image)
        self.assertIsNotNone(bounds)
        for value, expected in zip(bounds, (14, 9, 165, 18)):
            self.assertLessEqual(abs(value - expected), 2)
        image[:] = 25
        image[9:18, 14:83] = (195, 115, 25)
        self.assertIsNone(find_bar_bounds(image))

    def test_find_charge_ring_excludes_decorative_rim_with_or_without_blue(self):
        for fill in (0, 0.2, 1):
            image = _charge_ring(fill=fill)
            for scale in (0.5, 1, 1.5):
                with self.subTest(fill=fill, scale=scale):
                    ring = find_charge_ring(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
                    self.assertIsNotNone(ring)
                    for actual, expected in zip(ring.bounds, (30, 22, 117, 109)):
                        self.assertLessEqual(abs(actual - expected * scale), 3)
                    self.assertAlmostEqual(ring.width_ratio, 0.16, delta=0.035)
        self.assertIsNone(find_charge_ring(_charge_ring(full_rim=False)))
        self.assertIsNone(find_charge_ring(_charge_ring()[:, 40:]))

    @staticmethod
    def _grid(rows, cols):
        image = np.full((20 + rows * 24, 20 + cols * 32, 3), 25, dtype=np.uint8)
        for row in range(rows):
            for col in range(cols):
                x, y = 16 + 32 * col, 14 + 24 * row
                cv2.rectangle(image, (x, y), (x + 19, y + 14), (180, 172, 168), 2)
        return image

    def test_grid_refinement_requires_all_controls_and_uses_centers(self):
        for rows, cols, expected in ((3, 4, (26, 22, 122, 70)), (1, 7, (26, 13, 218, 29))):
            with self.subTest(rows=rows, cols=cols):
                image = self._grid(rows, cols)
                bounds = find_grid_bounds(image, rows, cols)
                self.assertIsNotNone(bounds)
                self.assertTrue(all(abs(a - b) <= 2 for a, b in zip(bounds, expected)), bounds)
                image[10:32, 12:39] = 25
                self.assertIsNone(find_grid_bounds(image, rows, cols))

    def test_group_refine_keeps_all_labels(self):
        image = np.full((42, 220, 3), 25, dtype=np.uint8)
        cv2.putText(image, "VIDEO     AUDIO     GAME", (23, 26), cv2.FONT_HERSHEY_SIMPLEX, .48, (200, 200, 200), 1)
        left, top, right, bottom = find_group_bounds(image)
        self.assertTrue(16 <= left < 27 and 10 <= top <= 20)
        self.assertTrue(167 <= right <= 172 and 25 <= bottom <= 32)

    def test_hexagonal_button_uses_outer_border_instead_of_label(self):
        image = np.full((90, 130, 3), 35, dtype=np.uint8)
        vertices = np.array([(35, 18), (95, 18), (112, 45), (95, 71), (35, 71), (18, 45)])
        cv2.polylines(image, [vertices], True, (80, 175, 210), 2)
        cv2.putText(image, "OK", (47, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        for hexagonal in (False, True):
            with self.subTest(hexagonal=hexagonal):
                result = find_button_outline(image, hexagonal=hexagonal)
                x1, y1, x2, y2 = result.bounds
                if hexagonal:
                    self.assertEqual(result.vertices.shape, (6, 2))
                else:
                    self.assertIsNone(result.vertices)
                self.assertTrue(12 <= x1 <= 17 and 12 <= y1 <= 17)
                self.assertTrue(114 <= x2 <= 120 and 73 <= y2 <= 79)

    def test_hexagonal_body_excludes_glow_and_does_not_follow_shortcut_key(self):
        image = _play_button_with_glow()
        for scale in (0.5, 0.75, 1, 1.5):
            with self.subTest(scale=scale):
                resized = cv2.resize(image, None, fx=scale, fy=scale)
                outline = find_button_outline(resized, hexagonal=True)
                self.assertIsNotNone(outline)
                # 四个方向都应贴到真实按钮本体，而不是半径约十像素的光晕。
                for actual, expected in zip(outline.bounds, (30, 25, 113, 117)):
                    self.assertLessEqual(abs(actual - expected * scale), 4)

    def test_hexagonal_mode_rejects_clipped_body_and_two_neighboring_hexagons(self):
        image = _play_button_with_glow()
        self.assertIsNone(find_button_outline(image[36:105, 37:105], hexagonal=True))
        neighbors = np.full((112, 204, 3), 30, dtype=np.uint8)
        hexagon = np.array([(52, 16), (87, 36), (87, 76), (52, 96), (17, 76), (17, 36)])
        cv2.fillConvexPoly(neighbors, hexagon, (170, 170, 170))
        cv2.fillConvexPoly(neighbors, hexagon + (100, 0), (170, 170, 170))
        self.assertIsNone(find_button_outline(neighbors, hexagonal=True))

    def test_color_boundary_is_detected_even_if_gray_values_match(self):
        image = np.full((48, 86, 3), (0, 75, 0), dtype=np.uint8)
        image[10:37, 13:73] = (0, 0, 147)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.assertEqual(int(gray.max()), int(gray.min()))
        x1, y1, x2, y2 = find_button_outline(image).bounds
        self.assertTrue(9 <= x1 <= 13 and 6 <= y1 <= 10)
        self.assertTrue(73 <= x2 <= 77 and 37 <= y2 <= 41)

    def test_no_guess_for_blank_open_clipped_or_ambiguous_contours(self):
        blank = np.zeros((65, 130, 3), dtype=np.uint8)
        open_edge = blank.copy()
        cv2.polylines(open_edge, [np.array([(24, 50), (24, 15), (103, 15), (103, 50)])],
                      False, (200, 200, 200), 2)
        clipped = blank.copy()
        clipped[12:53, :80] = 170
        neighbors = blank.copy()
        neighbors[12:53, 12:57] = 170
        neighbors[12:53, 73:118] = 170
        for name, image in (
            ("blank", blank), ("open", open_edge), ("clipped", clipped), ("neighbors", neighbors),
            ("tiny", blank[:6, :8]),
        ):
            with self.subTest(case=name):
                self.assertIsNone(find_button_outline(image))


class CalibrationOverlayEdgeTests(unittest.TestCase):
    def setUp(self):
        self.config = build_default_config()
        self.store = SimpleNamespace(data=self.config, save=Mock())
        self.overlay = CalibrationOverlay(Mock(), self.store, RuntimeState(), Mock(), layout=Mock())
        self.overlay.win = Mock()
        self.overlay.redraw = Mock()
        self.overlay._refine_tip = Mock()
        self.overlay.item_key = "special_action_button"
        self.overlay.item_label = "按钮"
        self.overlay.game_width, self.overlay.game_height = PROFILE_WIDTH // 2, 720
        self.coarse = [30, 40, 130, 100]
        self.overlay.rect = self.coarse.copy()
        self.frame = np.zeros((720, PROFILE_WIDTH // 2, 3), dtype=np.uint8)
        self.frame[52:88, 49:109] = (50, 180, 125)
        self.grab = Mock(return_value=self.frame)
        patches = (
            patch("autofdx.ui.shared_capture", return_value=SimpleNamespace(grab_bgr=self.grab)),
            patch("autofdx.ui.sleep"),
            patch("autofdx.ui.cv2.imwrite", return_value=True),
            patch("autofdx.ui.save_layout_profile_from_config"),
        )
        for patcher in patches:
            self.addCleanup(patcher.stop)
        self.capture, _, self.write, self.save_profile = (patcher.start() for patcher in patches)

    def normalized(self, rect):
        return [v / dim for v, dim in zip(rect, (self.overlay.game_width, self.overlay.game_height) * 2)]

    def test_player_list_tab_touching_window_edge_refines_and_saves_from_preview(self):
        overlay = self.overlay
        overlay.item_key = "player_list_tab"
        overlay.rect = [0, 40, 29, 160]
        self.frame[:, :26] = 170
        for i, text in enumerate("LIST"):
            cv2.putText(self.frame, text, (6, 65 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (25, 25, 25), 2)
        overlay.refine_edges()
        x1, y1, x2, y2 = overlay.rect
        self.assertTrue(0 < x1 < 6 and 40 < y1 and y2 < 160)
        self.write.assert_not_called()
        overlay.save()

        self.grab.assert_called_once()
        self.assertEqual(self.config["template_regions"]["player_list_tab"], self.normalized(overlay.rect))
        png = self.write.call_args.args[1]
        expected = cv2.resize(self.frame[y1:y2, x1:x2], (png.shape[1], png.shape[0]))
        np.testing.assert_array_equal(png, expected)

    def test_player_list_marker_saves_color_when_background_has_same_gray_value(self):
        overlay = self.overlay
        overlay.item_key = "player_list_closed"
        green = (90, 200, 40)
        luma = int(cv2.cvtColor(np.array([[green]], dtype=np.uint8), cv2.COLOR_BGR2GRAY)[0, 0])
        self.frame[:] = luma
        cv2.fillPoly(self.frame, [np.array([(56, 61), (61, 56), (67, 58), (73, 56), (78, 61),
                                           (78, 66), (67, 77), (56, 66)])], green)
        overlay.refine_edges()
        self.assertIsNotNone(overlay._refinement)
        self.assertLess(overlay.rect[2], 90)
        overlay.save()
        self.grab.assert_called_once()
        self.assertTrue(self.config["calibration_done"]["player_list_closed"])
        self.write.assert_called_once()

    def test_player_list_marker_cannot_replace_template_with_empty_frame(self):
        overlay = self.overlay
        overlay.item_key = "player_list_open"
        before = deepcopy(self.config)
        overlay.save()
        self.assertEqual(self.config, before)
        self.write.assert_not_called()
        self.store.save.assert_not_called()

    def test_preview_then_save_uses_same_frame_rect_and_reset_center(self):
        item = self.overlay.item_key = EXPERIMENT_RESET_TEMPLATE
        win = self.overlay.win
        before = deepcopy(self.config)
        self.overlay.refine_edges()
        rect = self.overlay.rect[:]
        x1, y1, x2, y2 = rect
        self.assertLess(x2 - x1, 100)
        self.assertLess(y2 - y1, 60)
        self.assertEqual(self.config, before)
        self.write.assert_not_called()
        self.store.save.assert_not_called()
        win.withdraw.assert_called_once()
        win.deiconify.assert_called_once()

        self.overlay.save()
        self.grab.assert_called_once()
        norm = self.normalized(rect)
        self.assertEqual(self.config["calibration_rects"][item], norm)
        self.assertEqual(self.config["template_regions"][item], norm)
        self.assertEqual(self.config["experiment_reset_points"], [[(norm[0] + norm[2]) / 2, (norm[1] + norm[3]) / 2]])
        expected = cv2.resize(self.frame[y1:y2, x1:x2], (2 * (x2 - x1), 2 * (y2 - y1)))
        np.testing.assert_array_equal(self.write.call_args.args[1], expected)
        self.store.save.assert_called_once()
        self.save_profile.assert_called_once()

    def test_start_and_finish_open_own_box_and_refine_without_changing_other(self):
        overlay = self.overlay
        x1, y1, x2, y2 = self.coarse
        self.frame[y1:y2, x1:x2] = cv2.resize(_play_button_with_glow(), (x2 - x1, y2 - y1))
        width, height = overlay.game_width, overlay.game_height
        overlay.window_service.get_visible_game_region.return_value = (0, 0, width, height)
        initial = [0, 0, 20, 20]
        overlay.layout.rect.return_value = self.normalized(initial)
        frame_widget = Mock()
        frame_widget.winfo_width.return_value = 120
        frame_widget.winfo_height.return_value = 60
        with (
            patch.multiple("autofdx.ui.tk", Toplevel=Mock(), Frame=Mock(return_value=frame_widget), Canvas=Mock()),
            patch("autofdx.ui.label"),
            patch("autofdx.ui.button"),
        ):
            for item, other, already_done in (("start", "finish", False), ("finish", "start", True)):
                with self.subTest(item=item, already_done=already_done):
                    other_norm = self.normalized([220, 120, 340, 270])
                    self.config["calibration_done"].update({item: already_done, other: True})
                    self.config["calibration_rects"][other] = other_norm
                    self.config["template_regions"][other] = other_norm
                    self.config["custom_templates"][other] = "untouched.png"
                    overlay.open_for_item(item, item)
                    overlay.layout.rect.assert_called_with(item, width, height)
                    self.assertEqual(overlay.rect, initial)

                    overlay.on_left_down(SimpleNamespace(x=30, y=40))
                    overlay.on_left_up(SimpleNamespace(x=130, y=100))
                    self.assertEqual(overlay.rect, self.coarse)
                    overlay.refine_edges()
                    self.assertNotEqual(overlay.rect, self.coarse)
                    current_norm = self.normalized(overlay.rect)
                    overlay.save()

                    self.assertEqual(self.config["calibration_rects"][item], current_norm)
                    self.assertEqual(self.config["template_regions"][item], current_norm)
                    self.assertEqual(self.config["calibration_rects"][other], other_norm)
                    self.assertEqual(self.config["template_regions"][other], other_norm)
                    self.assertEqual(self.config["custom_templates"][other], "untouched.png")
                    self.assertTrue(self.write.call_args.args[0].endswith(f"custom_{item}.png"))
                    self.save_profile.assert_called_with(self.config, width, height, item_key=item)

    def test_climax_variants_refine_the_hexagon_instead_of_the_shortcut(self):
        x1, y1, x2, y2 = self.coarse
        image = cv2.resize(_play_button_with_glow(), (x2 - x1, y2 - y1))
        self.frame[y1:y2, x1:x2] = image
        expected = find_button_outline(image, hexagonal=True)
        self.assertIsNotNone(expected)
        for item in ("cum2", "cum_single"):
            with self.subTest(item=item):
                self.overlay.item_key = item
                self.overlay.refine_edges()
                self.assertEqual(self.overlay.rect, [v + n for v, n in zip(expected.bounds, (x1, y1, x1, y1))])
                self.overlay.refine_edges()
                self.assertEqual(self.overlay.rect, self.coarse)

    def test_scroll_region_saves_hexagon_geometry_without_a_template(self):
        overlay = self.overlay
        overlay.item_key = "scroll_area"
        x1, y1, x2, y2 = self.coarse
        roi = self.frame[y1:y2, x1:x2]
        roi[:] = 25
        # 调速不做模板匹配，即使轮廓内是一块纯色也应该能标定。
        hexagon = np.array([(28, 12), (72, 12), (85, 30), (72, 48), (28, 48), (15, 30)])
        cv2.fillConvexPoly(roi, hexagon, (180, 180, 180))
        overlay.refine_edges()
        selection = overlay._refinement
        self.assertIsNotNone(selection)
        self.assertEqual(selection.vertices.shape, (6, 2))
        self.assertIsNone(selection.crop)
        overlay.save()

        self.grab.assert_called_once()
        self.write.assert_not_called()
        norm = self.normalized(selection.bounds)
        self.assertEqual(self.config["calibration_rects"]["scroll_area"], norm)
        self.assertEqual(self.config["scroll_region"], norm)
        outline = self.config["scroll_region_outline"]
        width, height = overlay.game_width, overlay.game_height
        overlay.state.calibration_overlay_selected_keys = ["scroll_area"]
        overlay.window_service.get_visible_game_region.return_value = (0, 0, width, height)
        overlay.layout.rect.return_value = norm
        overlay.layout.scroll_region_outline.return_value = outline
        preview = AllCalibrationOverlay(Mock(), self.store, overlay.state, overlay.window_service, layout=overlay.layout)
        preview.win = Mock()
        preview.canvas = Mock()
        preview.redraw()
        preview.canvas.create_polygon.assert_called_once()
        preview.canvas.create_rectangle.assert_not_called()

        # 手动保存新框清除旧轮廓，且不需要截图。
        overlay.win = Mock()
        overlay.rect = self.coarse.copy()
        overlay.save()
        self.assertNotIn("scroll_region_outline", self.config)
        self.assertEqual(self.config["scroll_region"], self.normalized(self.coarse))
        self.grab.assert_called_once()

    def test_hexagon_preview_and_saved_alpha_ignore_background_in_runtime_match(self):
        overlay = self.overlay
        overlay.item_key = "start"
        overlay.canvas = Mock()
        roi = _play_button_with_glow()
        h, w = roi.shape[:2]
        overlay.rect = [20, 40, 20 + w, 40 + h]
        self.frame[40:40 + h, 20:20 + w] = roi
        overlay.refine_edges()
        selection = overlay._refinement
        self.assertIsNotNone(selection)
        x1, y1, x2, y2 = selection.bounds
        with patch.object(overlay, "_draw_label_outside"):
            CalibrationOverlay.redraw(overlay)
        polygon = (selection.vertices + (x1, y1)).ravel().tolist()
        overlay.canvas.create_polygon.assert_called_once_with(*polygon, fill="", outline="#00ff88", width=3)
        overlay.save()
        png = self.write.call_args.args[1]
        self.assertEqual(png.shape, (2 * (y2 - y1), 2 * (x2 - x1), 4))
        alpha = png[:, :, 3]
        self.assertTrue(np.all(alpha[(0, 0, -1, -1), (0, -1, 0, -1)] == 0))
        self.assertEqual(alpha[png.shape[0] // 2, png.shape[1] // 2], 255)
        self.assertTrue(np.all(png[alpha == 0] == 0))

        # 换掉整幅场景背景，包含原模板外接矩形的四角，但不要改动按钮本体。
        rng = np.random.default_rng(42)
        bg = rng.integers(0, 256, (200, 200), dtype=np.uint8)
        expected = (70 + (x2 - x1) // 2, 55 + (y2 - y1) // 2)
        gray = cv2.cvtColor(selection.crop, cv2.COLOR_BGR2GRAY)
        inside = selection.mask == 255
        bg[55:55 + gray.shape[0], 70:70 + gray.shape[1]][inside] = gray[inside]
        region = (0, 0, 200, 200)
        frame = (None, bg, region)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "button.png"
            path.write_bytes(cv2.imencode(".png", png)[1].tobytes())
            preview = AllCalibrationOverlay(Mock(), self.store, overlay.state, Mock(), layout=overlay.layout)
            preview.canvas = Mock()
            overlay.layout.template_path.return_value = str(path)
            self.assertTrue(preview._draw_mask_outline("start", selection.bounds, 1280, 720, "#22c55e"))
            preview.canvas.create_polygon.assert_called_once()

            vision = VisionService.__new__(VisionService)
            vision.config_store = self.store
            vision.runtime_state = overlay.state
            vision._template_cache = {}
            vision._ordered_scales = lambda: (0.5,)
            vision.window_service = Mock(get_window_region=lambda: region)
            vision.layout = overlay.layout
            vision.layout.template_region.return_value = None
            vision.layout.search_margin.return_value = 30
            visual_template, mask = load_template_pixels(path)
            self.assertEqual(vision.match("start", 0.95, [0.35, 0.25, 0.85, 0.8], frame=frame), expected)
            self.config["template_regions"].pop("start")
            self.assertEqual(vision.match("start", 0.95, frame=frame), expected)
            self.assertIsNone(vision._match_with_template(bg, visual_template, 0.95)[0])
            self.assertIsNone(vision._match_with_template(np.full_like(bg, 200), visual_template, 0.95, mask=mask)[0])
            legacy = Path(tmp) / "legacy.png"
            legacy.write_bytes(cv2.imencode(".png", png[:, :, :3])[1].tobytes())
            self.assertIsNone(vision._load_template_cached(legacy)[1])

    def test_undo_and_manual_reselection_use_a_fresh_capture(self):
        self.overlay.refine_edges()
        self.overlay.refine_edges()
        self.assertEqual(self.overlay.rect, self.coarse)
        self.overlay.refine_edges()
        self.overlay.on_left_down(SimpleNamespace(x=100, y=84), reselect=True)
        self.overlay.on_left_up(SimpleNamespace(x=8, y=23))
        self.assertEqual(self.overlay.rect, [8, 23, 100, 84])
        self.grab.return_value = np.full_like(self.frame, 125)
        self.overlay.save()
        self.assertEqual(self.grab.call_count, 3)
        self.assertTrue(np.all(self.write.call_args.args[1] == 125))

    def test_no_valid_edges_leave_original_box_and_manual_save_available(self):
        self.grab.return_value = np.zeros_like(self.frame)
        self.overlay.refine_edges()
        self.assertEqual(self.overlay.rect, self.coarse)
        self.overlay._refine_tip.configure.assert_called_once()
        self.overlay.save()
        self.assertEqual(self.grab.call_count, 2)
        item = self.overlay.item_key
        self.assertEqual(self.config["calibration_rects"][item], self.normalized(self.coarse))
        self.assertEqual(self.write.call_args.args[1].shape, (120, 200, 3))

    def test_refined_button_template_matches_at_calibration_resolution(self):
        self.overlay.refine_edges()
        x1, y1, x2, y2 = self.overlay.rect
        self.overlay.save()
        template = cv2.cvtColor(self.write.call_args.args[1], cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        vision = VisionService.__new__(VisionService)
        vision._ordered_scales = lambda: (0.5,)
        vision.window_service = Mock(get_window_region=lambda: (0, 0, self.overlay.game_width, self.overlay.game_height))
        center, _score = vision._match_with_template(gray, template, 0.95)
        self.assertEqual(center, ((x1 + x2) // 2, (y1 + y2) // 2))
        self.assertLess(x2 - x1, self.coarse[2] - self.coarse[0])

    def test_detectable_color_border_without_gray_contrast_is_not_saved_as_preview(self):
        self.frame[:, :] = (0, 75, 0)
        self.frame[52:88, 49:109] = (0, 0, 147)
        self.overlay.refine_edges()
        self.assertEqual(self.overlay.rect, self.coarse)
        self.overlay._refine_tip.configure.assert_called_once_with(text="精修区域的灰度对比不足，原框未改")

    def test_cancel_does_not_save_preview(self):
        before = deepcopy(self.config)
        self.overlay.refine_edges()
        self.overlay.cancel()
        self.assertEqual(self.config, before)
        self.assertIsNone(self.overlay._refinement)
        self.write.assert_not_called()
        self.store.save.assert_not_called()

    def test_capture_and_write_failures_leave_previous_calibration_intact(self):
        before = deepcopy(self.config)
        win = self.overlay.win
        self.grab.side_effect = OSError("截图失败")
        with self.assertLogs("autofdx.ui", level="ERROR"):
            self.overlay.refine_edges()
            self.overlay.save()
        self.assertEqual(win.deiconify.call_count, 2)
        self.grab.side_effect = None
        self.overlay.refine_edges()
        self.write.return_value = False
        self.overlay.save()
        self.assertEqual(self.config, before)
        self.assertIs(self.overlay.win, win)
        self.store.save.assert_not_called()
        self.write.return_value = True
        self.overlay.save()
        self.assertEqual(self.grab.call_count, 3)
        self.store.save.assert_called_once()

    def test_every_calibration_item_has_a_refinement_path(self):
        for key, _ in CALIBRATION_ITEMS:
            with self.subTest(key=key):
                self.overlay.item_key = key
                self.assertTrue(self.overlay._can_refine_edges())

    def test_point_refinement_preserves_column_lock_and_has_undo(self):
        overlay = self.overlay
        overlay.item_key = "like2"
        overlay._like_x_lock = 64
        self.frame[:] = 25
        cv2.rectangle(self.frame, (53, 56), (82, 79), (180, 180, 180), -1)
        overlay.point = [64, 59]
        overlay.clamp()
        overlay.refine_edges()
        px, py = overlay.point
        self.assertEqual(px, 64)
        self.assertLessEqual(abs(py - 68), 1)
        self.store.save.assert_not_called()
        overlay.refine_edges()
        self.assertEqual(overlay.point, [64, 59])
        overlay.refine_edges()
        overlay.save()
        nx, ny = 64 / overlay.game_width, py / overlay.game_height
        self.assertEqual(self.config["calibration_rects"]["like2"], [nx, ny, nx, ny])
        self.write.assert_not_called()

    def test_scroll_point_on_blank_has_no_snap_and_retains_distance(self):
        overlay = self.overlay
        overlay.item_key = "pull_new_experiment_scroll"
        overlay.scroll_distance_var = Mock(get=lambda: "8.5")
        overlay.point = [410, 360]
        overlay.clamp()
        overlay.refine_edges()
        self.assertEqual(overlay.point, [410, 360])
        self.assertIsNone(overlay._refinement)
        overlay.save()
        self.assertEqual(self.config["pull_new_experiment_scroll_action"]["distance_down"], 8.5)
        self.grab.assert_called_once()

    def test_grid_refinement_saves_panel_points_in_existing_order(self):
        overlay = self.overlay
        overlay.item_key = "experiment_switch"
        image = EdgeDetectionTests._grid(3, 4)
        height, width = image.shape[:2]
        self.frame[35:35 + height, 20:20 + width] = image
        overlay.rect = [20, 35, 20 + width, 35 + height]
        overlay.refine_edges()
        self.assertIsNotNone(overlay._refinement)
        overlay.save()
        points = self.config["experiment_points"]
        self.assertEqual(len(points), 12)
        for idx, (x, y) in enumerate(points):
            row, col = divmod(idx, 4)
            self.assertLessEqual(abs(x * overlay.game_width - (46 + col * 32)), 2)
            self.assertLessEqual(abs(y * overlay.game_height - (57 + row * 24)), 2)
        self.write.assert_not_called()

    def test_ring_refinement_updates_width_and_undo_restores_it(self):
        overlay = self.overlay
        overlay.item_key = "like_pool"
        slider = SimpleNamespace(value=0.25)
        overlay.ring_width_var = SimpleNamespace(get=lambda: slider.value,
                                                set=lambda value: setattr(slider, "value", value))
        image = _charge_ring()
        h, w = image.shape[:2]
        self.frame[35:35 + h, 22:22 + w] = image
        initial = [22, 35, 22 + w, 35 + h]
        overlay.rect = initial.copy()
        overlay.refine_edges()
        x1, y1, x2, y2 = overlay.rect
        self.assertLess(x2 - x1, w)
        self.assertEqual(x2 - x1, y2 - y1)
        self.assertAlmostEqual(slider.value, 0.16, delta=0.03)
        overlay.refine_edges()
        self.assertEqual(slider.value, 0.25)
        self.assertEqual(overlay.rect, initial)
        overlay.refine_edges()
        overlay.save()
        self.assertEqual(self.config["like_pool_ring_width_ratio"], slider.value)
        self.assertEqual(self.config["like_pool_fitted_width"], slider.value)
        self.write.assert_not_called()

    def test_precisely_fitted_pool_uses_ring_center_and_detects_empty_pool(self):
        vision = VisionService.__new__(VisionService)
        config = build_default_config()
        config["calibration_done"]["like_pool"] = True
        vision.config_store = SimpleNamespace(data=config)
        vision.runtime_state = RuntimeState()
        vision.window_service = Mock(get_window_region=lambda: (0, 0, 1280, 800))
        vision._like_pool_resolve_center = Mock(side_effect=AssertionError("Must use the geometric center"))
        for fill in (0, 0.2):
            image = _charge_ring(fill=fill)
            result = find_charge_ring(image)
            self.assertIsNotNone(result)
            x1, y1, x2, y2 = result.bounds
            vision.layout = Mock(like_pool_fitted_width=Mock(return_value=result.width_ratio))
            vision._like_pool_capture_crop = Mock(return_value=(image[y1:y2, x1:x2], x1, y1, x2 - x1, y2 - y1))
            self.assertTrue(vision.is_like_pool_present())
            self.assertEqual(vision.like_pool_blue_fill_ratio(), fill)

    def test_locked_progress_bar_refines_only_y_and_saves_from_preview_frame(self):
        overlay = self.overlay
        overlay.item_key = "bar_male"
        overlay.rect = [30, 52, 140, 60]
        overlay._bar_lock = {"x1": 30, "x2": 140, "h": 8}
        self.frame[:] = 25
        self.frame[57:65, 34:136] = (110, 110, 110)
        overlay.refine_edges()
        rect = overlay.rect[:]
        self.assertEqual((rect[0], rect[2], rect[3] - rect[1]), (30, 140, 8))
        self.assertNotEqual(rect[1], 52)
        overlay.save()
        self.grab.assert_called_once()
        self.assertEqual(self.config["bar_regions"]["bar2"], self.normalized(rect))
        self.assertAlmostEqual(self.config["bar_calibrated_centers"]["bar_male"], (rect[1] + rect[3]) / 1440)
        self.write.assert_not_called()

    def test_sensitive_bar_refines_tight_rough_box_to_the_inside_of_the_slot(self):
        overlay = self.overlay
        overlay.item_key = "sensitive_progress_bar"
        # 粗框很贴，有一侧略盖住槽。自动借用框外的少量像素补齐边界。
        overlay.rect = [61, 41, 383, 53]
        self.frame[:] = (27, 24, 20)
        self.frame[42:51, 61:386] = (67, 64, 60)
        self.frame[42:51, 61:159] = (120, 85, 12)
        overlay.refine_edges()
        self.assertEqual(overlay.rect, [61, 42, 386, 51])
        overlay.save()
        self.grab.assert_called_once()
        self.assertEqual(self.write.call_args.args[1].shape, (18, 650, 3))
        self.assertEqual(self.config["calibration_rects"]["sensitive_progress_bar"], self.normalized([61, 42, 386, 51]))

    def test_empty_sensitive_bar_is_calibratable_but_flat_template_never_always_matches(self):
        overlay = self.overlay
        overlay.item_key = "sensitive_progress_bar"
        overlay.rect = [54, 38, 395, 57]
        self.frame[:] = (27, 24, 20)
        self.frame[42:51, 61:386] = (67, 64, 60)
        overlay.refine_edges()
        self.assertEqual(overlay.rect, [61, 42, 386, 51])
        overlay.save()
        template = cv2.cvtColor(self.write.call_args.args[1], cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        vision = VisionService.__new__(VisionService)
        vision.config_store = self.store
        vision.layout = Mock()
        vision.layout.rect.side_effect = lambda key: self.config["calibration_rects"][key]
        vision._ordered_scales = lambda: (0.5,)
        region = (0, 0, overlay.game_width, overlay.game_height)
        vision.window_service = Mock(get_window_region=lambda: region)
        self.assertIsNone(vision._match_with_template(gray, template, 0.95)[0])
        self.assertTrue(vision._has_calibrated_bar_track((self.frame, gray, region)))


if __name__ == "__main__":
    unittest.main()
