import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from autofdx.actions import SpeedModeSetup
from autofdx.automation import AutomationEngine
from autofdx.bar_balance import BALANCE_SAMPLE_INTERVAL, WHEEL_NOTCH, BarBalance
from autofdx.config import build_default_config
from autofdx.state import RuntimeState
from autofdx.vision_service import VisionService


class BarBalanceTests(unittest.TestCase):
    def test_jitter_around_safe_lead_does_not_scroll(self):
        balance = BarBalance()
        samples = [(0.502, 0.508), (0.483, 0.533), (0.500, 0.534), (0.488, 0.529)] * 4
        self.assertEqual([balance.update(*pair, i * 0.2) for i, pair in enumerate(samples)], [0] * len(samples))

    def test_close_at_midpoint_gets_one_notch_only_after_confirmation(self):
        balance = BarBalance()
        self.assertEqual(balance.update(0.5, 0.5, 0.0), 0)
        self.assertEqual(balance.update(0.51, 0.51, 0.2), WHEEL_NOTCH)
        self.assertEqual(balance.update(0.52, 0.52, 0.4), 0)
        self.assertEqual(balance.update(0.53, 0.53, 0.6), 0)
        self.assertEqual(balance.update(0.54, 0.58, 0.8), 0)

    def test_sustained_larger_gaps_get_larger_corrections_in_both_directions(self):
        examples = (
            (1, (0.02, 0.08, 0.15, 0.23, 0.30, 0.50)),
            (-1, (0.09, 0.16, 0.23, 0.31, 0.40, 0.50)),
        )
        for direction, gaps in examples:
            for gap, notches in zip(gaps, (1, 2, 3, 4, 5, 5)):
                with self.subTest(direction=direction, gap=gap):
                    balance = BarBalance()
                    bars = (0.30 + gap, 0.30) if direction > 0 else (0.30, 0.30 + gap)
                    self.assertEqual(balance.update(*bars, 0), 0)
                    self.assertEqual(balance.update(*bars, 0.2), direction * notches * WHEEL_NOTCH)

    def test_smoothed_gap_does_not_keep_large_correction_after_bars_get_closer(self):
        balance = BarBalance()
        self.assertEqual(balance.update(0.60, 0.20, 0), 0)
        self.assertEqual(balance.update(0.53, 0.50, 0.2), WHEEL_NOTCH)

    def test_normal_direction_reversal_waits_after_large_sustained_shift(self):
        balance = BarBalance()
        self.assertEqual(balance.update(0.5, 0.50, 0.0), 0)
        self.assertEqual(balance.update(0.51, 0.51, 0.2), WHEEL_NOTCH)
        for now in (0.4, 0.6, 0.8, 1.0):
            self.assertEqual(balance.update(0.55, 0.66, now), 0)
        self.assertEqual(balance.update(0.56, 0.67, 1.2), -WHEEL_NOTCH)

    def test_late_female_surge_overrides_reverse_cooldown_without_repeating_each_frame(self):
        balance = BarBalance()
        self.assertEqual(balance.update(0.81, 0.93, 0.0), 0)
        self.assertEqual(balance.update(0.82, 0.94, 0.2), -WHEEL_NOTCH)
        self.assertEqual(balance.update(0.945, 0.955, 0.4), 2 * WHEEL_NOTCH)
        self.assertEqual(balance.update(0.953, 0.960, 0.6), 0)
        self.assertGreater(balance.update(0.965, 0.970, 0.8), 0)
        self.assertEqual(balance.update(0.97, 1.0, 1.0), 0)

    def test_nearly_full_male_bar_still_needs_protection_if_female_is_closing(self):
        self.assertGreater(BarBalance().update(0.985, 0.993, 0.0), 0)

    def test_late_protection_strength_also_increases_with_female_lead(self):
        for male, notches in ((0.94, 2), (0.86, 3), (0.74, 4), (0.60, 5)):
            with self.subTest(male=male):
                self.assertEqual(BarBalance().update(0.95, male, 0.0), notches * WHEEL_NOTCH)

    def test_disappearing_bars_do_not_leave_a_pending_correction(self):
        balance = BarBalance()
        self.assertEqual(balance.update(0.48, 0.55, 0.0), 0)
        self.assertEqual(balance.update(0.0, 0.0, 0.2), 0)
        self.assertEqual(balance.update(0.76, 0.86, 0.4), 0)

    def test_noisy_simulated_round_keeps_male_finish_first(self):
        balance = BarBalance()
        female, male, female_step = 0.08, 0.10, 0.020
        for index in range(90):
            noise = (0.005, -0.003, 0.002, -0.006)[index % 4]
            correction = balance.update(
                min(1.0, female + noise), min(1.0, male - noise),
                index * BALANCE_SAMPLE_INTERVAL,
            )
            female_step = max(0.003, min(0.035, female_step - 0.002 * correction / WHEEL_NOTCH))
            female = min(1.0, female + female_step)
            male = min(1.0, male + 0.016)
            self.assertFalse(female >= 1.0 and male < 1.0, (index, female, male))
            if female >= 1.0 and male >= 1.0:
                break
        self.assertEqual((female, male), (1.0, 1.0))


class BarBalanceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.actions = Mock()
        self.state = RuntimeState()
        self.state.manual_pause = False
        self.engine = AutomationEngine(
            SimpleNamespace(data=build_default_config()), self.state, Mock(), Mock(), self.actions,
        )

    def test_confirmed_correction_sends_one_wheel_event(self):
        self.engine._get_bar_ratios = Mock(side_effect=[(0.5, 0.5), (0.51, 0.51)])
        self.actions.ready_to_cum.side_effect = [False, False, False, True, False]
        with (patch("autofdx.automation.monotonic", side_effect=[0, 0, 0, 0.3, 0.3]),
              patch.object(self.state, "wait_input")):
            self.engine._run_cum_phase(False)
        self.assertIn(call.move_to_scroll_region_center(), self.actions.mock_calls)
        self.actions.scroll.assert_called_once_with(WHEEL_NOTCH)

    def test_button_appearing_during_sampling_cancels_the_wheel_event(self):
        self.engine._get_bar_ratios = Mock(return_value=(0.95, 0.95))
        self.actions.ready_to_cum.side_effect = [False, True, False]
        with patch("autofdx.automation.monotonic", return_value=0):
            self.engine._run_cum_phase(False)
        self.actions.move_to_scroll_region_center.assert_not_called()
        self.actions.scroll.assert_not_called()

    def test_round_prepares_manual_mode_before_sampling_and_checks_after_hover(self):
        self.engine.config_store.data["calibration_done"]["scroll_area"] = True
        self.engine._get_bar_ratios = Mock(return_value=(0.97, 0.97))
        self.actions.ensure_manual_speed_mode.return_value = SpeedModeSetup.READY
        self.actions.wait_for_manual_speed_mode.return_value = True
        self.actions.ready_to_cum.side_effect = [False, False, False, False, True, False]
        with patch("autofdx.automation.monotonic", return_value=0), patch.object(self.state, "wait_input"):
            self.assertTrue(self.engine._run_cum_phase(False))
        self.assertEqual(self.actions.mock_calls[:8], [
            call.ready_to_cum(),
            call.ensure_manual_speed_mode(),
            call.ready_to_cum(),
            call.ready_to_cum(),
            call.move_to_scroll_region_center(),
            call.wait_for_manual_speed_mode(),
            call.ready_to_cum(),
            call.scroll(2 * WHEEL_NOTCH),
        ])

    def test_unconfirmed_mode_pauses_without_wheel_input(self):
        self.engine.config_store.data["calibration_done"]["scroll_area"] = True
        self.actions.ready_to_cum.return_value = False
        for setup, message in (
            (SpeedModeSetup.UNREADABLE, "未点击"),
            (SpeedModeSetup.NOT_SWITCHED, "已点击调速器"),
            (SpeedModeSetup.READY, "滚轮未发送"),
        ):
            with self.subTest(setup=setup):
                self.state.manual_pause = False
                self.actions.ensure_manual_speed_mode.return_value = setup
                self.actions.wait_for_manual_speed_mode.return_value = False
                self.engine._get_bar_ratios = Mock(return_value=(0.97, 0.97))
                with patch("autofdx.automation.monotonic", return_value=0):
                    self.assertFalse(self.engine._run_cum_phase(False))
                self.assertTrue(self.state.manual_pause)
                self.assertIn(message, self.state.current_status)
                self.actions.scroll.assert_not_called()

    def test_no_wheel_when_climax_appears_while_waiting_for_expansion(self):
        self.engine.config_store.data["calibration_done"]["scroll_area"] = True
        self.engine._get_bar_ratios = Mock(return_value=(0.97, 0.97))
        self.actions.ensure_manual_speed_mode.return_value = SpeedModeSetup.READY
        self.actions.ready_to_cum.side_effect = [False, False, False, True, False]
        with patch("autofdx.automation.monotonic", return_value=0):
            self.assertTrue(self.engine._run_cum_phase(False))
        self.actions.wait_for_manual_speed_mode.assert_called_once()
        self.actions.scroll.assert_not_called()

    def test_two_red_bars_are_read_from_one_capture_with_separate_crops(self):
        vision = VisionService.__new__(VisionService)
        vision.runtime_state = self.state
        vision._progress_diag_due = Mock(return_value=False)
        rects = {"bar1": (10, 20, 70, 24), "bar2": (12, 30, 72, 34)}
        vision._get_progress_bar_window_rect = rects.__getitem__
        image = np.zeros((50, 90, 3), dtype=np.uint8)
        image[20:24, 10:28, 2] = 220
        image[30:34, 12:48, 2] = 220
        vision.crop_window_bgr = Mock(return_value=image[20:34, 10:72])
        female, male = vision.detect_bars()
        vision.crop_window_bgr.assert_called_once_with(10, 20, 72, 34)
        self.assertAlmostEqual(female, 0.3)
        self.assertAlmostEqual(male, 0.6)
        self.assertEqual(vision.detect_bars(image=image), (female, male))
        vision.crop_window_bgr.assert_called_once()
