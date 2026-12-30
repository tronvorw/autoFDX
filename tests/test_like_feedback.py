import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from autofdx.actions import GameActions, LIKE_CLICK_INTERVAL_SEC, LIKE_NO_RESPONSE_TIMEOUT_SEC
from autofdx.automation import AutomationEngine
from autofdx.config import build_default_config
from autofdx.state import InputCancelled, RuntimeState
from autofdx.vision_service import VisionService


class LikeFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.state = RuntimeState()
        self.window = Mock(denormalize_point=lambda point: tuple(point))
        self.vision = Mock()
        self.vision.layout.points.return_value = [[i, 0] for i in range(1, 7)]
        self.game = GameActions(SimpleNamespace(data={}), self.state, self.window, self.vision)
        self.game._move_to = self.move_to
        self.game._left_click = self.click
        self.vision.like_pool_blue_fill_ratio.side_effect = self.read_pool
        self.clock = 10.0
        self.position = None
        self.events = []
        self.reading = lambda: 1.0
        self.on_like = lambda _index: None
        self.advance = Mock(side_effect=self.advance_clock)
        self.addCleanup(patch.stopall)
        patch("autofdx.actions.monotonic", side_effect=lambda: self.clock).start()
        patch.object(self.state, "wait_input", self.advance).start()

    def move_to(self, x, _y):
        self.position = x

    def click(self):
        self.events.append((self.position, self.clock))
        if self.position >= 4:
            self.on_like(self.position - 3)

    def read_pool(self, *, require_visible):
        self.assertTrue(require_visible)
        return self.reading()

    def advance_clock(self, seconds):
        self.clock += seconds

    def assert_clicks(self, positions):
        self.assertEqual([x for x, _ in self.events], positions)
        like_times = [at for pos, at in self.events if pos >= 4]
        for at, after in zip(like_times, like_times[1:]):
            self.assertGreaterEqual(after - at, LIKE_CLICK_INTERVAL_SEC)

    def test_keeps_liking_first_user_while_pool_decreases(self):
        self.reading = lambda: max(0, (3 - sum(pos == 4 for pos, _ in self.events)) / 10)
        self.game.give()
        self.assert_clicks([1, 4, 4, 4])
        self.assertLess(self.events[2][1] - self.events[1][1], LIKE_NO_RESPONSE_TIMEOUT_SEC)

    def test_switches_on_timeout_and_stays_with_next_user(self):
        self.reading = lambda: max(0, (2 - sum(pos == 5 for pos, _ in self.events)) / 10)
        self.game.give()
        self.assert_clicks([1, 4, 2, 5, 5])
        self.assertGreaterEqual(self.events[2][1] - self.events[1][1], LIKE_NO_RESPONSE_TIMEOUT_SEC)

    def test_switches_if_previous_successful_user_stops_consuming(self):
        def pool():
            return (2 - int(any(pos == 4 for pos, _ in self.events)) - int(any(pos == 6 for pos, _ in self.events))) / 10

        self.reading = pool
        self.game.give()
        self.assert_clicks([1, 4, 4, 2, 5, 3, 6])

    def test_transient_single_frame_drop_does_not_count_as_consumption(self):
        def pool():
            if self.events and self.events[-1][0] == 4:
                age = self.clock - self.events[-1][1]
                if 1.95 <= age <= 2.05:
                    return 0
            return 0.3

        self.reading = pool
        self.game.give()
        self.assert_clicks([1, 4, 2, 5, 3, 6])

    def test_stops_without_switching_if_pool_disappears_after_click(self):
        self.reading = lambda: None if any(pos == 4 for pos, _ in self.events) else 0.8
        self.game.give()
        self.assert_clicks([1, 4])

    def test_no_clicks_if_pool_is_empty_or_unavailable(self):
        for reading in (None, 0.0):
            with self.subTest(reading=reading):
                self.reading = lambda: reading
                self.game.give()
                self.assert_clicks([])

    def test_emergency_pause_during_watch_does_not_send_another_click(self):
        def interrupt(_):
            raise InputCancelled()

        self.on_like = lambda _: setattr(self.advance, "side_effect", interrupt)
        with self.assertRaises(InputCancelled):
            self.game.give()
        self.assert_clicks([1, 4])

    def test_hidden_pool_is_not_reported_as_empty_for_click_feedback(self):
        vision = VisionService.__new__(VisionService)
        vision.config_store = SimpleNamespace(data={"calibration_done": {"like_pool": True}})
        vision.runtime_state = self.state
        crop = np.zeros((40, 40, 3), dtype=np.uint8)
        vision._like_pool_capture_crop = Mock(return_value=(crop, 0, 0, 40, 40))
        vision._like_pool_ring_geometry = Mock(return_value=((20, 20, 19, 16), True))
        self.assertIsNone(vision.like_pool_blue_fill_ratio(require_visible=True))
        crop[18:23, 18:23] = (15, 25, 220)
        self.assertEqual(vision.like_pool_blue_fill_ratio(require_visible=True), 0.0)


class PreStartLikeTests(unittest.TestCase):
    def setUp(self):
        state = self.state = RuntimeState()
        state.manual_pause = False
        self.config = build_default_config()
        self.config["calibration_done"]["like_pool"] = True
        self.config["like_points"] = [[.1, .1]] * 6
        self.vision, self.game = Mock(), Mock()
        self.game.ready_to_cum.return_value = None
        self.game.ready_to_cum_single.return_value = None
        self.game.ready_to_finish.return_value = None
        self.engine = AutomationEngine(SimpleNamespace(data=self.config), state, Mock(), self.vision, self.game)
        self.engine._move_mouse_to_safe_point_after_start = Mock()
        wait = patch.object(state, "wait_input")
        wait.start()
        self.addCleanup(wait.stop)

    def test_full_pool_is_drained_after_opening_list_and_before_start(self):
        self.vision.like_pool_blue_fill_ratio.side_effect = [1.0, 0.0]
        self.config["like_force_next"] = True
        events = Mock()
        events.attach_mock(self.vision.like_pool_blue_fill_ratio, "pool")
        events.attach_mock(self.game, "game")
        self.engine._ensure_player_list_before_start = events.open_list
        self.assertTrue(self.engine._click_start_until_confirmed(experiment_switch_enabled=True))
        self.assertEqual(events.mock_calls, [
            call.game.ready_to_start(), call.open_list(), call.pool(require_visible=True), call.game.give(),
            call.pool(require_visible=True), call.game.wait_start_button(timeout_sec=3.0), call.game.start(),
        ])
        self.assertTrue(self.config["like_force_next"])

    def test_eighty_percent_counts_as_full(self):
        self.vision.like_pool_blue_fill_ratio.side_effect = [.8, 0.0]
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.game.give.assert_called_once()

    def test_not_full_and_disabled_do_not_like(self):
        self.vision.like_pool_blue_fill_ratio.return_value = .7
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.game.give.assert_not_called()
        self.vision.like_pool_blue_fill_ratio.reset_mock()
        self.config["like_enabled"] = False
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.vision.like_pool_blue_fill_ratio.assert_not_called()
        self.config["like_enabled"] = True
        self.config["like_points"] = []
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.vision.like_pool_blue_fill_ratio.assert_not_called()

    def test_interrupted_drain_resumes_below_full_threshold(self):
        self.vision.like_pool_blue_fill_ratio.side_effect = [1.0, .3, 0.0]
        self.game.give.side_effect = [InputCancelled(), None]
        with self.assertRaises(InputCancelled):
            self.engine._click_start_until_confirmed()
        self.game.start.assert_not_called()
        self.assertTrue(self.engine._click_start_until_confirmed())
        self.assertEqual(self.game.give.call_count, 2)
        self.game.start.assert_called_once()

    def test_leftover_after_trying_all_users_does_not_block_start(self):
        for remaining in (.3, None):
            with self.subTest(remaining=remaining):
                self.game.start.reset_mock()
                self.vision.like_pool_blue_fill_ratio.side_effect = [1.0, remaining]
                self.assertTrue(self.engine._click_start_until_confirmed())
                self.assertFalse(self.state.manual_pause)
                self.game.start.assert_called_once()

    def test_start_must_still_be_visible_after_draining(self):
        self.vision.like_pool_blue_fill_ratio.side_effect = [1.0, 0.0]
        self.game.wait_start_button.return_value = False
        self.assertFalse(self.engine._click_start_until_confirmed())
        self.game.give.assert_called_once()
        self.game.start.assert_not_called()

    def test_single_mode_uses_pre_start_drain_even_when_background_poll_is_throttled(self):
        self.config["single_cum_mode_enabled"] = True
        self.vision.like_pool_blue_fill_ratio.side_effect = [1.0, 0.0]
        self.engine._poll_like_pool_single_cum = Mock()
        self.game.start.side_effect = lambda: setattr(self.state, "stop_requested", True) or True
        self.engine.window_service.denormalize_point.return_value = (10, 10)
        with patch("autofdx.automation.sleep"):
            self.engine._run_single_cum_mode_once()
        self.engine._poll_like_pool_single_cum.assert_not_called()
        self.assertIn(call.give(), self.game.mock_calls)
        self.assertLess(self.game.mock_calls.index(call.give()), self.game.mock_calls.index(call.start()))
