import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from autofdx.actions import GameActions
from autofdx.automation import AutomationEngine
from autofdx.config import EXPERIMENT_RESET_TEMPLATE, build_default_config
from autofdx.scene import Scene, classify_scene
from autofdx.state import InputCancelled, RuntimeState
from autofdx.ui import CalibrationOverlay
from autofdx.vision_service import VisionService


class SceneTests(unittest.TestCase):
    def test_precedence_and_independent_evidence(self):
        examples = (
            (("game_settings", "cum2"), {}, Scene.SETTINGS),
            (("game_pause_menu",), {"like_pool": True}, Scene.MENU),
            ((EXPERIMENT_RESET_TEMPLATE,), {"like_pool": True}, Scene.PANEL),
            (("experiment_panel",), {}, Scene.UNKNOWN),
            (("body_part_switch",), {"like_pool": True}, Scene.UNKNOWN),
            (("experiment_selected_flag",), {"like_pool": True}, Scene.PREVIEW),
            (("recover_stamina_button",), {}, Scene.DEPLOYED),
            (("start",), {}, Scene.READY),
            (("special_action_button",), {}, Scene.UNKNOWN),
            (("special_action_button",), {"progress": True}, Scene.RUNNING),
            (("special_action_button", "start", "finish"), {"progress": True}, Scene.RUNNING),
            (("special_action_button", "finish", "cum_single"), {"progress": True}, Scene.CLIMAX),
            (("finish", "start"), {}, Scene.FINISHED),
            ((), {"progress": True, "like_pool": True}, Scene.DEPLOYED),
            ((), {"progress": True, "after_climax": True}, Scene.PLAYBACK),
            ((), {"like_pool": True}, Scene.HOME),
            ((), {}, Scene.UNKNOWN),
        )
        for matched, evidence, expected in examples:
            with self.subTest(matched=matched, evidence=evidence):
                self.assertIs(classify_scene(frozenset(matched), **evidence), expected)

    def test_frame_is_reused_for_all_scene_evidence(self):
        vision = VisionService.__new__(VisionService)
        frame = (Mock(), Mock(), (0, 0, 1280, 800))
        vision._grab_window_frame = Mock(return_value=frame)
        vision._template_file_exists = lambda key: key in ("start", "finish")
        vision.match = Mock(return_value=None)
        vision._has_calibrated_bar_track = Mock(return_value=False)
        vision.is_like_pool_present = Mock(return_value=True)
        self.assertEqual(vision.observe_scene(), (Scene.HOME, frozenset()))
        vision._grab_window_frame.assert_called_once_with(force=True)
        vision._has_calibrated_bar_track.assert_called_once_with(frame)
        vision.is_like_pool_present.assert_called_once_with(frame)
        self.assertTrue(all(call.kwargs["frame"] is frame for call in vision.match.call_args_list))

    def test_bar_track_needs_two_horizontal_edges_even_when_empty(self):
        gray = np.full((12, 72), 40, dtype=np.uint8)
        self.assertFalse(VisionService._has_thin_bar_track(gray, 4))
        gray[5:7, 3:-3] = 90
        self.assertTrue(VisionService._has_thin_bar_track(gray, 4))
        gray[7:, 3:-3] = 90
        self.assertFalse(VisionService._has_thin_bar_track(gray, 4))

    def test_scaled_scene_marker_keeps_nearest_pixel_size(self):
        vision = VisionService.__new__(VisionService)
        vision._ordered_scales = lambda: (0.4,)
        vision.window_service = SimpleNamespace(get_window_region=lambda: (0, 0, 100, 100))
        template = np.zeros((62, 195), dtype=np.uint8)
        gray = np.zeros((60, 100), dtype=np.uint8)
        with patch("autofdx.vision_service.cv2.resize", wraps=cv2.resize) as resize:
            vision._match_with_template(gray, template, 0.95)
            self.assertEqual(resize.call_args.args[1], (78, 25))

    def test_reset_calibration_saves_both_coordinate_and_template_and_reloads_layout(self):
        state = RuntimeState()
        config = build_default_config()
        layout = Mock()
        overlay = CalibrationOverlay(
            Mock(), SimpleNamespace(data=config, save=Mock()), state, Mock(), layout=layout
        )
        overlay.item_key, overlay.item_label = EXPERIMENT_RESET_TEMPLATE, "实验重置按钮"
        overlay.win = Mock()
        overlay.game_width, overlay.game_height = 1024, 640
        overlay.game_left, overlay.game_top = 0, 0
        overlay.rect = [864, 48, 888, 72]
        capture = Mock(return_value=SimpleNamespace(grab_bgr=Mock(
            return_value=np.zeros((640, 1024, 3), dtype=np.uint8)
        )))
        with (patch("autofdx.ui.shared_capture", capture),
              patch("autofdx.ui.sleep"),
              patch("autofdx.ui.cv2.imwrite", side_effect=(False, True)) as write,
              patch("autofdx.ui.save_layout_profile_from_config") as save_profile):
            overlay.save()
            self.assertFalse(config["calibration_done"][EXPERIMENT_RESET_TEMPLATE])
            self.assertEqual(config["experiment_reset_points"], [])
            save_profile.assert_not_called()
            overlay.save()
            save_profile.assert_called_once_with(config, 1024, 640, item_key=EXPERIMENT_RESET_TEMPLATE)
        self.assertTrue(config["calibration_done"][EXPERIMENT_RESET_TEMPLATE])
        self.assertEqual(config["experiment_reset_points"], [[876 / 1024, 60 / 640]])
        self.assertTrue(write.call_args.args[0].endswith("custom_experiment_reset_button.png"))
        self.assertEqual(write.call_args.args[1].shape[:2], (60, 60))
        layout.reload.assert_called_once()


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.state = RuntimeState()
        ticket = self.state.request_resume("F1")
        self.assertTrue(self.state.finish_resume(ticket, "继续运行", success=True))
        self.config = build_default_config()
        self.config["experiment_switch_enabled"] = True
        self.game = Mock()
        self.engine = AutomationEngine(
            SimpleNamespace(data=self.config, save=Mock()), self.state, Mock(), Mock(), self.game
        )
        self.engine._run_experiment_switch_bootstrap = Mock(return_value=True)

    def see(self, scene, *matched):
        self.engine._settled_scene = Mock(return_value=(scene, frozenset(matched)))

    def test_resume_clicks_climax_before_bootstrap_or_finish(self):
        self.engine._experiment_first_stage_done = True
        self.see(Scene.CLIMAX, "cum2", "finish", "start")
        self.game.cum.return_value = True
        with patch.object(self.engine, "_run_finish_phase") as finish:
            self.engine.loop_once()
            finish.assert_not_called()
        self.game.cum.assert_called_once_with("cum2")
        self.engine._run_experiment_switch_bootstrap.assert_not_called()
        self.assertTrue(self.engine._after_climax)

    def test_resume_ongoing_round_does_not_click_start_or_reopen_panel(self):
        self.see(Scene.RUNNING, "special_action_button", "recover_stamina_button")
        with patch.object(self.engine, "_run_cum_phase", return_value=False) as main:
            self.engine.loop_once()
            main.assert_called_once_with(False)  # 卡号未知，不计入自动换卡。
        self.game.start.assert_not_called()
        self.game.press_experiment_switch_hotkey.assert_not_called()

    def test_startup_ready_finishes_existing_round_before_initialization(self):
        self.engine._settled_scene = Mock(side_effect=[
            (Scene.READY, frozenset(("start", "recover_stamina_button"))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.DEPLOYED, frozenset(("recover_stamina_button",))),
            (Scene.HOME, frozenset()),
        ])
        self.engine._maybe_auto_refill_stamina_before_start = Mock()
        self.engine._wait_until_start_visible_again = Mock(return_value=False)
        self.engine._click_start_until_confirmed = Mock(return_value=True)
        self.engine._run_cum_phase = Mock(return_value=True)
        self.engine._run_experiment_switch_bootstrap.return_value = False

        with patch.object(self.state, "wait_input"):
            self.engine.loop_once()
            self.engine._click_start_until_confirmed.assert_called_once_with(experiment_switch_enabled=False)
            self.engine._run_cum_phase.assert_called_once_with(False)
            self.engine._run_experiment_switch_bootstrap.assert_not_called()
            self.game.finish.assert_not_called()
            self.game.click_experiment_reset.assert_not_called()
            self.assertEqual([call.args for call in self.game.press_key.call_args_list], [("esc",), ("esc",)])
            self.assertFalse(self.engine._experiment_first_stage_done)
            self.assertFalse(self.engine._startup_return_pending)
            self.engine.loop_once()
        self.engine._run_experiment_switch_bootstrap.assert_called_once()

    def test_startup_at_finish_exits_without_replaying_and_can_resume_after_f1(self):
        self.engine._settled_scene = Mock(side_effect=[
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.HOME, frozenset()),
        ])
        with patch.object(self.state, "wait_input", side_effect=InputCancelled):
            with self.assertRaises(InputCancelled):
                self.engine.loop_once()
        self.assertTrue(self.engine._startup_return_pending)
        self.state.emergency_pause("F1")
        resume = self.state.request_resume("F1")
        self.state.finish_resume(resume, "继续运行", success=True)
        self.engine.loop_once()
        self.assertFalse(self.engine._startup_return_pending)
        self.assertEqual(self.engine._handled_resume_generation, self.state.resume_generation)
        self.game.press_key.assert_called_once_with("esc")
        self.game.finish.assert_not_called()
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_startup_at_climax_completes_playback_then_returns_home(self):
        self.engine._settled_scene = Mock(side_effect=[
            (Scene.CLIMAX, frozenset(("cum2", "recover_stamina_button"))),
            (Scene.PLAYBACK, frozenset()),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.FINISHED, frozenset(("finish",))),
            (Scene.HOME, frozenset()),
        ])
        self.game.cum.return_value = True
        with patch.object(self.state, "wait_input"):
            self.engine.loop_once()
            self.engine.loop_once()
            self.game.press_key.assert_not_called()
            self.engine.loop_once()
        self.game.cum.assert_called_once_with("cum2")
        self.game.press_key.assert_called_once_with("esc")
        self.game.finish.assert_not_called()
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_startup_without_recover_exits_existing_experiment_before_initializing(self):
        for scene, matched in (
            (Scene.PREVIEW, {"experiment_selected_flag"}),
            (Scene.DEPLOYED, set()),
            (Scene.READY, {"start"}),
            (Scene.RUNNING, {"special_action_button"}),
            (Scene.CLIMAX, {"cum_single"}),
        ):
            with self.subTest(scene=scene):
                self.engine._handled_resume_generation = 0
                self.game.reset_mock()
                self.engine._run_experiment_switch_bootstrap.reset_mock(return_value=True)
                self.engine._run_experiment_switch_bootstrap.return_value = False
                self.engine._settled_scene = Mock(side_effect=[
                    (scene, frozenset(matched)),
                    (Scene.HOME, frozenset()),
                ])
                original_index = self.engine._experiment_card_index
                with patch.object(self.state, "wait_input"):
                    self.engine.loop_once()
                    self.engine._run_experiment_switch_bootstrap.assert_not_called()
                    self.engine.loop_once()
                self.assertEqual(self.game.mock_calls, [call.press_key("esc")])
                self.assertFalse(self.engine._startup_return_pending)
                self.assertEqual(self.engine._experiment_card_index, original_index)
                self.engine._run_experiment_switch_bootstrap.assert_called_once_with()

    def test_startup_without_recover_stops_escaping_once_selection_panel_opens(self):
        self.engine._settled_scene = Mock(side_effect=[
            (Scene.RUNNING, frozenset({"special_action_button"})),
            (Scene.PANEL, frozenset({EXPERIMENT_RESET_TEMPLATE})),
        ])
        self.engine._run_experiment_switch_bootstrap.return_value = False
        with patch.object(self.state, "wait_input"):
            self.engine.loop_once()
            self.engine.loop_once()
        self.game.press_key.assert_called_once_with("esc")
        self.engine._run_experiment_switch_bootstrap.assert_called_once_with()

    def test_resuming_an_already_adopted_round_does_not_abort_when_recover_is_gone(self):
        self.engine._experiment_switch_bootstrapped = True
        self.engine._adopted_untracked_round = True
        self.see(Scene.RUNNING, "special_action_button")
        with patch.object(self.engine, "_run_cum_phase", return_value=False) as run:
            self.engine.loop_once()
        run.assert_called_once_with(False)
        self.game.press_key.assert_not_called()

    def test_startup_return_does_not_press_esc_in_unconfirmed_scene(self):
        self.engine._startup_return_pending = True
        self.see(Scene.UNKNOWN)
        self.engine.loop_once()
        self.assertTrue(self.state.manual_pause)
        self.assertTrue(self.engine._startup_return_pending)
        self.game.press_key.assert_not_called()
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_startup_return_limits_esc_when_game_does_not_leave(self):
        self.engine._startup_return_pending = True
        self.see(Scene.FINISHED, "finish")
        with (patch("autofdx.automation.STARTUP_RETURN_ESC_LIMIT", 2),
              patch.object(self.state, "wait_input")):
            self.engine.loop_once()
        self.assertTrue(self.state.manual_pause)
        self.assertTrue(self.engine._startup_return_pending)
        self.assertEqual(self.game.press_key.call_count, 2)
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_startup_deployed_without_actionable_button_waits(self):
        self.see(Scene.DEPLOYED, "recover_stamina_button")
        with patch.object(self.state, "wait_input") as wait:
            self.engine.loop_once()
        wait.assert_called_once_with(0.35)
        self.assertFalse(self.state.manual_pause)
        self.assertEqual(self.game.mock_calls, [])
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_resume_playback_waits_then_handles_finish(self):
        self.engine._experiment_switch_bootstrapped = True
        self.engine._mark_climax_clicked()
        self.see(Scene.PLAYBACK)
        with patch.object(self.state, "wait_input"), patch.object(self.engine, "_run_finish_phase") as finish:
            self.engine.loop_once()
            finish.assert_not_called()
            self.see(Scene.FINISHED, "finish")
            self.engine.loop_once()
            finish.assert_called_once_with(True)
        self.assertFalse(self.engine._after_climax)

    def test_resume_finish_whose_button_disappeared_returns_to_scene_probe(self):
        self.engine._resume_finish_pending = True
        self.engine._handled_resume_generation = self.state.resume_generation
        self.game.ready_to_finish.return_value = None
        with patch.object(self.engine, "_wait_for_finish_button_with_esc_recovery") as recovery:
            self.engine._run_finish_phase(False)
            recovery.assert_not_called()
        self.game.finish.assert_not_called()
        self.assertNotEqual(self.engine._handled_resume_generation, self.state.resume_generation)

    def test_resume_unknown_or_settings_does_not_replay_stale_inputs(self):
        self.engine._experiment_first_stage_done = True
        for scene in (Scene.UNKNOWN, Scene.SETTINGS, Scene.DEPLOYED):
            with self.subTest(scene=scene):
                self.state.manual_pause = False
                self.see(scene)
                self.engine._round_phase = "cum"
                self.engine.loop_once()
                self.assertTrue(self.state.manual_pause)
        self.assertEqual(self.game.mock_calls, [])
        self.engine._run_experiment_switch_bootstrap.assert_not_called()

    def test_resume_pending_deployment_does_not_start_unverified_card(self):
        self.engine._deployment_pending = True
        self.see(Scene.READY, "start")
        self.engine._run_experiment_switch_bootstrap.return_value = False
        self.engine.loop_once()
        self.assertTrue(self.engine._deployment_pending)
        self.engine._run_experiment_switch_bootstrap.assert_called_once()
        self.game.start.assert_not_called()

    def test_explicit_f2_commits_intent_once_before_navigation(self):
        self.engine._f2_pending_switch_after_resume = True
        self.engine._ensure_experiment_switch_ready = Mock(return_value=True)
        original = self.engine._experiment_card_index
        self.engine.loop_once()
        self.assertEqual(self.engine._experiment_card_index, original + 1)
        self.assertFalse(self.engine._f2_pending_switch_after_resume)
        self.game.press_key.assert_not_called()
        self.game.press_experiment_switch_hotkey.assert_not_called()

    def test_panel_guard_stops_before_click_if_scene_changes(self):
        game = GameActions(SimpleNamespace(data=self.config), self.state, Mock(), Mock())
        game.has_experiment_panel = Mock(side_effect=(True, False))
        game._move_to = Mock()
        game._left_click = Mock()
        with patch.object(self.state, "wait_input"):
            self.assertFalse(game._click_point((20, 20), experiment_panel=True))
        game._move_to.assert_called_once_with(20, 20)
        game._left_click.assert_not_called()

    def test_unconfirmed_panel_is_not_clicked(self):
        self.see(Scene.UNKNOWN)
        self.assertFalse(self.engine._open_experiment_panel())
        self.assertTrue(self.state.manual_pause)
        self.assertEqual(self.game.mock_calls, [])

    def test_home_opens_panel_once_and_requires_positive_confirmation(self):
        self.engine._settled_scene = Mock(side_effect=[
            (Scene.HOME, frozenset()),
            (Scene.UNKNOWN, frozenset()),
        ])
        self.assertFalse(self.engine._open_experiment_panel())
        self.assertTrue(self.state.manual_pause)
        self.game.press_experiment_switch_hotkey.assert_called_once()
        self.game.press_key.assert_not_called()
        self.game.click_experiment_card.assert_not_called()

    def test_pending_switch_does_not_deploy_previous_preview(self):
        self.engine._switch_target_pending = True
        self.see(Scene.PREVIEW, "experiment_selected_flag")
        self.engine._run_experiment_switch_bootstrap.return_value = False
        self.engine.loop_once()
        self.game.deploy_experiment_with_retry.assert_not_called()
        self.engine._run_experiment_switch_bootstrap.assert_called_once()

    def test_failed_deployment_skips_card_when_selection_flag_remains_despite_bar_track(self):
        self.engine._deployment_pending = True
        self.engine._experiment_card_index = 4
        self.engine._observe_game_scene = Mock(return_value=(
            Scene.DEPLOYED, frozenset({"experiment_selected_flag"}),
        ))
        with patch.object(self.state, "wait_input"):
            self.assertFalse(self.engine._handle_failed_deployment())
        self.assertEqual(self.engine._observe_game_scene.call_count, 2)
        self.assertEqual(self.engine._experiment_card_index, 5)
        self.assertTrue(self.engine._switch_target_pending)
        self.assertFalse(self.engine._deployment_pending)
        self.assertFalse(self.state.manual_pause)

    def test_failed_deployment_does_not_skip_on_a_single_selection_flag_frame(self):
        self.engine._deployment_pending = True
        self.engine._experiment_card_index = 4
        self.engine._observe_game_scene = Mock(side_effect=[
            (Scene.DEPLOYED, frozenset({"experiment_selected_flag"})),
            (Scene.HOME, frozenset()),
            (Scene.HOME, frozenset()),
        ])
        with patch.object(self.state, "wait_input"):
            self.assertFalse(self.engine._handle_failed_deployment())
        self.assertEqual(self.engine._experiment_card_index, 4)
        self.assertTrue(self.engine._deployment_pending)
        self.assertFalse(self.engine._switch_target_pending)
        self.assertTrue(self.state.manual_pause)
        self.assertIn("主页面", self.state.current_status)

    def test_selection_flag_does_not_override_recovery_button_or_active_round(self):
        for scene, matched in (
            (Scene.DEPLOYED, {"experiment_selected_flag", "recover_stamina_button"}),
            (Scene.RUNNING, {"experiment_selected_flag", "special_action_button"}),
        ):
            with self.subTest(scene=scene):
                self.engine._observe_game_scene = Mock(return_value=(scene, frozenset(matched)))
                with patch.object(self.state, "wait_input"):
                    self.assertEqual(self.engine._settled_scene(checking_deployment=True), (scene, frozenset(matched)))

    def test_scene_monitor_logs_condition_only_when_phase_changes(self):
        self.engine._scene_stop = Mock()
        self.engine._scene_stop.is_set.side_effect = (False, False, False, True)
        self.engine._observe_game_scene = Mock(side_effect=[
            (Scene.PANEL, frozenset((EXPERIMENT_RESET_TEMPLATE,))),
            (Scene.PANEL, frozenset((EXPERIMENT_RESET_TEMPLATE,))),
            (Scene.RUNNING, frozenset(("special_action_button",))),
        ])
        with patch("autofdx.automation.log_status") as output:
            self.engine._scene_monitor_loop()
        self.assertEqual([call.args[0] for call in output.call_args_list], [
            "【实验重置按钮可见】-当前处于【实验选择面板】",
            "【进度条和特殊动作按钮均可见】-当前处于【实验进行中 · 等待高潮】",
        ])
        self.assertEqual(self.state.scene_label, "实验进行中 · 等待高潮")

    def test_first_bootstrap_resets_waits_then_clicks_body_before_card(self):
        events = []
        engine = self.engine
        engine._ensure_experiment_switch_ready = Mock(return_value=True)
        engine._open_experiment_panel = Mock(side_effect=lambda: events.append("panel") or True)
        engine._deploy_current_experiment_card = Mock(return_value=True)

        def reset(*, on_clicked):
            events.append("reset")
            on_clicked()
            return True

        self.game.click_experiment_reset.side_effect = reset
        self.game.click_body_part.side_effect = lambda idx: events.append(("body", idx)) or True
        self.game.click_experiment_card.side_effect = lambda idx: events.append(("card", idx)) or True
        self.game.wait_experiment_selected_flag.return_value = True
        with (patch("autofdx.automation.monotonic", return_value=100.0),
              patch.object(self.state, "wait_input", side_effect=lambda sec: events.append(("wait", sec)))):
            self.assertTrue(AutomationEngine._run_experiment_switch_bootstrap(engine))
            self.assertEqual(events, ["panel", "reset", ("wait", 1.0), ("body", 2), ("wait", 1.0), ("card", 1)])
            engine._experiment_switch_bootstrapped = False
            self.assertTrue(AutomationEngine._run_experiment_switch_bootstrap(engine))
        self.game.click_experiment_reset.assert_called_once()
        self.game.click_body_part.assert_called_once_with(2)

    def test_pause_between_reset_and_wait_completion_does_not_repeat_reset(self):
        engine = self.engine
        engine._ensure_experiment_switch_ready = Mock(return_value=True)
        engine._open_experiment_panel = Mock(return_value=True)
        engine._deploy_current_experiment_card = Mock(return_value=True)

        def reset(*, on_clicked):
            on_clicked()
            return True

        self.game.click_experiment_reset.side_effect = reset
        with (patch("autofdx.automation.monotonic", return_value=100.0),
              patch.object(self.state, "wait_input", side_effect=(InputCancelled(), None, None))):
            with self.assertRaises(InputCancelled):
                AutomationEngine._run_experiment_switch_bootstrap(engine)
            self.game.click_body_part.assert_not_called()
            self.assertTrue(AutomationEngine._run_experiment_switch_bootstrap(engine))
        self.game.click_experiment_reset.assert_called_once()
        self.game.click_body_part.assert_called_once_with(2)

    def test_reset_matches_before_hover_and_moves_cursor_away_after_release(self):
        window = Mock()
        window.denormalize_point.return_value = (215, 83)
        window.get_window_region.return_value = (-885, 3, 1280, 800)
        vision = Mock()
        vision.layout.points.return_value = [[0.86, 0.1]]
        game = GameActions(SimpleNamespace(data=self.config), self.state, window, vision)
        events = Mock()
        game._move_to = events.move
        # 悬停后图标高亮并出现提示，普通模板无法再次匹配。
        vision.match.side_effect = lambda _: None if events.move.called else (215, 83)
        events.attach_mock(vision.match, "match")
        with (patch("autofdx.actions._send_left_button", return_value=True) as mouse,
              patch.object(self.state, "wait_input")):
            events.attach_mock(mouse, "mouse")
            self.assertTrue(game.click_experiment_reset(on_clicked=events.clicked))
        self.assertEqual(events.mock_calls, [
            call.match(EXPERIMENT_RESET_TEMPLATE), call.move(215, 83),
            call.mouse(), call.mouse(up=True), call.clicked(), call.move(-245, 603),
        ])
        window.denormalize_point.assert_called_once_with([0.86, 0.1])

    def test_reset_does_not_click_without_panel_confirmation(self):
        window, vision = Mock(), Mock()
        window.denormalize_point.return_value = (215, 83)
        vision.layout.points.return_value = [[0.86, 0.1]]
        vision.match.return_value = None
        game = GameActions(SimpleNamespace(data=self.config), self.state, window, vision)
        game._move_to = Mock()
        on_clicked = Mock()

        with patch("autofdx.actions._send_left_button") as mouse:
            self.assertFalse(game.click_experiment_reset(on_clicked=on_clicked))
        vision.match.assert_called_once_with(EXPERIMENT_RESET_TEMPLATE)
        game._move_to.assert_not_called()
        mouse.assert_not_called()
        on_clicked.assert_not_called()

    def test_f1_releases_reset_and_records_the_click_once(self):
        window, vision = Mock(), Mock()
        window.denormalize_point.return_value = (215, 83)
        vision.layout.points.return_value = [[0.86, 0.1]]
        game = GameActions(SimpleNamespace(data=self.config), self.state, window, vision)
        game._move_to = Mock()
        on_clicked = Mock()

        def wait(seconds):
            if seconds == 0.035:
                self.state.emergency_pause("F1")
                raise InputCancelled()

        with (patch("autofdx.actions._send_left_button", return_value=True) as mouse,
              patch.object(self.state, "wait_input", side_effect=wait)):
            with self.assertRaises(InputCancelled):
                game.click_experiment_reset(on_clicked=on_clicked)
        mouse.assert_called_with(up=True)
        self.assertEqual(mouse.call_count, 2)
        on_clicked.assert_called_once_with()
        game._move_to.assert_called_once_with(215, 83)


if __name__ == "__main__":
    unittest.main()
