import unittest
from unittest.mock import patch

from autofdx import log_codes as C
from autofdx import run_log


class RunLogTests(unittest.TestCase):
    def test_deployment_logs_explain_button_detection_results(self):
        with patch.object(run_log, "_ts", return_value="2026-12-30 20:29:08"), patch("builtins.print") as output:
            run_log.log(C.DP001, ws=2.0, mode="start_recover")
            run_log.log(C.DP003, reason="no_start", ws=2.0)
            run_log.log(C.MV002, reason="start_no_recover", ws=10.0)
        lines = [call.args[0] for call in output.call_args_list]
        self.assertIn("模式：同时识别「开始」和「恢复体力」", lines[0])
        self.assertEqual(lines[1], "\n[2026-12-30 20:29:08] 未确认部署成功（DP003）｜未识别到「开始」按钮；检测时限：2 秒")
        self.assertEqual(lines[2], "\n[2026-12-30 20:29:08] 移动视角部署（MV002）｜识别到「开始」，未识别到「恢复体力」按钮；检测时限：10 秒")

    def test_hotkeys_and_calibration_have_event_specific_labels(self):
        with patch("builtins.print") as output:
            run_log.log(C.HK001, action="pause")
            run_log.log(C.HK005, action="show", n=4)
            run_log.log(C.EX004, reason="all_done", ws=5)
        lines = [call.args[0] for call in output.call_args_list]
        self.assertIn("F1 急停（HK001）｜已停止脚本输入", lines[0])
        self.assertIn("显示选中的标定区域；选择项数：4", lines[1])
        self.assertIn("身体部位编号：5", lines[2])
        self.assertNotIn("5 秒", lines[2])

    def test_debug_switch_and_unknown_values_preserve_diagnostics(self):
        with patch("builtins.print") as output:
            run_log.log_debug(False, C.TM001, tpl="start")
            output.assert_not_called()
            run_log.log_debug(True, C.TM001, tpl="start", at=(120, None), extra="one\ntwo")
        line = output.call_args.args[0]
        self.assertIn("模板：开始按钮", line)
        self.assertIn("匹配位置：[120，—]", line)
        self.assertIn(r"extra：one\ntwo", line)


if __name__ == "__main__":
    unittest.main()
