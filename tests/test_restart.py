import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock, call, patch

import fallen_doll


class RestartTests(unittest.TestCase):
    def test_only_restart_starts_a_new_process_after_worker_and_hotkey_cleanup(self):
        for restart_requested in (False, True):
            with self.subTest(restart_requested=restart_requested), patch.multiple(
                fallen_doll, ConfigStore=DEFAULT, WindowService=DEFAULT, VisionService=DEFAULT,
                GameActions=DEFAULT, AutomationEngine=DEFAULT, launch_floating_window=DEFAULT,
                _release_keyboard_hooks_safely=DEFAULT, _relaunch=DEFAULT,
            ) as stubs:
                lifecycle = Mock()
                lifecycle.worker.is_alive.return_value = False
                window = stubs["launch_floating_window"]
                window.return_value = restart_requested
                lifecycle.attach_mock(window, "window")
                lifecycle.attach_mock(stubs["_release_keyboard_hooks_safely"], "unhook")
                lifecycle.attach_mock(stubs["_relaunch"], "relaunch")

                with (patch.object(fallen_doll.threading, "Thread", return_value=lifecycle.worker),
                      patch.object(fallen_doll.atexit, "register")):
                    fallen_doll.main()

                state = window.call_args.args[1]
                self.assertTrue(state.stop_requested)
                expected = [
                    call.worker.start(), call.window(*window.call_args.args, **window.call_args.kwargs),
                    call.worker.join(timeout=5.0), call.unhook(), call.worker.is_alive(),
                ]
                if restart_requested:
                    expected.append(call.relaunch())
                self.assertEqual(lifecycle.mock_calls, expected)

    def test_relaunch_uses_current_python_and_entry_in_paths_with_spaces_and_unicode(self):
        with TemporaryDirectory() as tmp:
            entry = Path(tmp) / "新安装 目录" / "fallen_doll.py"
            scripts = Path(tmp) / "用户虚拟 环境" / "Scripts"
            scripts.mkdir(parents=True)
            python = scripts / "python.exe"
            python.touch()
            with (patch.object(fallen_doll, "__file__", str(entry)),
                  patch.object(fallen_doll.sys, "executable", str(scripts / "pythonw.exe")),
                  patch.object(fallen_doll.sys, "argv", ["relative startup.py", "额外 参数", "--show-console"]),
                  patch.object(fallen_doll.subprocess, "Popen") as start):
                fallen_doll._relaunch()
            start.assert_called_once_with(
                [str(python), "-u", str(entry.resolve()), "额外 参数", "--show-console"],
                cwd=entry.resolve().parent,
                creationflags=getattr(fallen_doll.subprocess, "CREATE_NEW_CONSOLE", 0),
            )

    def test_explicit_console_is_not_hidden_at_startup(self):
        windows_api = Mock()
        windows_api.kernel32.GetConsoleWindow.return_value = 123
        with (patch.object(fallen_doll, "os", SimpleNamespace(name="nt")),
              patch.object(fallen_doll.ctypes, "windll", windows_api, create=True)):
            with patch.object(fallen_doll.sys, "argv", ["fallen_doll.py", "--show-console"]):
                fallen_doll.hide_console_window_if_needed()
            windows_api.kernel32.GetConsoleWindow.assert_not_called()
            with patch.object(fallen_doll.sys, "argv", ["fallen_doll.py"]):
                fallen_doll.hide_console_window_if_needed()
            windows_api.user32.ShowWindow.assert_called_once_with(123, 0)

    def test_quick_edit_is_disabled_only_for_the_log_console(self):
        windows_api = Mock()
        with (patch.object(fallen_doll, "os", SimpleNamespace(name="nt")),
              patch.object(fallen_doll.ctypes, "WinDLL", return_value=windows_api, create=True) as load):
            with patch.object(fallen_doll.sys, "argv", ["fallen_doll.py"]):
                fallen_doll.prepare_log_console()
            load.assert_not_called()

            def read_mode(_handle, out):
                out._obj.value = fallen_doll.ENABLE_QUICK_EDIT_MODE | 0x0005
                return True

            windows_api.GetStdHandle.return_value = 123
            windows_api.GetConsoleMode.side_effect = read_mode
            with patch.object(fallen_doll.sys, "argv", ["fallen_doll.py", "--show-console"]):
                fallen_doll.prepare_log_console()
            windows_api.SetConsoleMode.assert_called_once_with(123, fallen_doll.ENABLE_EXTENDED_FLAGS | 0x0005)
            windows_api.SetConsoleTitleW.assert_called_once_with("autoFDX 运行日志")

    @unittest.skipUnless(os.name == "nt", "requires a Windows console")
    def test_relaunch_child_disables_quick_edit_in_the_new_console(self):
        workspace = str(Path(fallen_doll.__file__).resolve().parent)
        with TemporaryDirectory(prefix="autoFDX 控制台测试 ") as tmp:
            project = Path(tmp)
            entry = project / "本地入口.py"
            entry.write_text(
                "import sys, ctypes\nfrom ctypes import wintypes\nfrom pathlib import Path\n"
                f"sys.path.insert(0, {workspace!r})\n"
                "from fallen_doll import prepare_log_console\n"
                "k = ctypes.WinDLL('kernel32', use_last_error=True)\n"
                "k.GetStdHandle.argtypes = (wintypes.DWORD,)\n"
                "k.GetStdHandle.restype = wintypes.HANDLE\n"
                "k.GetConsoleMode.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))\n"
                "k.SetConsoleMode.argtypes = (wintypes.HANDLE, wintypes.DWORD)\n"
                "h = k.GetStdHandle(-10)\n"
                "mode = wintypes.DWORD()\n"
                "assert k.GetConsoleMode(h, ctypes.byref(mode))\n"
                "assert k.SetConsoleMode(h, mode.value | 0xC0)\n"
                "prepare_log_console()\n"
                "assert k.GetConsoleMode(h, ctypes.byref(mode))\n"
                "assert not mode.value & 0x40\n"
                "print('autoFDX log console ready', flush=True)\n"
                "Path('ready.txt').write_text('ok', encoding='utf-8')\n",
                encoding="utf-8",
            )
            popen = fallen_doll.subprocess.Popen

            def start_and_wait(*args, **kwargs):
                with popen(*args, **kwargs) as child:
                    self.assertEqual(child.wait(timeout=15), 0)

            with (patch.object(fallen_doll, "__file__", str(entry)),
                  patch.object(fallen_doll.sys, "argv", ["old entry.py"]),
                  patch.object(fallen_doll.subprocess, "Popen", side_effect=start_and_wait)):
                fallen_doll._relaunch()
            self.assertEqual((project / "ready.txt").read_text(encoding="utf-8"), "ok")

    def test_relaunch_runs_new_process_in_project_directory(self):
        with TemporaryDirectory(prefix="autoFDX 路径测试 ") as tmp:
            project = Path(tmp)
            entry = project / "本地入口.py"
            entry.write_text(
                "import json, sys\nfrom pathlib import Path\n"
                "Path('result.txt').write_text(json.dumps([sys.argv[1:], sys.stdout.isatty()]), encoding='utf-8')\n",
                encoding="utf-8",
            )
            popen = fallen_doll.subprocess.Popen

            def start_and_wait(*args, **kwargs):
                with popen(*args, **kwargs) as child:
                    self.assertEqual(child.wait(timeout=10), 0)

            with (patch.object(fallen_doll, "__file__", str(entry)),
                  patch.object(fallen_doll.sys, "argv", ["old entry.py", "新进程 已启动"]),
                  patch.object(fallen_doll.subprocess, "Popen", side_effect=start_and_wait)):
                fallen_doll._relaunch()
            args, has_console = json.loads((project / "result.txt").read_text(encoding="utf-8"))
            self.assertEqual(args, ["新进程 已启动", "--show-console"])
            if os.name == "nt":
                self.assertTrue(has_console)

    def test_relaunch_reports_process_start_failure(self):
        with (patch.object(fallen_doll.subprocess, "Popen", side_effect=OSError("test failure")),
              patch.object(fallen_doll.logging, "exception") as log,
              patch.object(fallen_doll.messagebox, "showerror") as show):
            fallen_doll._relaunch()
        log.assert_called_once()
        self.assertIn("test failure", show.call_args.args[1])
