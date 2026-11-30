"""Check Windows setup orchestration without installing packages on the host."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import setup_windows


class WindowsSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "Windows project with spaces"
        self.python = self.root / ".venv/Scripts/python.exe"
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        for target, value in (("setup_windows.ROOT", self.root),
                              ("setup_windows.sys.platform", "win32")):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_launcher_only_skips_build_and_install(self):
        destination = self.root / "Desktop"
        with patch("setup_windows.subprocess.run") as run, \
             patch("littlebit_runtime.desktop.install_launcher") as install:
            setup_windows.main(["--launcher-only", "--backend", "cpu", "--desktop-dir", str(destination)])
            run.assert_not_called()
            install.assert_called_once_with(destination, "cpu")
            self.assertTrue((self.root / "models").is_dir())

    def test_full_setup_fetches_sources_installs_dependencies_and_builds(self):
        with patch("setup_windows.shutil.which", side_effect=lambda name: name + ".exe"), \
             patch("setup_windows.subprocess.run") as run, \
             patch("littlebit_runtime.desktop.default_desktop", return_value=self.root / "Desktop"), \
             patch("littlebit_runtime.desktop.install_launcher") as install:
            setup_windows.main(["--backend", "cuda"])
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0], [str(self.python), "littlebit_runtime/cli.py", "setup"])
        self.assertIn("requirements.txt", commands[1])
        self.assertEqual(commands[2][-3:], ["build", "--backend", "cuda"])
        self.assertTrue(all(call.kwargs["cwd"] == self.root for call in run.call_args_list))
        install.assert_called_once_with(self.root / "Desktop", "cuda")

    def test_missing_compiler_stops_before_downloading_or_building(self):
        with patch("setup_windows.shutil.which", side_effect=lambda name: None if name == "cl" else name), \
             patch("setup_windows.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "Visual Studio Build Tools"):
                setup_windows.main(["--backend", "cpu"])
            run.assert_not_called()
