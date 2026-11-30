"""Desktop setup preserves user files and launches only the local workspace."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from littlebit_runtime import desktop


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "Project's files $safe"
        (self.root / "bin").mkdir(parents=True)
        (self.root / "bin/lmengine-desktop").write_text('#!/bin/sh\nprintf "opened:%s" "$1"\n')
        self.destination = Path(self.temp.name) / "My Desktop"
        self.patch = patch.object(desktop, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_launcher_quotes_path_and_forwards_arguments(self):
        path = desktop.install_launcher(self.destination)
        result = subprocess.run([str(path), "a b"], cwd="/", capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, "opened:a b")
        self.assertTrue(path.stat().st_mode & 0o100)
        self.assertEqual(desktop.install_launcher(self.destination), path)

    def test_unrelated_file_and_symlink_are_preserved(self):
        self.destination.mkdir()
        suffix = ".command" if desktop.sys.platform == "darwin" else ".sh"
        existing = self.destination / ("LMengine" + suffix)
        existing.write_text("user file")
        link = self.destination / ("LMengine-2" + suffix)
        link.symlink_to(existing)
        created = desktop.install_launcher(self.destination)
        self.assertEqual(created.name, "LMengine-3" + suffix)
        self.assertEqual(existing.read_text(), "user file")
        self.assertTrue(link.is_symlink())

    def test_selected_backend_is_preserved_in_shortcut(self):
        path = desktop.install_launcher(self.destination, backend="cpu")
        self.assertIn('--backend cpu "$@"', path.read_text())
        self.assertEqual(desktop.install_launcher(self.destination, backend="cpu"), path)

    def test_linux_desktop_entry_uses_terminal_and_quoted_companion(self):
        with patch.object(desktop.sys, "platform", "linux"):
            path = desktop.install_launcher(self.destination, backend="cpu")
            self.assertEqual(path.suffix, ".desktop")
            self.assertEqual(desktop.install_launcher(self.destination, backend="cpu"), path)
        content = path.read_text()
        self.assertIn("Terminal=true", content)
        self.assertIn('Exec=/bin/sh "', content)
        shell = path.with_suffix(".sh")
        self.assertTrue(shell.is_file())
        result = subprocess.run(["/bin/sh", str(shell)], capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, "opened:--backend")

    def test_linux_exec_escapes_field_codes_and_special_characters(self):
        value = desktop._desktop_argument('/tmp/space $file`100%".sh')
        self.assertIn("100%%", value)
        self.assertIn("\\\\$", value)
        self.assertIn('\\\\"', value)
        self.assertTrue(value.startswith('"') and value.endswith('"'))

    def test_windows_batch_preserves_backend_and_escapes_percent(self):
        with patch.object(desktop.sys, "platform", "win32"), \
             patch.object(desktop, "ROOT", self.root / "100% ready!"):
            path = desktop.install_launcher(self.destination, backend="cuda")
            self.assertEqual(path.suffix, ".cmd")
            self.assertEqual(desktop.install_launcher(self.destination, backend="cuda"), path)
        content = path.read_text()
        self.assertIn("100%% ready!", content)
        self.assertIn("DisableDelayedExpansion", content)
        self.assertIn("\\.venv\\Scripts\\python.exe", content)
        self.assertIn("--backend cuda %*", content)
        self.assertNotIn("call ", content.lower())

    def test_windows_executable_resolves_release_layout(self):
        from littlebit_runtime.cli import native_binary
        binary = self.root / "build/cuda/bin/Release/llama-server.exe"
        binary.parent.mkdir(parents=True)
        binary.touch()
        with patch("littlebit_runtime.cli.platform.system", return_value="Windows"):
            self.assertEqual(native_binary("cuda", "llama-server", self.root), binary)

    def test_missing_project_has_clear_error(self):
        path = desktop.install_launcher(self.destination)
        (self.root / "bin/lmengine-desktop").unlink()
        result = subprocess.run([str(path)], stdin=subprocess.DEVNULL, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("moved or is missing", result.stderr)

    def test_existing_workspace_is_reused_without_new_process(self):
        with patch.object(desktop, "is_lmengine", return_value=True), \
             patch.object(desktop.subprocess, "Popen") as process, \
             patch.object(desktop.webbrowser, "open") as browser:
            self.assertEqual(desktop.launch(port=8989), 0)
            process.assert_not_called()
            browser.assert_called_once_with("http://127.0.0.1:8989")

    def test_failed_start_is_reported_and_no_browser_opens(self):
        with patch.object(desktop, "is_lmengine", return_value=False), \
             patch.object(desktop.socket, "socket") as sock, \
             patch.object(desktop.subprocess, "Popen") as process, \
             patch.object(desktop.webbrowser, "open") as browser:
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            process.return_value.poll.return_value = 1
            with self.assertRaisesRegex(ValueError, "could not start"):
                desktop.launch()
            browser.assert_not_called()

    def test_unrelated_listener_is_not_reused_or_stopped(self):
        with patch.object(desktop, "is_lmengine", return_value=False), \
             patch.object(desktop.socket, "socket") as sock, \
             patch.object(desktop.subprocess, "Popen") as process:
            sock.return_value.__enter__.return_value.connect_ex.return_value = 0
            with self.assertRaisesRegex(ValueError, "another app"):
                desktop.launch()
            process.assert_not_called()

    def test_readiness_checks_both_identity_and_inventory(self):
        class ReadyHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"models": [], "status": "idle"}).encode()
                                 if self.path == "/api/models" else b"<title>LMengine</title>")
            def log_message(self, *_):
                pass
        with ThreadingHTTPServer(("127.0.0.1", 0), ReadyHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                self.assertTrue(desktop.is_lmengine(f"http://127.0.0.1:{server.server_port}"))
            finally:
                server.shutdown()
                thread.join()
