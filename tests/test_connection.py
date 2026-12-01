"""VS Code startup and optional client-side SSH forwarding."""
import contextlib
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from axis_calibration import web_server


class TunnelLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.script = self.root/"run.sh"
        source = Path(__file__).resolve().parents[1]/"run.sh"
        shutil.copyfile(str(source), str(self.script))
        # Deliberately unusable Python settings must not affect tunnel mode.
        (self.root/"axis-tool.local.json").write_text("not valid JSON")
        binary = self.root/"bin with spaces"
        binary.mkdir()
        ssh = binary/"ssh"
        ssh.write_text("#!"+sys.executable+"\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
        ssh.chmod(0o755)
        code = binary/"code"
        shutil.copyfile(str(ssh), str(code))
        code.chmod(0o755)
        self.env = dict(os.environ, PATH=str(binary)+os.pathsep+os.environ["PATH"],
                        AXIS_TOOL_PYTHON=str(self.root/"missing-python"))
        self.env.pop("SSH_CONNECTION", None)
        self.env.pop("SSH_TTY", None)

    def tearDown(self):
        self.temporary.cleanup()

    def launch(self, *args):
        return subprocess.run(["bash", str(self.script), "tunnel"]+list(args),
                              env=self.env, cwd=str(self.root), capture_output=True, text=True)

    def test_standalone_script_executes_loopback_forward_without_project_or_python(self):
        result = self.launch("my-server")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(args[-1], "my-server")
        self.assertEqual(args[args.index("-L")+1], "127.0.0.1:18080:127.0.0.1:18080")
        for option in ("ExitOnForwardFailure=yes", "ServerAliveInterval=30", "ServerAliveCountMax=3"):
            self.assertIn(option, args)
        self.assertIn("-N", args)

    def test_custom_ports_and_ssh_arguments_keep_their_boundaries(self):
        key = str(self.root/"key with spaces $(touch unexpected)")
        result = self.launch("user@server", "--port", "8766", "--local-port", "18766",
                             "--ssh-port", "2222", "--", "-J", "jump-host", "-i", key)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(args[args.index("-L")+1], "127.0.0.1:18766:127.0.0.1:8766")
        self.assertEqual(args[args.index("-p")+1], "2222")
        self.assertEqual(args[-5:], ["-J", "jump-host", "-i", key, "user@server"])
        self.assertIn("http://127.0.0.1:18766", result.stdout)
        self.assertFalse((self.root/"unexpected").exists())

    def test_remote_terminal_is_rejected_but_print_mode_does_not_connect(self):
        self.env["SSH_CONNECTION"] = "192.0.2.1 40000 192.0.2.2 22"
        result = self.launch("my-server")
        self.assertEqual(result.returncode, 2)
        self.assertIn("本地终端", result.stderr)
        printed = self.launch("my-server", "--port", "18765", "--print")
        self.assertEqual(printed.returncode, 0, printed.stderr)
        args = shlex.split(printed.stdout)
        self.assertEqual(args[0], "ssh")
        self.assertEqual(args[args.index("-L")+1], "127.0.0.1:18765:127.0.0.1:18765")
        self.assertEqual(args[-1], "my-server")

    def test_invalid_input_never_invokes_ssh(self):
        for args in ((), ("server", "--port", "0"), ("server", "--port", "65536"),
                     ("server", "--local-port", "abc"), ("server", "--ssh-port"),
                     ("server", "other-server"), ("--unknown",)):
            with self.subTest(args=args):
                result = self.launch(*args)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)

    def test_open_uses_existing_vscode_session_with_the_requested_port(self):
        self.env["VSCODE_IPC_HOOK_CLI"] = "existing-vscode-session"
        self.env["SSH_CONNECTION"] = "192.0.2.1 40000 192.0.2.2 22"
        for options, port in (([], 18080), (["--port", "18765"], 18765)):
            with self.subTest(options=options):
                result = subprocess.run(["bash", str(self.script), "open"]+options,
                                        env=self.env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout.splitlines()[-1]),
                                 ["--openExternal", "http://127.0.0.1:%d" % port])

    def test_open_without_vscode_or_with_invalid_port_is_actionable(self):
        self.env.pop("VSCODE_IPC_HOOK_CLI", None)
        for options in ([], ["--port", "0"], ["--port", "65536"], ["--port", "abc"], ["--port"]):
            with self.subTest(options=options):
                result = subprocess.run(["bash", str(self.script), "open"]+options,
                                        env=self.env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertTrue(result.stderr)


class VscodeStartupTests(unittest.TestCase):
    def test_missing_vscode_session_has_actionable_error(self):
        with patch.dict(os.environ, {"VSCODE_IPC_HOOK_CLI": ""}), \
                self.assertRaisesRegex(ValueError, "VS Code Remote SSH"):
            web_server.vscode_browser_command()

    def test_browser_request_uses_current_vscode_client(self):
        with patch.object(web_server, "vscode_browser_command", return_value="/example/bin/code"), \
                patch.object(web_server.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"", b"")) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(web_server.open_vscode_browser("http://127.0.0.1:18765"))
        self.assertEqual(run.call_args[0][0],
                         ["/example/bin/code", "--openExternal", "http://127.0.0.1:18765"])
        self.assertEqual(run.call_args[1]["timeout"], 10)

    def test_stale_vscode_session_is_rejected_before_startup(self):
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(os.environ, {"VSCODE_IPC_HOOK_CLI": str(Path(temporary)/"missing.sock")}), \
                patch.object(web_server.shutil, "which", return_value="code"), \
                self.assertRaisesRegex(ValueError, "已失效"):
            web_server.vscode_browser_command()

    def test_zero_exit_code_with_ipc_error_is_not_reported_as_a_success(self):
        result = subprocess.CompletedProcess([], 0, b"", b"Error when invoking the open external command")
        with patch.object(web_server, "vscode_browser_command", return_value="code"), \
                patch.object(web_server.subprocess, "run", return_value=result), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertFalse(web_server.open_vscode_browser("http://127.0.0.1:8765"))
        self.assertIn("Ports", output.getvalue())

    def test_browser_failure_is_reported_without_stopping_the_service(self):
        with patch.object(web_server, "vscode_browser_command", return_value="code"), \
                patch.object(web_server.subprocess, "run", side_effect=subprocess.TimeoutExpired("code", 10)), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertFalse(web_server.open_vscode_browser("http://127.0.0.1:8765"))
        self.assertIn("Ports", output.getvalue())

    def test_open_request_can_reach_the_started_http_service(self):
        server = web_server.create_server(object(), port=0)
        errors = []
        finished = threading.Event()

        def request(url):
            try:
                parsed = urlsplit(url)
                connection = HTTPConnection(parsed.hostname, parsed.port, timeout=3)
                try:
                    connection.request("GET", "/")
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertIn(b"sp-canvas", response.read())
                finally:
                    connection.close()
            except Exception as error:
                errors.append(error)
            finally:
                server.shutdown()
                finished.set()

        with patch.object(web_server, "vscode_browser_command", return_value="code"), \
                patch.object(web_server, "create_server", return_value=server), \
                patch.object(web_server, "open_vscode_browser", side_effect=request) as open_browser, \
                contextlib.redirect_stdout(io.StringIO()):
            web_server.serve(object(), port=0, open_browser=True)
        self.assertTrue(finished.wait(3))
        self.assertEqual(errors, [])
        open_browser.assert_called_once_with("http://127.0.0.1:%d" % server.server_address[1])

    def test_bind_failure_does_not_open_a_browser(self):
        with patch.object(web_server, "vscode_browser_command", return_value="code"), \
                patch.object(web_server, "create_server", side_effect=ValueError("port occupied")), \
                patch.object(web_server, "open_vscode_browser") as open_browser, \
                self.assertRaisesRegex(ValueError, "port occupied"):
            web_server.serve(object(), open_browser=True)
        open_browser.assert_not_called()


if __name__ == "__main__":
    unittest.main()
