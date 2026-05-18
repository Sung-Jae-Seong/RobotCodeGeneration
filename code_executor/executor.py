import ast
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path


TOOL_ROOT = Path(__file__).resolve().parent / ".wrapper_tools"
RUFF_TARGET = TOOL_ROOT / "ruff"
RUFF_BIN = RUFF_TARGET / "bin" / "ruff"
PYRIGHT_PREFIX = TOOL_ROOT / "pyright"
PYRIGHT_BIN = PYRIGHT_PREFIX / "node_modules" / ".bin" / "pyright"
CHECK_TIMEOUT_SEC = 30
INSTALL_TIMEOUT_SEC = 300


class CodeExecutor:
    def extract_python_code(self, raw_output):
        if raw_output is None:
            return ""

        text = str(raw_output).replace("\r\n", "\n").replace("\r", "\n")
        fences = self._find_fenced_blocks(text)

        for language, code in fences:
            if self._is_python_language(language):
                return self._clean_code_candidate(code)

        for language, code in fences:
            if language.strip() == "":
                return self._clean_code_candidate(code)

        for _, code in fences:
            cleaned = self._clean_code_candidate(code)
            if cleaned:
                return cleaned

        return self._clean_code_candidate(self._extract_code_from_text(text))

    def run(self, raw_output, check_code=None, on_output=None, timeout_sec=10, input_data=None):
        extracted_code = self.extract_python_code(raw_output)
        candidate_source = extracted_code
        if check_code:
            candidate_source = f"{candidate_source}\n\n{check_code}"

        result = {
            "passed": False,
            "extracted_code": extracted_code,
            "checks": {},
            "execution": {"status": "skipped"},
            "tool_versions": {},
        }

        ast_check = self._check_ast(candidate_source)
        result["checks"]["ast"] = ast_check
        if ast_check["status"] != "passed":
            return result

        with tempfile.TemporaryDirectory(prefix="llm_python_") as temp_dir:
            temp_path = Path(temp_dir)
            candidate_path = temp_path / "candidate.py"
            runner_path = temp_path / "runner.py"
            candidate_path.write_text(candidate_source, encoding="utf-8")
            runner_path.write_text(self._runner_source(), encoding="utf-8")

            try:
                ruff_command, ruff_version = self._ensure_ruff()
            except RuntimeError as exc:
                result["checks"]["ruff"] = self._tool_error_check(exc)
                return result
            result["tool_versions"]["ruff"] = ruff_version
            ruff_check = self._run_check(
                [*ruff_command, "check", "--isolated", "--select", "E9,F821,F822,F823", str(candidate_path)],
                temp_path,
            )
            result["checks"]["ruff"] = ruff_check
            if ruff_check["status"] != "passed":
                return result

            try:
                pyright_command, pyright_version = self._ensure_pyright()
            except RuntimeError as exc:
                result["checks"]["pyright"] = self._tool_error_check(exc)
                return result
            result["tool_versions"]["pyright"] = pyright_version
            pyright_check = self._run_check([*pyright_command, "--outputjson", str(candidate_path)], temp_path)
            result["checks"]["pyright"] = pyright_check
            if pyright_check["status"] != "passed":
                return result

            execution = self._run_python_file(runner_path, temp_path, timeout_sec, on_output, input_data)
            result["execution"] = execution
            result["passed"] = execution["status"] == "passed"
            return result

    def _find_fenced_blocks(self, text):
        pattern = re.compile(r"```[ \t]*([A-Za-z0-9_.+-]*)[^\n]*\n?(.*?)(?:```|$)", re.DOTALL)
        return [(match.group(1).lower(), match.group(2)) for match in pattern.finditer(text)]

    def _is_python_language(self, language):
        language = language.lower().strip()
        return language in {"python", "py"} or language.startswith("python")

    def _clean_code_candidate(self, code):
        candidate = code.replace("\r\n", "\n").replace("\r", "\n").strip()
        candidate = re.sub(r"^```[^\n]*\n?", "", candidate).strip()
        candidate = re.sub(r"\n?```\s*$", "", candidate).strip()
        lines = candidate.splitlines()

        if lines and lines[0].strip().lower() in {"python", "py"}:
            lines.pop(0)

        return self._parseable_prefix("\n".join(lines).strip())

    def _extract_code_from_text(self, text):
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if self._looks_like_code_start(line):
                return "\n".join(lines[index:])
        return text.strip()

    def _looks_like_code_start(self, line):
        stripped = line.strip()
        return bool(stripped) and (
            stripped.startswith(("def ", "async def ", "class ", "import ", "from ", "@"))
            or stripped.startswith(("print(", "assert ", "if __name__", "try:", "with ", "for ", "while "))
            or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*(=|:|\(|\[)", stripped) is not None
        )

    def _parseable_prefix(self, candidate):
        if not candidate:
            return ""

        if self._can_parse(candidate):
            return candidate

        lines = candidate.splitlines()
        for end in range(len(lines) - 1, 0, -1):
            prefix = "\n".join(lines[:end]).rstrip()
            if prefix and self._can_parse(prefix):
                return prefix

        return candidate

    def _can_parse(self, source):
        try:
            ast.parse(source, filename="candidate.py")
        except SyntaxError:
            return False
        return True

    def _check_ast(self, source):
        started = time.monotonic()
        try:
            ast.parse(source, filename="candidate.py")
        except SyntaxError as exc:
            return {
                "status": "failed",
                "returncode": 1,
                "stdout": "",
                "stderr": "".join(traceback.format_exception_only(type(exc), exc)),
                "elapsed_sec": round(time.monotonic() - started, 6),
            }

        return {
            "status": "passed",
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "elapsed_sec": round(time.monotonic() - started, 6),
        }

    def _run_check(self, command, cwd):
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=str(cwd),
                text=True,
                capture_output=True,
                timeout=CHECK_TIMEOUT_SEC,
            )
            return {
                "status": "passed" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "elapsed_sec": round(time.monotonic() - started, 6),
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "returncode": None,
                "stdout": self._decode_timeout_output(exc.stdout),
                "stderr": self._decode_timeout_output(exc.stderr),
                "elapsed_sec": round(time.monotonic() - started, 6),
            }
        except OSError as exc:
            return {
                "status": "tool_error",
                "returncode": None,
                "stdout": "",
                "stderr": str(exc),
                "elapsed_sec": round(time.monotonic() - started, 6),
            }

    def _tool_error_check(self, exc):
        return {
            "status": "tool_error",
            "returncode": None,
            "stdout": "",
            "stderr": str(exc),
            "elapsed_sec": 0,
        }

    def _ensure_ruff(self):
        command = [str(RUFF_BIN)]
        if self._tool_available(command):
            return command, self._tool_version(command)

        RUFF_TARGET.mkdir(parents=True, exist_ok=True)
        self._install_tool(
            [sys.executable, "-m", "pip", "install", "--upgrade", "--target", str(RUFF_TARGET), "ruff"],
            "ruff",
        )
        if not self._tool_available(command):
            raise RuntimeError("ruff was installed but could not be executed")
        return command, self._tool_version(command)

    def _ensure_pyright(self):
        command = [str(PYRIGHT_BIN)]
        if self._tool_available(command):
            return command, self._tool_version(command)

        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError("pyright is not installed and npm was not found")

        PYRIGHT_PREFIX.mkdir(parents=True, exist_ok=True)
        self._install_tool([npm, "install", "--prefix", str(PYRIGHT_PREFIX), "pyright"], "pyright")
        if not self._tool_available(command):
            raise RuntimeError("pyright was installed but could not be executed")
        return command, self._tool_version(command)

    def _install_tool(self, command, name):
        try:
            completed = subprocess.run(
                command,
                text=True,
                capture_output=True,
                timeout=INSTALL_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = self._decode_timeout_output(exc.stdout)
            stderr = self._decode_timeout_output(exc.stderr)
            raise RuntimeError(f"Timed out while installing {name}\n{stdout}{stderr}") from exc

        if completed.returncode != 0:
            raise RuntimeError(
                f"Failed to install {name}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )

    def _tool_available(self, command):
        completed = self._run_version_command(command)
        return completed is not None and completed.returncode == 0

    def _tool_version(self, command):
        completed = self._run_version_command(command)
        if completed is None:
            return "unavailable"

        output = (completed.stdout or completed.stderr).strip()
        return output if completed.returncode == 0 else f"unavailable: {output}"

    def _run_version_command(self, command):
        try:
            return subprocess.run(
                [*command, "--version"],
                text=True,
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    def _run_python_file(self, path, cwd, timeout_sec, on_output, input_data):
        started = time.monotonic()
        stdin_text = self._normalize_input_data(input_data)
        process = subprocess.Popen(
            [sys.executable, "-u", str(path)],
            cwd=str(cwd),
            text=True,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        callback_errors: list[str] = []

        stdout_thread = threading.Thread(
            target=self._read_stream,
            args=("stdout", process.stdout, stdout_lines, on_output, callback_errors),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=self._read_stream,
            args=("stderr", process.stderr, stderr_lines, on_output, callback_errors),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()

        if process.stdin is not None:
            try:
                process.stdin.write(stdin_text)
                process.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass

        timed_out = False
        try:
            returncode = process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            returncode = process.wait()

        stdout_thread.join(timeout=1)
        stderr_thread.join(timeout=1)

        status = "timeout" if timed_out else "passed" if returncode == 0 else "failed"
        execution = {
            "status": status,
            "returncode": returncode,
            "stdout": "".join(stdout_lines),
            "stderr": "".join(stderr_lines),
            "elapsed_sec": round(time.monotonic() - started, 6),
            "timed_out": timed_out,
        }
        if callback_errors:
            execution["callback_errors"] = callback_errors
        return execution

    def _read_stream(self, stream_name, stream, output_lines, on_output, callback_errors):
        if stream is None:
            return

        for line in iter(stream.readline, ""):
            output_lines.append(line)
            if on_output is not None:
                try:
                    on_output(stream_name, line[:-1] if line.endswith("\n") else line)
                except Exception as exc:
                    callback_errors.append(repr(exc))
        stream.close()

    def _normalize_input_data(self, input_data):
        if input_data is None:
            return None
        if isinstance(input_data, bytes):
            return input_data.decode(errors="replace")
        return str(input_data)

    def _runner_source(self):
        return '''import pathlib
import sys
import traceback

candidate_path = pathlib.Path(__file__).with_name("candidate.py")
source = candidate_path.read_text(encoding="utf-8")
namespace = {"__name__": "__main__", "__file__": str(candidate_path)}

try:
    compiled = compile(source, str(candidate_path), "exec")
    exec(compiled, namespace)
except SystemExit:
    raise
except BaseException:
    traceback.print_exc()
    sys.exit(1)
'''

    def _decode_timeout_output(self, output):
        if output is None:
            return ""
        return output.decode(errors="replace") if isinstance(output, bytes) else output


def extract_python_code(raw_output):
    return CodeExecutor().extract_python_code(raw_output)


def run_llm_python(raw_output, check_code=None, on_output=None, timeout_sec=10, input_data=None):
    return CodeExecutor().run(
        raw_output,
        check_code=check_code,
        on_output=on_output,
        timeout_sec=timeout_sec,
        input_data=input_data,
    )
