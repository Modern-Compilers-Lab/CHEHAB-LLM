from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

from adapter.process import ProcessRunner
import adapter.process as process_mod


class _FakeProc:
    def __init__(self) -> None:
        self.pid = 99999
        self.returncode = 0
        self.stdout = io.BytesIO(b"")
        self.stderr = io.BytesIO(b"")

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        return "", ""

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15

    def kill(self) -> None:
        self.returncode = -9


def test_process_runner_starts_new_process_group(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_popen(*args, **kwargs):
        captured.update(kwargs)
        return _FakeProc()

    monkeypatch.setattr(process_mod.subprocess, "Popen", fake_popen)

    runner = ProcessRunner()
    runner.run(command=["echo", "ok"], cwd=tmp_path, timeout_seconds=10, check=False)

    if os.name == "posix":
        assert captured.get("start_new_session") is True
    elif os.name == "nt" and hasattr(process_mod.subprocess, "CREATE_NEW_PROCESS_GROUP"):
        assert captured.get("creationflags") == process_mod.subprocess.CREATE_NEW_PROCESS_GROUP
