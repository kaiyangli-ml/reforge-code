#!/usr/bin/env python3
"""Thin subprocess runner for REFORGE Llama eval wrappers."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from .artifacts import format_index, index_test_artifacts, index_val_artifacts
from .score_parser import parse_test_score, parse_val_score


@dataclass(frozen=True)
class CommandResult:
    """Result of a finished subprocess."""

    returncode: int
    stdout: str
    stderr: str


def run_cmd(
    cmd: list[str],
    env: Mapping[str, str],
    cwd: Path,
    *,
    stream_output: bool = False,
    stream_prefix: str = "",
) -> CommandResult:
    """Run ``cmd`` from ``cwd`` with either captured or streamed output."""

    if not stream_output:
        proc = subprocess.run(cmd, cwd=str(cwd), env=dict(env), text=True, capture_output=True)
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")

    out_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=dict(env),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        out_lines.append(line)
        print(f"{stream_prefix}{line.rstrip()}", flush=True)
    rc = proc.wait()
    return CommandResult(returncode=rc, stdout="".join(out_lines), stderr="")


class EvalShellRunner:
    """Run release eval shell entry points and load aggregate scores."""

    VALID_SH_REL = ("scripts", "eval", "valid.sh")
    TEST_SH_REL = ("scripts", "eval", "test.sh")

    def __init__(
        self,
        repo_root: Path,
        *,
        parse_val_score_fn: Callable[[Path], dict] = parse_val_score,
        parse_test_score_fn: Callable[[Path], dict] = parse_test_score,
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._parse_val_score_fn = parse_val_score_fn
        self._parse_test_score_fn = parse_test_score_fn

    @property
    def repo_root(self) -> Path:
        return self._repo_root

    def _script_path(self, parts: tuple[str, ...]) -> Path:
        return self._repo_root.joinpath(*parts)

    def run_valid_all(
        self,
        env: Mapping[str, str],
        *,
        stream_output: bool = False,
        stream_prefix: str = "",
    ) -> CommandResult:
        script = self._script_path(self.VALID_SH_REL)
        cmd = ["bash", str(script), "all"]
        model_path = str(env.get("MODEL_PATH", ""))
        print(f"[eval][val] start | model_path={model_path} | cmd={' '.join(cmd)}", flush=True)
        res = run_cmd(cmd, env=env, cwd=self._repo_root, stream_output=stream_output, stream_prefix=stream_prefix)
        print(f"[eval][val] done | rc={res.returncode} | model_path={model_path}", flush=True)
        return res

    def run_test_all(
        self,
        env: Mapping[str, str],
        *,
        stream_output: bool = False,
        stream_prefix: str = "",
    ) -> CommandResult:
        script = self._script_path(self.TEST_SH_REL)
        cmd = ["bash", str(script), "all"]
        model_path = str(env.get("MODEL_PATH", ""))
        print(f"[eval][test] start | model_path={model_path} | cmd={' '.join(cmd)}", flush=True)
        res = run_cmd(cmd, env=env, cwd=self._repo_root, stream_output=stream_output, stream_prefix=stream_prefix)
        print(f"[eval][test] done | rc={res.returncode} | model_path={model_path}", flush=True)
        return res

    def load_val_final_score(self, model_path: Path | str) -> dict:
        mp = Path(model_path)
        print(f"[parser] val start | model_path={mp}", flush=True)
        print(f"[parser] val artifacts | {format_index(index_val_artifacts(mp))}", flush=True)
        payload = self._parse_val_score_fn(mp)
        print(f"[parser] val done | final={payload['aggregate_scores']['final_score']}", flush=True)
        return payload

    def load_test_final_score(self, model_path: Path | str) -> dict:
        mp = Path(model_path)
        print(f"[parser] test start | model_path={mp}", flush=True)
        print(f"[parser] test artifacts | {format_index(index_test_artifacts(mp))}", flush=True)
        payload = self._parse_test_score_fn(mp)
        print(f"[parser] test done | final={payload['aggregate_scores']['final_score']}", flush=True)
        return payload
