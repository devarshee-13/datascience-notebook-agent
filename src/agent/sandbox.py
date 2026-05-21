"""Isolated code execution sandbox.

Local (dev): subprocess with resource limits via resource module.
Cluster (Tillicum): Apptainer container with --containall + memory cap.
"""
from __future__ import annotations

import asyncio
import os
import resource
import sys
import tempfile
import textwrap
from pathlib import Path

from src.agent.schemas import ExecutionResult

TIMEOUT_S: int = int(os.getenv("SANDBOX_TIMEOUT", "30"))
MEMORY_MB: int = int(os.getenv("SANDBOX_MEMORY_MB", "2048"))
USE_APPTAINER: bool = os.getenv("USE_APPTAINER", "false").lower() == "true"
APPTAINER_SIF: str = os.getenv("APPTAINER_SIF", "sandbox/ds_agent.sif")

# Boilerplate prepended to every cell so variables from prior cells are available.
_CONTEXT_TEMPLATE = textwrap.dedent("""\
    import sys, os
    # restore pickled session namespace (injected by sandbox runner)
    _ns_path = os.environ.get("AGENT_NS_PATH", "")
    if _ns_path and os.path.exists(_ns_path):
        import pickle
        with open(_ns_path, "rb") as _f:
            _restored = pickle.load(_f)
        globals().update(_restored)
        del _restored, _f
    del _ns_path
""")


def _memory_limit_preexec(memory_mb: int):
    """Set virtual memory limit before exec (Linux only)."""
    if sys.platform.startswith("linux"):
        limit_bytes = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))


async def execute_code(
    code: str,
    namespace_path: str | None = None,
    timeout: int = TIMEOUT_S,
    memory_mb: int = MEMORY_MB,
) -> ExecutionResult:
    """Execute *code* in an isolated subprocess and return stdout/stderr."""
    if USE_APPTAINER:
        return await _execute_apptainer(code, namespace_path, timeout, memory_mb)
    return await _execute_subprocess(code, namespace_path, timeout, memory_mb)


async def _execute_subprocess(
    code: str,
    namespace_path: str | None,
    timeout: int,
    memory_mb: int,
) -> ExecutionResult:
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(_CONTEXT_TEMPLATE)
        f.write("\n\n")
        f.write(code)
        script_path = f.name

    env = os.environ.copy()
    if namespace_path:
        env["AGENT_NS_PATH"] = namespace_path

    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, script_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            preexec_fn=lambda: _memory_limit_preexec(memory_mb),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return ExecutionResult(
                stdout="", stderr=f"TimeoutError: cell exceeded {timeout}s",
                success=False, timed_out=True,
            )
    finally:
        Path(script_path).unlink(missing_ok=True)

    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    success = proc.returncode == 0
    memory_exceeded = "MemoryError" in stderr or "Cannot allocate memory" in stderr

    return ExecutionResult(
        stdout=stdout, stderr=stderr,
        success=success, memory_exceeded=memory_exceeded,
    )


async def _execute_apptainer(
    code: str,
    namespace_path: str | None,
    timeout: int,
    memory_mb: int,
) -> ExecutionResult:
    """Run cell inside an Apptainer container (Tillicum cluster path)."""
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
        f.write(_CONTEXT_TEMPLATE)
        f.write("\n\n")
        f.write(code)
        script_path = f.name

    ns_bind = []
    env_flag = []
    if namespace_path:
        ns_bind = ["--bind", f"{namespace_path}:{namespace_path}"]
        env_flag = ["--env", f"AGENT_NS_PATH={namespace_path}"]

    cmd = [
        "apptainer", "exec",
        "--containall",
        "--bind", f"{script_path}:{script_path}",
        *ns_bind,
        *env_flag,
        APPTAINER_SIF,
        "python3", script_path,
    ]

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return ExecutionResult(
                stdout="", stderr=f"TimeoutError: cell exceeded {timeout}s",
                success=False, timed_out=True,
            )
    finally:
        Path(script_path).unlink(missing_ok=True)

    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    return ExecutionResult(
        stdout=stdout, stderr=stderr,
        success=proc.returncode == 0,
        memory_exceeded="MemoryError" in stderr,
    )
