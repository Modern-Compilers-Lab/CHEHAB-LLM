"""Backend routes that integrate the Chehab PydanticAI agent + MCP direct tools.

Four functionalities exposed to the web UI:
  1. generate-dsl      - compile a named benchmark to verify the C++ DSL builds
  2. verify-veclang    - local veclang parse + head/arity discovery
  3. optimize-config   - agent Loop 1 compiler-parameter sweep
  4. optimize-llm      - agent Loop 2 LLM-driven expression rewrites
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import asyncio

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..config import WORKSPACE_ROOT
from ..stream import registry as stream_registry
from ..sessions import RecordRequest
from ..stream import stream_iter

router = APIRouter(prefix="/api/agent", tags=["agent"])

AGENT_DIR = WORKSPACE_ROOT / "chehab-llm" / "agent"
MCP_DIR = WORKSPACE_ROOT / "mcp"


def _agent_cli() -> str:
    """Return the chehab-agent command, preferring the installed binary."""
    found = shutil.which("chehab-agent")
    return found or f"{sys.executable} -m chehab_agent.cli"


_LLM_API_KEY_ENV_VARS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    # OpenAI-compatible gateway (e.g. local vLLM / proxy). Pairs with
    # CHEHAB_LLM_BASE_URL and model strings like "openai-compat:gemini-3-flash".
    "CHEHAB_LLM_API_KEY",
    "OPENAI_COMPAT_API_KEY",
)


def _has_llm_api_key() -> bool:
    return any(os.environ.get(k) for k in _LLM_API_KEY_ENV_VARS)


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    # Ensure source-based imports work even if packages are not pip-installed.
    extra = os.pathsep.join([str(AGENT_DIR), str(MCP_DIR / "src")])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{extra}{os.pathsep}{existing_pp}" if existing_pp else extra
    env.setdefault("CHEHAB_WORKSPACE_ROOT", str(WORKSPACE_ROOT))
    # fhe-evolve uses the official openai SDK with api_base pointed at OpenRouter.
    # The SDK insists on OPENAI_API_KEY being set, so alias it from OPENROUTER_API_KEY
    # when the user only configured the OpenRouter one.
    if not env.get("OPENAI_API_KEY") and env.get("OPENROUTER_API_KEY"):
        env["OPENAI_API_KEY"] = env["OPENROUTER_API_KEY"]
    return env


async def _run_subprocess(
    args: list[str], cwd: Path | None = None, timeout: float = 900.0
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd or WORKSPACE_ROOT),
        env=_build_env(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(status_code=504, detail=f"Command timed out after {timeout}s")
    return (
        proc.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


def _agent_cli_args() -> list[str]:
    """Resolve the base argv for invoking chehab-agent.

    Prefer the installed console script. Fall back to python -m chehab_agent.cli
    using the current interpreter with PYTHONPATH pointing at the source tree.
    """
    found = shutil.which("chehab-agent")
    if found:
        return [found]
    return [sys.executable, "-m", "chehab_agent.cli"]


class ConfigStatus(BaseModel):
    workspace_root: str
    agent_installed: bool
    mcp_server_installed: bool
    pydantic_ai_available: bool
    z3_available: bool
    anthropic_key_set: bool
    openai_key_set: bool
    google_key_set: bool
    openrouter_key_set: bool
    benchmark_count: int
    default_model: str


@router.get("/status", response_model=ConfigStatus)
def config_status() -> ConfigStatus:
    """Report the state of the agent + MCP dependencies so the UI can warn early."""
    try:
        import pydantic_ai  # noqa: F401
        pai = True
    except ImportError:
        pai = False
    try:
        import z3  # noqa: F401
        z3_ok = True
    except ImportError:
        z3_ok = False
    bench_dir = WORKSPACE_ROOT / "benchmarks"
    bench_count = (
        sum(1 for p in bench_dir.iterdir() if p.is_dir() and (p / "CMakeLists.txt").exists())
        if bench_dir.exists()
        else 0
    )
    return ConfigStatus(
        workspace_root=str(WORKSPACE_ROOT),
        agent_installed=shutil.which("chehab-agent") is not None,
        mcp_server_installed=shutil.which("chehab-mcp-server") is not None,
        pydantic_ai_available=pai,
        z3_available=z3_ok,
        anthropic_key_set=bool(os.environ.get("ANTHROPIC_API_KEY")),
        openai_key_set=bool(os.environ.get("OPENAI_API_KEY")),
        google_key_set=bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")),
        openrouter_key_set=bool(os.environ.get("OPENROUTER_API_KEY")),
        benchmark_count=bench_count,
        default_model=os.environ.get("CHEHAB_AGENT_MODEL", "openrouter:qwen/qwen3-235b-a22b-2507"),
    )


class ListBenchmarksResponse(BaseModel):
    benchmarks: list[str]


@router.get("/list-benchmarks", response_model=ListBenchmarksResponse)
async def list_benchmarks() -> ListBenchmarksResponse:
    bench_dir = WORKSPACE_ROOT / "benchmarks"
    if not bench_dir.exists():
        return ListBenchmarksResponse(benchmarks=[])
    names = [p.name for p in bench_dir.iterdir() if p.is_dir() and (p / "CMakeLists.txt").exists()]
    return ListBenchmarksResponse(benchmarks=sorted(names))


class GenerateDslRequest(BaseModel):
    benchmark: str
    slot_count: int = 4


class GenerateDslResponse(BaseModel):
    benchmark: str
    slot_count: int
    status: str
    compile_ok: bool
    stdout_tail: str
    stderr_tail: str
    error: str | None = None


@router.post("/generate-dsl", response_model=GenerateDslResponse)
async def generate_dsl(req: GenerateDslRequest) -> GenerateDslResponse:
    bench_dir = WORKSPACE_ROOT / "benchmarks" / req.benchmark
    if not bench_dir.exists():
        raise HTTPException(status_code=404, detail=f"Benchmark '{req.benchmark}' not found")

    # Use the agent's MCP client to call compile_benchmark - gives a clear one-shot check.
    script = (
        "import asyncio, json\n"
        "from chehab_agent.mcp_client import build_chehab_mcp_server\n"
        "from chehab_agent.settings import Settings\n"
        "async def main():\n"
        "    mcp = build_chehab_mcp_server(Settings())\n"
        "    async with mcp:\n"
        f"        out = await mcp.direct_call_tool('chehab.compile_benchmark', {{'benchmark': {req.benchmark!r}, 'slot_count': {req.slot_count}}})\n"
        "        print(json.dumps(out, default=str))\n"
        "asyncio.run(main())\n"
    )
    rc, out, err = await _run_subprocess([sys.executable, "-c", script], timeout=300.0)
    compile_ok = rc == 0
    return GenerateDslResponse(
        benchmark=req.benchmark,
        slot_count=req.slot_count,
        status="ok" if compile_ok else "error",
        compile_ok=compile_ok,
        stdout_tail=out[-4000:],
        stderr_tail=err[-4000:],
        error=None if compile_ok else f"Compile failed (exit {rc})",
    )


class VerifyVeclangRequest(BaseModel):
    expression: str


class VerifyVeclangResponse(BaseModel):
    expression: str
    ok: bool
    stage: str
    head: str | None = None
    arity: int | None = None
    error: str | None = None


@router.post("/verify-veclang", response_model=VerifyVeclangResponse)
async def verify_veclang(req: VerifyVeclangRequest) -> VerifyVeclangResponse:
    script = (
        "import json\n"
        "from chehab_agent.veclang.parser import parse_veclang, ParseError\n"
        "from chehab_agent.veclang.grammar import VECLANG_HEADS\n"
        f"expr = {req.expression!r}\n"
        "try:\n"
        "    ast = parse_veclang(expr)\n"
        "    head = ast.head\n"
        "    arity = len(ast.children)\n"
        "    known = head in VECLANG_HEADS if head else False\n"
        "    print(json.dumps({\n"
        "        'ok': known,\n"
        "        'stage': 'local_parse',\n"
        "        'head': head,\n"
        "        'arity': arity,\n"
        "        'error': None if known else ('unknown head: ' + str(head)),\n"
        "    }))\n"
        "except ParseError as e:\n"
        "    print(json.dumps({'ok': False, 'stage': 'local_parse', 'head': None, 'arity': None, 'error': str(e)}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'ok': False, 'stage': 'exception', 'head': None, 'arity': None, 'error': repr(e)}))\n"
    )
    rc, out, err = await _run_subprocess([sys.executable, "-c", script], timeout=30.0)
    try:
        payload = json.loads(out.strip().splitlines()[-1])
    except Exception:
        return VerifyVeclangResponse(
            expression=req.expression,
            ok=False,
            stage="subprocess",
            error=f"Agent unavailable (exit {rc}): {err.strip() or 'no output'}",
        )
    return VerifyVeclangResponse(expression=req.expression, **payload)


class OptimizeConfigRequest(BaseModel):
    benchmark: str
    slot_count: int = 4
    strategy: str = "stage_a"


class OptimizeConfigResponse(BaseModel):
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None
    stderr_tail: str | None = None


@router.post("/optimize-config", response_model=OptimizeConfigResponse)
async def optimize_config(req: OptimizeConfigRequest) -> OptimizeConfigResponse:
    bench_dir = WORKSPACE_ROOT / "benchmarks" / req.benchmark
    if not bench_dir.exists():
        raise HTTPException(status_code=404, detail=f"Benchmark '{req.benchmark}' not found")
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=str(WORKSPACE_ROOT)
    ) as fp:
        out_path = Path(fp.name)
    try:
        args = [
            *_agent_cli_args(),
            "optimize-config",
            "--benchmark",
            req.benchmark,
            "--slot-count",
            str(req.slot_count),
            "--strategy",
            req.strategy,
            "--out",
            str(out_path),
        ]
        rc, _out, err = await _run_subprocess(args, timeout=1800.0)
        if rc != 0 or not out_path.exists():
            return OptimizeConfigResponse(
                status="error",
                error=f"Agent exited with code {rc}",
                stderr_tail=err[-4000:],
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return OptimizeConfigResponse(status="ok", result=payload)
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


class OptimizeLlmRequest(BaseModel):
    expression: str
    slot_count: int = 4
    model: str | None = None
    max_iterations: int = 2
    max_candidates: int = 5
    use_smt: bool = True
    measure_execution: bool = True


class OptimizeLlmResponse(BaseModel):
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None
    stderr_tail: str | None = None


class RunPipelineRequest(BaseModel):
    benchmark: str
    timeout_seconds: int = 1800


class RunPipelineResponse(BaseModel):
    status: str
    result: dict[str, Any] | None = None
    error: str | None = None
    stderr_tail: str | None = None
    elapsed_seconds: float | None = None


def _find_benchmark_entry(results_path: Path, benchmark: str) -> dict[str, Any] | None:
    if not results_path.exists():
        return None
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, list):
        return None
    for entry in data:
        if isinstance(entry, dict) and entry.get("benchmark_name") == benchmark:
            return entry
    return None


@router.post("/run-agentic", response_model=RunPipelineResponse)
async def run_agentic(req: RunPipelineRequest) -> RunPipelineResponse:
    """Live run of the FHE-Agentic pipeline for a single benchmark.

    Shells out to scripts/run_agentic_fhe_benchmarks.py with --only-benchmark.
    """
    import time as _time

    results_path = WORKSPACE_ROOT / "results" / "agentic_fhe_optimizer_results.json"
    script = WORKSPACE_ROOT / "scripts" / "run_agentic_fhe_benchmarks.py"
    if not script.exists():
        return RunPipelineResponse(
            status="error", error=f"Script not found: {script}"
        )

    args = [
        sys.executable,
        str(script),
        "--only-benchmark",
        req.benchmark,
        "--timeout-seconds",
        str(req.timeout_seconds),
    ]
    start = _time.time()
    rc, _out, err = await _run_subprocess(args, cwd=WORKSPACE_ROOT, timeout=float(req.timeout_seconds) + 120.0)
    elapsed = _time.time() - start
    entry = _find_benchmark_entry(results_path, req.benchmark)
    if rc != 0 or entry is None:
        return RunPipelineResponse(
            status="error",
            error=f"Agentic pipeline exited with code {rc}"
            + ("" if entry is not None else " (no matching benchmark entry in results JSON)"),
            stderr_tail=err[-4000:],
            elapsed_seconds=elapsed,
        )
    return RunPipelineResponse(status="ok", result=entry, elapsed_seconds=elapsed)


# The old sync ``POST /api/agent/run-evolve`` endpoint was removed — it
# blocked for 10+ minutes with no progress feedback. Its replacement is the
# streaming endpoint ``POST /api/evolve/stream`` which emits per-iteration
# SSE events from an in-process fhe-evolve run. See
# ``web/server/routes/evolve_stream.py``.


@router.post("/optimize-llm", response_model=OptimizeLlmResponse)
async def optimize_llm(req: OptimizeLlmRequest) -> OptimizeLlmResponse:
    # Check for any LLM provider key before attempting.
    if not _has_llm_api_key():
        return OptimizeLlmResponse(
            status="error",
            error="No LLM provider API key configured. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY, OPENROUTER_API_KEY, or CHEHAB_LLM_API_KEY.",
        )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=str(WORKSPACE_ROOT)
    ) as fp:
        out_path = Path(fp.name)
    try:
        args = [
            *_agent_cli_args(),
            "optimize-llm",
            "--expression",
            req.expression,
            "--slot-count",
            str(req.slot_count),
            "--max-iterations",
            str(req.max_iterations),
            "--max-candidates",
            str(req.max_candidates),
            "--out",
            str(out_path),
        ]
        if req.model:
            args.extend(["--model", req.model])
        if not req.use_smt:
            args.append("--no-smt")
        if not req.measure_execution:
            args.append("--no-execution")
        rc, _out, err = await _run_subprocess(args, timeout=1800.0)
        if rc != 0 or not out_path.exists():
            return OptimizeLlmResponse(
                status="error",
                error=f"Agent exited with code {rc}",
                stderr_tail=err[-4000:],
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return OptimizeLlmResponse(status="ok", result=payload)
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


# ------------------------------------------------------------------------
# Orchestrator + explainer (single entry point surface for the website)
# ------------------------------------------------------------------------

class ClassifyRequest(BaseModel):
    message: str
    model: str | None = None


class ClassifyResponse(BaseModel):
    status: str
    decision: dict[str, Any] | None = None
    error: str | None = None
    stderr_tail: str | None = None


class ExplainRequest(BaseModel):
    question: str
    model: str | None = None


class ExplainResponse(BaseModel):
    status: str
    answer: str | None = None
    error: str | None = None
    stderr_tail: str | None = None


class InterpretRequest(BaseModel):
    kind: str  # compile_benchmark | optimize_config | optimize_llm | verify_veclang
    user_request: str
    payload: dict[str, Any]
    model: str | None = None


class InterpretResponse(BaseModel):
    status: str
    interpretation: str | None = None
    error: str | None = None


_INTERPRETER_SYSTEM_PROMPT = """You are the Chehab interpreter. You receive a structured tool result and the
user's original request, and you return a brief natural-language interpretation
of what the result means — what was tried, what won, by how much, and why it
matters for the user's goal.

Style:
- 2-4 sentences, plain markdown, no headings.
- Lead with the headline finding, then the supporting numbers.
- Use the field names that appear in the tool output (e.g. "optimization_method=0
  (egraph)", "execution_time_ms", "multiplicative_depth").
- If the tool failed or no improvement was found, say so directly.
- Do not echo the entire tool output back. Do not invent numbers or fields.
- Do not suggest follow-up commands; the UI already has buttons for that.
- No em-dashes — use commas, parentheses, or a period instead.
"""


@router.post("/interpret", response_model=InterpretResponse)
async def interpret(req: InterpretRequest) -> InterpretResponse:
    """Generate a short natural-language interpretation of a tool result.

    Pure LLM summarization; no MCP tools. Used by the FHE-Assistant result
    cards to surface a human-readable headline above the structured payload.
    """
    if not _has_llm_api_key():
        return InterpretResponse(status="error", error="No LLM provider API key configured.")
    try:
        from pydantic_ai import Agent  # type: ignore
        from chehab_agent.providers import resolve_model
        from chehab_agent.settings import Settings
    except Exception as exc:  # pragma: no cover - import failure surfaced verbatim
        return InterpretResponse(status="error", error=f"interpreter import failed: {exc!r}")

    base = Settings()
    model_string = req.model or base.model
    try:
        resolved = resolve_model(model_string)
    except Exception as exc:
        return InterpretResponse(status="error", error=f"resolve_model failed: {exc!r}")

    payload_json = json.dumps(req.payload, default=str)[:8000]
    user_prompt = (
        f"User request:\n{req.user_request}\n\n"
        f"Tool kind: {req.kind}\n"
        f"Tool result (JSON):\n{payload_json}\n\n"
        "Write the interpretation now."
    )
    agent = Agent(
        model=resolved,
        system_prompt=_INTERPRETER_SYSTEM_PROMPT,
        defer_model_check=True,
    )
    try:
        result = await asyncio.wait_for(agent.run(user_prompt), timeout=180.0)
    except asyncio.TimeoutError:
        return InterpretResponse(status="error", error="interpreter timed out after 60s")
    except Exception as exc:
        return InterpretResponse(status="error", error=f"interpreter run failed: {exc!r}")
    output = getattr(result, "output", None) or getattr(result, "data", None)
    text = str(output).strip() if output is not None else ""
    if not text:
        return InterpretResponse(status="error", error="interpreter returned empty output")
    return InterpretResponse(status="ok", interpretation=text)


@router.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest) -> ClassifyResponse:
    """Run one orchestrator turn.

    Takes the user's raw message and returns the typed dispatch decision
    (``dispatch`` / ``clarify`` / ``refuse``) plus a payload the caller
    can forward to the matching specialist endpoint.
    """
    if not _has_llm_api_key():
        return ClassifyResponse(
            status="error",
            error="No LLM provider API key configured.",
        )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=str(WORKSPACE_ROOT)
    ) as fp:
        out_path = Path(fp.name)
    try:
        args = [
            *_agent_cli_args(),
            "classify",
            "--message",
            req.message,
            "--out",
            str(out_path),
        ]
        if req.model:
            args.extend(["--model", req.model])
        rc, _out, err = await _run_subprocess(args, timeout=120.0)
        if rc != 0 or not out_path.exists():
            return ClassifyResponse(
                status="error",
                error=f"Agent exited with code {rc}",
                stderr_tail=err[-4000:],
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return ClassifyResponse(status="ok", decision=payload)
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


@router.post("/explain", response_model=ExplainResponse)
async def explain(req: ExplainRequest) -> ExplainResponse:
    """Run the explainer on a user question.

    The explainer has read-only MCP access and returns markdown. Used by
    the website's chat/onboarding surface for "how does X work" style
    questions.
    """
    if not _has_llm_api_key():
        return ExplainResponse(
            status="error",
            error="No LLM provider API key configured.",
        )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir=str(WORKSPACE_ROOT)
    ) as fp:
        out_path = Path(fp.name)
    try:
        args = [
            *_agent_cli_args(),
            "explain",
            "--question",
            req.question,
            "--out",
            str(out_path),
        ]
        if req.model:
            args.extend(["--model", req.model])
        rc, _out, err = await _run_subprocess(args, timeout=300.0)
        if rc != 0 or not out_path.exists():
            return ExplainResponse(
                status="error",
                error=f"Agent exited with code {rc}",
                stderr_tail=err[-4000:],
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return ExplainResponse(status="ok", answer=payload.get("answer", ""))
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except Exception:
            pass


# ------------------------------------------------------------------------
# Streaming (SSE): token-by-token + thinking + tool calls, with cancel.
# ------------------------------------------------------------------------

_SSE_HEADERS = {
    # Disable any intermediate buffering so proxies flush immediately.
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # nginx
}


class StreamExplainRequest(BaseModel):
    question: str
    model: str | None = None
    request_id: str | None = None  # optional client-supplied id for cancel


@router.post("/stream/explain")
async def stream_explain(req: StreamExplainRequest, request: Request) -> StreamingResponse:
    """Stream an explainer answer as Server-Sent Events.

    Event types (see ``server.stream`` docstring): ``start``, ``thinking``,
    ``token``, ``tool_call``, ``tool_result``, ``error``, ``done``. Payloads
    are JSON objects on each event's ``data:`` line.

    Clients abort by closing the fetch (AbortController) or by POSTing to
    ``/api/agent/stream/cancel?request_id=<id>`` out-of-band.
    """
    if not _has_llm_api_key():
        async def _error_stream() -> Any:
            async def _produce(_cancel):
                yield ("error", {"message": "No LLM provider API key configured.", "kind": "config"})
            async for chunk in stream_iter(
                agent_name="explainer",
                request_id=req.request_id,
                produce=_produce,
            ):
                yield chunk
        return StreamingResponse(_error_stream(), media_type="text/event-stream", headers=_SSE_HEADERS)

    # Ensure the agent package is importable in this process. The web
    # backend normally has chehab-llm/agent on PYTHONPATH; the main entry
    # sets this via _build_env for subprocess use. For in-process streaming
    # we set it here idempotently.
    _ensure_agent_on_path()
    from chehab_agent.llm.explainer import build_explainer_agent  # noqa: WPS433
    from chehab_agent.mcp_client import build_chehab_mcp_server  # noqa: WPS433
    from chehab_agent.settings import Settings  # noqa: WPS433
    from server.agent_producer import run_agent_stream  # noqa: WPS433

    settings = Settings(model=req.model or Settings().model)
    agent = build_explainer_agent(settings=settings, model=req.model)
    mcp_toolset = build_chehab_mcp_server(settings)

    async def _produce(cancel):
        async for ev in run_agent_stream(
            agent,
            req.question,
            cancel_event=cancel,
            mcp_toolset=mcp_toolset,
        ):
            yield ev

    async def _is_disconnected() -> bool:
        return await request.is_disconnected()

    async def _gen() -> Any:
        async for chunk in stream_iter(
            agent_name="explainer",
            request_id=req.request_id,
            produce=_produce,
            is_client_disconnected=_is_disconnected,
            record=RecordRequest(
                solution="1-mcp",
                agent="explainer",
                prompt=req.question,
                model=req.model,
            ),
        ):
            yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


class StreamOptimizeLlmRequest(BaseModel):
    expression: str
    slot_count: int = 4
    model: str | None = None
    max_iterations: int = 2
    max_candidates: int = 5
    use_smt: bool = True
    measure_execution: bool = True
    request_id: str | None = None


@router.post("/stream/optimize-llm")
async def stream_optimize_llm(
    req: StreamOptimizeLlmRequest, request: Request
) -> StreamingResponse:
    """Stream the Loop 2 optimize-llm workflow.

    Emits the full SSE set plus workflow-specific events (see
    ``chehab_agent.workflows.optimize_llm`` docstring):
    ``baseline``, ``iteration_start``, ``proposer_start``,
    ``proposer_candidates``, ``candidate_proposed``, ``candidate_verified``,
    ``candidate_rejected``, ``candidate_measured``, ``iteration_end``,
    ``selection_start``, ``selection``, ``result``. The ``token`` /
    ``thinking`` / ``tool_call`` family is omitted here because Loop 2
    makes multiple LLM calls - per-call token streams would collide. The
    UI renders from workflow events instead.
    """
    if not _has_llm_api_key():
        async def _err():
            async def _produce(_cancel):
                yield ("error", {"message": "No LLM provider API key configured.", "kind": "config"})
            async for chunk in stream_iter(
                agent_name="optimize_llm",
                request_id=req.request_id,
                produce=_produce,
            ):
                yield chunk
        return StreamingResponse(_err(), media_type="text/event-stream", headers=_SSE_HEADERS)

    _ensure_agent_on_path()
    from chehab_agent.mcp_client import build_chehab_mcp_server  # noqa: WPS433
    from chehab_agent.settings import Settings  # noqa: WPS433
    from chehab_agent.workflows.optimize_llm import (  # noqa: WPS433
        LLMOptimizeParams,
        optimize_expression_llm,
    )

    settings = Settings(model=req.model or Settings().model)
    mcp = build_chehab_mcp_server(settings)
    params = LLMOptimizeParams(
        slot_count=req.slot_count,
        max_iterations=req.max_iterations,
        max_candidates_per_iteration=req.max_candidates,
        use_smt=req.use_smt,
        measure_execution=req.measure_execution,
    )

    async def _produce(cancel_event):
        # Producer pattern: run the workflow in a task that emits via an
        # asyncio.Queue the producer iterates. Queue-based bridge so the
        # hook is sync-appending while the SSE generator drains at its
        # own pace. Size-bounded so a runaway workflow can't blow memory.
        queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue(maxsize=256)

        async def event_hook(kind: str, payload: dict) -> None:
            if cancel_event.is_set():
                return
            await queue.put((kind, payload))

        async def run_workflow() -> None:
            try:
                async with mcp:
                    # Race against cancel_event: if the caller cancels we
                    # abandon the workflow without waiting for completion.
                    work = asyncio.create_task(
                        optimize_expression_llm(
                            mcp,
                            req.expression,
                            params=params,
                            settings=settings,
                            model=req.model,
                            event_hook=event_hook,
                        )
                    )
                    cancel_wait = asyncio.create_task(cancel_event.wait())
                    done, pending = await asyncio.wait(
                        {work, cancel_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_wait in done and work in pending:
                        work.cancel()
                        try:
                            await work
                        except (asyncio.CancelledError, Exception):  # noqa: BLE001
                            pass
                    else:
                        cancel_wait.cancel()
                        # ``asyncio.wait`` doesn't re-raise — surface the
                        # workflow's exception (e.g. VecLang ParseError on a
                        # malformed user expression) as an error event so the
                        # UI can render it instead of completing silently.
                        if work in done:
                            wexc = work.exception()
                            if wexc is not None:
                                await queue.put((
                                    "error",
                                    {
                                        "message": str(wexc) or repr(wexc),
                                        "kind": wexc.__class__.__name__,
                                    },
                                ))
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", {"message": str(exc), "kind": exc.__class__.__name__}))
            finally:
                await queue.put(None)  # sentinel: workflow done

        worker = asyncio.create_task(run_workflow())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not worker.done():
                worker.cancel()
                try:
                    await worker
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _is_disconnected() -> bool:
        return await request.is_disconnected()

    async def _gen():
        async for chunk in stream_iter(
            agent_name="optimize_llm",
            request_id=req.request_id,
            produce=_produce,
            is_client_disconnected=_is_disconnected,
            record=RecordRequest(
                solution="1-mcp",
                agent="optimize_llm",
                prompt=req.expression,
                slot_count=req.slot_count,
                model=req.model,
                extra={
                    "max_iterations": req.max_iterations,
                    "max_candidates": req.max_candidates,
                    "use_smt": req.use_smt,
                    "measure_execution": req.measure_execution,
                },
            ),
        ):
            yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


_BENCHMARKS_DATASET = (
    WORKSPACE_ROOT / "RL" / "fhe_rl" / "datasets" / "benchmarks_run_benchmarks_full.txt"
)


def _lookup_expression(benchmark_name: str) -> str:
    """Find an expression for *benchmark_name* from the benchmark dataset file.

    The dataset uses names like ``box_blur_3``, ``box_blur_4``, … while the
    aggregated stub results use the bare name ``box_blur``.  We accept any
    entry whose name starts with ``benchmark_name`` so that ``box_blur``
    matches the first ``box_blur_*`` entry found.  Returns ``""`` when the
    dataset is absent or no matching entry exists.
    """
    if not _BENCHMARKS_DATASET.exists():
        return ""
    prefix = benchmark_name + "_"
    try:
        for raw in _BENCHMARKS_DATASET.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            expr, name = line.rsplit(":", 1)
            name = name.strip()
            if name == benchmark_name or name.startswith(prefix):
                return expr.strip()
    except OSError:
        pass
    return ""


class StreamRunAgenticRequest(BaseModel):
    provider: str = "claude"
    benchmark: str
    expression: str
    model: str | None = None
    prompt_template: str | None = None     # caller may override the default prompt
    timeout_seconds: int = 1800
    full_auto: bool = True
    extra_args: list[str] = []
    request_id: str | None = None


class StreamResumeAgenticRequest(BaseModel):
    """Resume a previously interrupted provider session.

    ``thread_id`` is whatever the provider emitted in its ``provider_session``
    event. ``message`` is the continuation prompt the user wants to send
    after resuming (defaults to a generic "keep going" so a single click on
    the UI's Continue button is enough to restart work).
    """

    provider: str = "codex"
    benchmark: str
    thread_id: str
    expression: str = ""
    model: str | None = None
    message: str | None = None
    timeout_seconds: int = 1800
    full_auto: bool = True
    extra_args: list[str] = []
    request_id: str | None = None


@router.get("/stream/providers")
async def stream_providers() -> dict[str, Any]:
    """List available provider adapters for the UI picker."""
    from ..providers import list_adapters  # local import to avoid circulars
    return {"providers": list_adapters()}


@router.post("/stream/run-agentic")
async def stream_run_agentic(
    req: StreamRunAgenticRequest, request: Request
) -> StreamingResponse:
    """Stream a CLI-based provider run (claude / codex / opencode / fhe-evolve).

    The adapter's ``parse_stdout_line`` / ``parse_stderr_line`` produce the
    same SSE event vocabulary as the in-process agent stream, so the UI
    renders every provider with one component.

    Cancellation uses the shared ``AbortController`` + ``/stream/cancel``
    primitives. On cancel the runner SIGTERMs the child subprocess and
    SIGKILLs after a 3 s grace period.
    """
    from ..providers import UnknownProviderError, get_adapter  # local import
    from ..providers.runner import make_default_context, run_provider_stream

    # Resolve provider or fail with a first-frame error event (not a 500).
    try:
        adapter = get_adapter(req.provider)
    except UnknownProviderError as exc:
        # Python clears the `exc` name at the end of an `except` block, so
        # capture the message before the inner generator references it.
        err_message = str(exc)
        async def _err():
            async def _produce(_cancel):
                yield ("error", {"message": err_message, "kind": "unknown_provider"})
            async for chunk in stream_iter(
                agent_name=f"agentic:{req.provider}",
                request_id=req.request_id,
                produce=_produce,
            ):
                yield chunk
        return StreamingResponse(_err(), media_type="text/event-stream", headers=_SSE_HEADERS)

    # Load the default prompt template when none was supplied. Each adapter
    # declares its own ``prompt_template_name`` so adding a new agent
    # doesn't require editing this endpoint. Fall back to claude's prompt
    # when the adapter didn't set one, then to a generic minimal prompt.
    prompt_template = req.prompt_template

    # Resolve the expression: fall back to the dataset file when the caller
    # didn't supply one (stub benchmark entries have an empty expression).
    expression = req.expression
    if not expression:
        expression = _lookup_expression(req.benchmark)

    if prompt_template is None:
        scripts_dir = WORKSPACE_ROOT / "scripts"
        candidate_names = [
            getattr(adapter, "prompt_template_name", None),
            "claude_fhe_optimizer_prompt.txt",
        ]
        loaded: str | None = None
        for name in candidate_names:
            if not name:
                continue
            tpl_path = scripts_dir / name
            if tpl_path.exists():
                loaded = tpl_path.read_text(encoding="utf-8")
                break
        if loaded is not None:
            prompt_template = loaded.format(
                benchmark_name=req.benchmark,
                expression=expression,
                think_char_cap=4000,
            )
        else:
            prompt_template = (
                f"Benchmark: {req.benchmark}\nExpression: {expression}\n"
                "Please optimize this VecLang expression."
            )

    # The workdir agrees with scripts/run_agentic_fhe_benchmarks.py default.
    workdir = WORKSPACE_ROOT / "chehab-llm" / "agentic-approach"
    if not workdir.exists():
        workdir = WORKSPACE_ROOT

    ctx = make_default_context(
        benchmark_name=req.benchmark,
        expression=expression,
        workdir=workdir,
        prompt_template=prompt_template,
        model=req.model,
        extra_args=tuple(req.extra_args),
        full_auto=req.full_auto,
        timeout_seconds=req.timeout_seconds,
    )

    async def _produce(cancel):
        async for ev in run_provider_stream(adapter, ctx, cancel_event=cancel):
            if cancel.is_set():
                break
            yield ev

    async def _is_disconnected() -> bool:
        return await request.is_disconnected()

    async def _gen():
        async for chunk in stream_iter(
            agent_name=f"agentic:{req.provider}",
            request_id=req.request_id,
            produce=_produce,
            is_client_disconnected=_is_disconnected,
            record=RecordRequest(
                solution="3-agentic",
                agent=f"agentic:{req.provider}",
                prompt=expression,
                benchmark=req.benchmark,
                model=req.model,
                provider=req.provider,
                extra={"full_auto": req.full_auto},
            ),
        ):
            yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/stream/resume-agentic")
async def stream_resume_agentic(
    req: StreamResumeAgenticRequest, request: Request
) -> StreamingResponse:
    """Resume a previously interrupted provider session by ``thread_id``.

    Currently only the codex adapter implements native session resume (via
    ``codex exec resume``); other providers will return an
    ``unsupported_resume`` error event.
    """
    from ..providers import UnknownProviderError, get_adapter
    from ..providers.runner import make_default_context, run_provider_stream

    try:
        adapter = get_adapter(req.provider)
    except UnknownProviderError as exc:
        err_message = str(exc)

        async def _err():
            async def _produce(_cancel):
                yield ("error", {"message": err_message, "kind": "unknown_provider"})
            async for chunk in stream_iter(
                agent_name=f"agentic:{req.provider}:resume",
                request_id=req.request_id,
                produce=_produce,
            ):
                yield chunk
        return StreamingResponse(_err(), media_type="text/event-stream", headers=_SSE_HEADERS)

    # Resume is implemented by the claude / codex / opencode adapters via
    # their respective CLI flags (--resume / exec resume / --session). Any
    # other provider falls back to a clean error event.
    _RESUMABLE = {"claude", "codex", "opencode"}
    if req.provider not in _RESUMABLE:
        async def _unsupported():
            async def _produce(_cancel):
                yield (
                    "error",
                    {
                        "message": f"Provider {req.provider!r} does not support session resume.",
                        "kind": "unsupported_resume",
                    },
                )
            async for chunk in stream_iter(
                agent_name=f"agentic:{req.provider}:resume",
                request_id=req.request_id,
                produce=_produce,
            ):
                yield chunk
        return StreamingResponse(
            _unsupported(), media_type="text/event-stream", headers=_SSE_HEADERS
        )

    workdir = WORKSPACE_ROOT / "chehab-llm" / "agentic-approach"
    if not workdir.exists():
        workdir = WORKSPACE_ROOT

    continuation = req.message or (
        "Please continue from where you stopped. Pick up the previous task "
        "without re-introducing yourself; finish the optimization and write "
        "the final result to the output message file as instructed."
    )

    ctx = make_default_context(
        benchmark_name=req.benchmark,
        expression=req.expression,
        workdir=workdir,
        prompt_template=continuation,
        model=req.model,
        extra_args=tuple(req.extra_args),
        full_auto=req.full_auto,
        timeout_seconds=req.timeout_seconds,
        resume_thread_id=req.thread_id,
    )

    async def _produce(cancel):
        async for ev in run_provider_stream(adapter, ctx, cancel_event=cancel):
            if cancel.is_set():
                break
            yield ev

    async def _is_disconnected() -> bool:
        return await request.is_disconnected()

    async def _gen():
        async for chunk in stream_iter(
            agent_name=f"agentic:{req.provider}:resume",
            request_id=req.request_id,
            produce=_produce,
            is_client_disconnected=_is_disconnected,
            record=RecordRequest(
                solution="3-agentic",
                agent=f"agentic:{req.provider}:resume",
                prompt=continuation,
                benchmark=req.benchmark,
                model=req.model,
                provider=req.provider,
                extra={"thread_id": req.thread_id, "resumed": True},
            ),
        ):
            yield chunk

    return StreamingResponse(_gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/stream/cancel")
async def stream_cancel(request_id: str) -> dict[str, Any]:
    """Cancel an in-flight streaming request by its request_id.

    Returns ``{"cancelled": true}`` when a matching request was found and
    flagged, ``{"cancelled": false}`` otherwise (already finished,
    unknown id, or released).
    """
    ok = await stream_registry.cancel(request_id)
    return {"cancelled": ok, "request_id": request_id}


@router.get("/stream/status")
async def stream_status() -> dict[str, Any]:
    """Debug: list active in-flight streams."""
    return {"active": await stream_registry.snapshot()}


def _ensure_agent_on_path() -> None:
    """Add chehab-llm/agent and mcp/src to sys.path if not already present."""
    agent_dir = str(AGENT_DIR)
    mcp_src = str(MCP_DIR / "src")
    for entry in (agent_dir, mcp_src):
        if entry not in sys.path:
            sys.path.insert(0, entry)
