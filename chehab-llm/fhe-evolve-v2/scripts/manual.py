"""Manual mode UI/API for the FHE-Evolve visualizer.

Purpose:
    Provides a small Flask Blueprint that lets a human operator answer
    "manual" LLM tasks that the FHE-Evolve runner has parked on disk. When
    the FHE-Evolve evolutionary loop is configured to use a `manual` LLM
    backend (instead of an API-driven one), the runner writes pending
    request payloads as JSON into a queue directory and waits for a
    matching `<task_id>.answer.json` to appear. This Blueprint exposes a
    small HTTP/JSON surface that lets a browser UI list those pending
    tasks, fetch their prompt payloads, and write answers back atomically.

Intended usage:
    Imported by the visualizer (`scripts/visualizer.py`) and registered
    onto the Flask `app` under the URL prefix `/manual`. It is not meant
    to be run as a standalone CLI; the visualizer mounts it via
    `create_manual_blueprint(get_visualizer_path)` where the callback
    returns the current run-output path (typically taken from the
    `EVOLVE_OUTPUT` environment variable).

URL surface (all under `/manual`):
    GET  /manual
        Render the manual tasks HTML page (`templates/manual_page.html`).
    GET  /manual/api/tasks
        Return the list of pending tasks (those without a matching
        `*.answer.json` sibling). Each entry contains `id`,
        `created_at`, and `model`.
    GET  /manual/api/tasks/<task_id>
        Return the full task payload for one task id, including the
        `display_prompt` to show to the human operator.
    POST /manual/api/tasks/<task_id>/answer
        Write the operator's answer to disk so the FHE-Evolve runner can
        consume it. Accepts either an HTML form field `answer` or a JSON
        body `{"answer": "..."}`.

On-disk queue layout:
    <run_root>/manual_tasks_queue/
        <task_id>.json          # request payload written by the runner
        <task_id>.answer.json   # answer written by this Blueprint

    The queue directory is `<run_root>/manual_tasks_queue` where
    `run_root` is the FHE-Evolve run output directory (typically
    `fhe_evolve_output`). Several common path-shapes are tolerated by
    `_resolve_run_root`: pointing at a run root, at its `checkpoints`
    subdirectory, or directly at a `checkpoint_*` folder.

Example invocation (indirect, via the visualizer):
    $ python scripts/visualizer.py --path fhe_evolve_output/
    # Then open http://127.0.0.1:8080/manual in a browser.
"""

# Standard library imports for JSON read/write of task files, dataclass-based
# task descriptors, filesystem path manipulation, and lightweight type hints.
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

# Flask primitives. We use a Blueprint so that the visualizer app can mount
# this module's routes under the `/manual` URL prefix without importing the
# visualizer's app object directly (avoids a circular import).
from flask import Blueprint, jsonify, render_template, request

# Name of the on-disk subdirectory (under the run root) where the FHE-Evolve
# manual-LLM backend writes pending requests and reads back operator answers.
QUEUE_DIRNAME = "manual_tasks_queue"


def _resolve_run_root(path_str: str) -> Path:
    """Resolve the FHE-Evolve run-root directory from a flexible input path.

    The visualizer accepts a `--path` argument that may legitimately point
    to any of several locations within (or at) the run-root. This helper
    normalises any of those into the canonical run-root directory so that
    we can locate the `manual_tasks_queue` subfolder reliably.

    Accepted input shapes (in order of detection):
      - `<run_root>/checkpoints/checkpoint_123` -> returns `<run_root>`
      - `<run_root>/checkpoint_123`             -> returns `<run_root>`
      - `<run_root>/checkpoints`                -> returns `<run_root>`
      - `<run_root>`                            -> returns `<run_root>`

    Args:
        path_str: A user-supplied path string. May contain `~` (expanded
            via `Path.expanduser`) and may be relative (resolved against
            the current working directory).

    Returns:
        An absolute, resolved `Path` to the FHE-Evolve run root.

    Raises:
        OSError: If the provided path cannot be resolved (rare).

    Called by:
        Internal callers within this module (`api_tasks`,
        `api_task_detail`, `api_task_answer`) only; not exported.

    Calls:
        `Path.expanduser`, `Path.resolve`, attribute access on
        `Path.name` / `Path.parent`.
    """
    # Normalise the path: expand `~`, then resolve to an absolute path.
    p = Path(path_str).expanduser().resolve()

    # Case 1: caller pointed at a specific checkpoint folder named
    # `checkpoint_<N>` (or similar). The run root is one or two levels up
    # depending on whether there's an intermediate `checkpoints` directory.
    if p.name.startswith("checkpoint_"):
        # .../checkpoints/checkpoint_123 -> run_root is parent of "checkpoints"
        if p.parent.name == "checkpoints":
            return p.parent.parent
        # .../checkpoint_123 -> run_root is parent
        return p.parent

    # Case 2: caller pointed at the `checkpoints` subdirectory directly.
    if p.name == "checkpoints":
        return p.parent

    # Case 3: assume the caller already pointed at the run root itself.
    return p


def _queue_dir(run_root: Path) -> Path:
    """Return the manual-tasks queue directory for a given run root.

    Args:
        run_root: Absolute `Path` to the FHE-Evolve run-output directory,
            as returned by `_resolve_run_root`.

    Returns:
        `Path` to `<run_root>/manual_tasks_queue` (the directory may or
        may not exist on disk yet — callers should not assume existence).

    Called by:
        Internal callers in this module only.

    Calls:
        Just the `Path` `/` operator.
    """
    return run_root / QUEUE_DIRNAME


@dataclass
class TaskItem:
    """Lightweight, JSON-serialisable summary of one manual task.

    Used by `_list_tasks` to produce a list of pending tasks for the
    `/manual/api/tasks` endpoint without exposing the full task payload
    (which can be large). The HTML page polls this list to render task
    cards; clicking a card fetches the detail via
    `/manual/api/tasks/<id>`.

    Attributes:
        id: The task identifier. Equals the file stem of the queue's
            `<id>.json` file (e.g. `task_2026-04-25T12-00-00_abc`).
        created_at: ISO-8601 timestamp string read from the task
            payload's `created_at` field; empty string when unset or
            unreadable.
        model: Optional human-friendly model name copied from the task
            payload (`model` field). May be `None` if the runner did not
            supply one.
        has_answer: True when an `<id>.answer.json` already exists
            alongside the request file. Used by `_list_tasks` to filter
            out already-answered tasks before returning the list.
    """
    id: str
    created_at: str
    model: Optional[str]
    has_answer: bool


def _list_tasks(qdir: Path) -> List[TaskItem]:
    """List the *pending* manual tasks in a queue directory.

    Iterates over `<qdir>/*.json` (sorted by name for stable ordering),
    skipping hidden/temp files and the `*.answer.json` siblings, then
    filters out tasks that already have a matching answer file.

    Args:
        qdir: Path to the manual-tasks queue directory. Need not exist;
            a missing directory is treated as "no tasks".

    Returns:
        A list of `TaskItem` records for tasks that still need an answer,
        in filename-sorted order.

    Raises:
        Does not raise: per-file JSON read errors are swallowed and the
        affected task is included with empty `created_at`/`model`.

    Called by:
        `api_tasks` (the GET `/manual/api/tasks` route).

    Calls:
        `Path.exists`, `Path.glob`, `Path.read_text`, `json.loads`.
    """
    # If the queue dir doesn't exist yet (no manual tasks ever produced
    # for this run), short-circuit with an empty list.
    if not qdir.exists():
        return []

    tasks: List[TaskItem] = []

    # Sorted glob gives deterministic UI ordering. We do not recurse —
    # the queue is intentionally flat.
    for p in sorted(qdir.glob("*.json")):
        # Ignore hidden and non-task JSON files
        if p.name.startswith("."):
            continue
        if p.name.endswith(".answer.json"):
            continue

        # The file stem (e.g. `task_xyz` for `task_xyz.json`) doubles as
        # the task id used everywhere in this module's API.
        task_id = p.stem
        answer = qdir / f"{task_id}.answer.json"
        has_answer = answer.exists()

        # Pull a couple of summary fields from the request payload for
        # display in the listing. We tolerate parse errors silently —
        # malformed task files still appear in the list (with empty
        # summary fields) so the operator can see something is wrong.
        created_at = ""
        model = None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            created_at = str(data.get("created_at") or "")
            model = data.get("model")
        except Exception:
            pass

        tasks.append(TaskItem(id=task_id, created_at=created_at, model=model, has_answer=has_answer))

    # Show only pending
    # Final filter: hide tasks the operator has already answered. The
    # FHE-Evolve runner is responsible for cleaning up answered files
    # once it consumes them, but we don't depend on that here.
    tasks = [t for t in tasks if not t.has_answer]
    return tasks


def _read_task(qdir: Path, task_id: str) -> Optional[Dict]:
    """Load a single task payload from disk.

    Args:
        qdir: Path to the manual-tasks queue directory.
        task_id: The task id (file stem, without the `.json` suffix).

    Returns:
        The decoded JSON payload as a dict, or `None` if the file does
        not exist or cannot be parsed (errors swallowed silently — the
        caller treats `None` as "task not found").

    Called by:
        `api_task_detail` (the GET `/manual/api/tasks/<id>` route).

    Calls:
        `Path.exists`, `Path.read_text`, `json.loads`.
    """
    p = qdir / f"{task_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        # Returning None makes the route emit a 404 — the operator can
        # then refresh the list to retry. We deliberately do not surface
        # the parse error.
        return None


def _normalize_newlines(text: str) -> str:
    """Normalize CRLF/CR newlines to LF.

    This makes diff parsing deterministic because FHE-Evolve diff regexes
    use `\\n`. Without this normalisation, a CRLF-pasted answer from a
    Windows browser would silently break the diff parser on the runner
    side.

    Args:
        text: The raw answer string entered by the operator.

    Returns:
        The input with all `\\r\\n` and lone `\\r` replaced by `\\n`,
        and trailing whitespace stripped.

    Called by:
        `_write_answer`.

    Calls:
        `str.replace`, `str.rstrip`.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip()


def _write_answer(qdir: Path, task_id: str, answer_text: str) -> None:
    """Atomically persist an answer to a manual task.

    Writes `<qdir>/<task_id>.answer.json` using a write-then-rename
    pattern so the FHE-Evolve runner never observes a partially-written
    file (it polls for the existence of the answer file, then reads it).

    The on-disk schema is intentionally minimal:

        {"id": "<task_id>", "answer": "<normalized text>"}

    Args:
        qdir: Path to the manual-tasks queue directory. Created
            (with parents) if missing.
        task_id: The task id whose answer is being written.
        answer_text: The operator's free-form answer text. Will be
            newline-normalised via `_normalize_newlines` before serialisation.

    Returns:
        None. Writes side-effects to the filesystem.

    Raises:
        OSError: If the directory cannot be created or the file cannot
            be written/renamed.

    Called by:
        `api_task_answer` (the POST `/manual/api/tasks/<id>/answer` route).

    Calls:
        `Path.mkdir`, `_normalize_newlines`, `json.dumps`,
        `Path.write_text`, `Path.replace`.
    """
    # Ensure the queue directory exists (it normally does — the runner
    # creates it when it writes the request file — but be defensive).
    qdir.mkdir(parents=True, exist_ok=True)
    out = qdir / f"{task_id}.answer.json"
    # Use a hidden temp filename so directory listings (and the runner's
    # poll) don't see in-progress writes.
    tmp = qdir / f".{task_id}.answer.json.tmp"

    answer_text = _normalize_newlines(answer_text)

    # Compact, indented JSON for human inspectability. `ensure_ascii=False`
    # keeps non-ASCII text (e.g. unicode in prompts) readable.
    payload = {"id": task_id, "answer": answer_text}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # `Path.replace` is atomic on POSIX and on Windows (when crossing the
    # same volume), so the runner sees either the old absence or the full
    # new file — never a partial one.
    tmp.replace(out)


def create_manual_blueprint(get_visualizer_path: Callable[[], str]) -> Blueprint:
    """Create and return the Flask Blueprint for the manual mode UI/API.

    This factory takes a *callback* (not a static value) for the run-output
    path so the visualizer can change paths at runtime via the
    `EVOLVE_OUTPUT` environment variable without re-registering the
    blueprint. Each request looks up the path freshly via the callback.

    Args:
        get_visualizer_path: Zero-arg callable returning the current
            run-output path string. Typically
            `lambda: os.environ.get("EVOLVE_OUTPUT", "fhe_evolve_output/")`.

    Returns:
        A `flask.Blueprint` named `"manual"` mounted under URL prefix
        `/manual`. Caller is expected to register it on the Flask app
        with `app.register_blueprint(...)`.

    Called by:
        `scripts/visualizer.py` (module-level
        `app.register_blueprint(create_manual_blueprint(...))`).

    Calls:
        `flask.Blueprint`, `_resolve_run_root`, `_queue_dir`,
        `_list_tasks`, `_read_task`, `_write_answer`,
        `flask.render_template`, `flask.jsonify`, `flask.request`.

    Routes (registered on the returned blueprint):
        - GET  ""  / "/"                     -> `manual_page`
        - GET  "/api/tasks"                  -> `api_tasks`
        - GET  "/api/tasks/<task_id>"        -> `api_task_detail`
        - POST "/api/tasks/<task_id>/answer" -> `api_task_answer`
    """
    bp = Blueprint("manual", __name__, url_prefix="/manual")

    @bp.route("", methods=["GET"], strict_slashes=False)
    @bp.route("/", methods=["GET"], strict_slashes=False)
    def manual_page():
        """GET /manual — render the manual tasks HTML page.

        `strict_slashes=False` and the dual route registration mean both
        `/manual` and `/manual/` work without a redirect — friendlier for
        users typing the URL directly.

        Returns:
            Rendered `manual_page.html` from the visualizer's `templates/`.
        """
        return render_template("manual_page.html")

    @bp.get("/api/tasks")
    def api_tasks():
        """GET /manual/api/tasks — return pending tasks as JSON.

        Re-resolves the run root on every call so the visualizer can be
        re-pointed at a different run by changing `EVOLVE_OUTPUT`.

        Returns:
            JSON `{"tasks": [{"id", "created_at", "model"}, ...]}`.
        """
        run_root = _resolve_run_root(get_visualizer_path())
        qdir = _queue_dir(run_root)
        items = _list_tasks(qdir)
        # Project the dataclass -> dict, omitting `has_answer` (always
        # False here — `_list_tasks` already filters those out).
        data = [{"id": t.id, "created_at": t.created_at, "model": t.model} for t in items]
        return jsonify({"tasks": data})

    @bp.get("/api/tasks/<task_id>")
    def api_task_detail(task_id: str):
        """GET /manual/api/tasks/<task_id> — return one task's payload.

        Args:
            task_id: Path parameter — the task id whose details to fetch.

        Returns:
            JSON `{"id", "created_at", "model", "display_prompt"}` on
            success; `("Task not found", 404)` if the task file is
            missing or unparseable.
        """
        run_root = _resolve_run_root(get_visualizer_path())
        qdir = _queue_dir(run_root)
        data = _read_task(qdir, task_id)
        if data is None:
            return ("Task not found", 404)

        # Only forward the fields the UI actually renders; everything
        # else in the payload (e.g. raw prompt structures) stays
        # server-side.
        return jsonify({
            "id": data.get("id"),
            "created_at": data.get("created_at"),
            "model": data.get("model"),
            "display_prompt": data.get("display_prompt", ""),
        })

    @bp.post("/api/tasks/<task_id>/answer")
    def api_task_answer(task_id: str):
        """POST /manual/api/tasks/<task_id>/answer — accept an operator's answer.

        Accepts the answer as either:
          - HTML form field `answer` (the current UI uses this), or
          - JSON body `{"answer": "..."}` (programmatic clients).

        Args:
            task_id: Path parameter — the task id being answered.

        Returns:
            JSON `{"ok": true}` on success; `("Answer must not be empty", 400)`
            for empty submissions; `("Task not found", 404)` if no
            matching request file exists.
        """
        run_root = _resolve_run_root(get_visualizer_path())
        qdir = _queue_dir(run_root)

        # Accept form POST (current UI), optionally JSON too.
        # Form takes precedence; JSON fallback only fires when the form
        # field is absent/blank AND the request advertises JSON content.
        answer = (request.form.get("answer") or "").strip()
        if not answer and request.is_json:
            body = request.get_json(silent=True) or {}
            answer = str(body.get("answer") or "").strip()

        # Reject obviously bad inputs before touching the filesystem.
        if not answer:
            return ("Answer must not be empty", 400)

        # Guard against writing answers for tasks that no longer exist
        # (the runner may have already cleaned them up).
        if not (qdir / f"{task_id}.json").exists():
            return ("Task not found", 404)

        _write_answer(qdir, task_id, answer)
        return jsonify({"ok": True})

    return bp
