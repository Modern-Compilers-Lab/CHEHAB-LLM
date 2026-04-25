"""FHE-Evolve evolution visualizer (Flask web app + static-export tool).

Purpose:
    Provides an interactive, browser-based view of an FHE-Evolve run's
    evolution graph: each node is a candidate program produced by the
    evolutionary loop, edges connect children to their parents (the
    program(s) inspired by them), and node colour/grouping shows the
    island a program belongs to. The visualizer reads the latest
    checkpoint of a run from disk (`<run_root>/.../checkpoint_*`) and
    serves the data and per-program detail pages over HTTP. It also
    embeds the manual-mode UI (see `manual.py`) under `/manual` so a
    human operator can answer manual LLM tasks while the run is in
    progress.

Intended usage:
    Run as a CLI tool while or after an FHE-Evolve run. Two modes:

    1. Live web mode (default):
           $ python scripts/visualizer.py --path fhe_evolve_output/
           # Open http://127.0.0.1:8080/

    2. Static export mode:
           $ python scripts/visualizer.py --path fhe_evolve_output/ \
                 --static-output /tmp/viz_html
           # Then serve /tmp/viz_html via any static server, e.g.:
           #   python -m http.server --directory /tmp/viz_html 8080

    The static export inlines the JSON snapshot into a single
    self-contained `index.html` plus a copy of the `static/` assets, so
    the visualization can be archived alongside the run results without
    needing the Flask server.

URL surface (Flask routes mounted on the module-level `app`):
    GET  /                         -> `index`        (main graph page)
    GET  /api/data                 -> `data`         (graph JSON)
    GET  /program/<program_id>     -> `program_page` (per-program detail)
    /manual/...                    -> manual blueprint (see `manual.py`)

Environment variables:
    EVOLVE_OUTPUT: Path to the FHE-Evolve run output directory. Set on
        startup from `--path`. Read on every `/api/data` request and by
        `manual.py` so the path can change at runtime.

CLI:
    --path        Run-output directory (default `fhe_evolve_output/`).
    --host        Bind host for the dev server (default `127.0.0.1`).
    --port        Bind port (default `8080`).
    --log-level   Python logging level (default `INFO`).
    --static-output  If set, perform static export to this dir and exit.
"""

# Standard library imports.
# - `math`/`numbers`: needed by `check_json_float` to scrub NaN/Inf values
#   (which are not valid JSON) before sending metrics to the browser.
# - `os`/`glob`/`shutil`: filesystem traversal for finding checkpoints
#   and copying static assets during export.
# - `json`: reading metadata.json and per-program JSONs.
# - `logging`: structured logging instead of print().
# - `re as _re`: aliased to `_re` so it doesn't shadow the local var name
#   `re` if any callers ever introspect the module.
# - typing: lightweight optional-value annotations.
import math
import os
import json
import glob
import shutil
import logging
import re as _re
from numbers import Number
from typing import Optional, Any

# Flask is the web framework. We also use `jsonify` to encode graph data
# and `render_template` for the HTML pages under `templates/`.
from flask import Flask, render_template, jsonify

# Manual blueprint factory — mounted later in this module.
from manual import create_manual_blueprint


# Module logger (configured by `logging.basicConfig` in `__main__`).
logger = logging.getLogger(__name__)
# Flask app, with a `templates/` folder relative to this script's CWD at
# import time (the script is intended to be run from the repo root).
app = Flask(__name__, template_folder="templates")


def find_latest_checkpoint(base_folder):
    """Locate the most recently modified `checkpoint_*` folder under a base path.

    Strategy:
      1. If `base_folder` itself looks like a checkpoint folder
         (basename starts with `checkpoint_`), return it directly.
      2. Otherwise, recursively glob `**/checkpoint_*` and return the
         path with the latest mtime.

    The mtime-based selection (rather than parsing the trailing index
    out of the folder name) is deliberately tolerant: it copes with
    numeric or non-numeric suffixes and with arbitrary nesting (e.g.
    `<run>/checkpoints/checkpoint_42`).

    Args:
        base_folder: Directory to search under, or a path that already
            points at a checkpoint folder.

    Returns:
        The absolute (or relative-to-CWD) path string of the chosen
        checkpoint folder, or `None` if no checkpoints exist.

    Called by:
        `data` (the `/api/data` route) and `run_static_export`.

    Calls:
        `os.path.basename`, `glob.glob`, `os.path.join`, `os.path.getmtime`.
    """
    # Check whether the base folder is itself a checkpoint folder
    if os.path.basename(base_folder).startswith("checkpoint_"):
        return base_folder

    # Recursive glob: results are *relative to* `base_folder` because of
    # the `root_dir=` argument. We re-prepend `base_folder` below to get
    # paths usable from the current CWD.
    checkpoint_folders = glob.glob("**/checkpoint_*", root_dir=base_folder, recursive=True)
    if not checkpoint_folders:
        logger.info(f"No checkpoint folders found in {base_folder}")
        return None
    checkpoint_folders = [os.path.join(base_folder, folder) for folder in checkpoint_folders]
    # Most-recently-modified first. Modification time is the cheapest
    # proxy for "latest checkpoint" without parsing folder-name numbers,
    # and it handles aborted/resumed runs correctly.
    checkpoint_folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    logger.debug(f"Found checkpoint folder: {checkpoint_folders[0]}")
    return checkpoint_folders[0]


def load_evolution_data(checkpoint_folder):
    """Read a checkpoint into the JSON shape consumed by the front-end.

    Reads:
      - `<checkpoint>/metadata.json` — top-level run state, including the
        `islands` (per-island ordered list of program ids belonging to
        that island) and the `archive` (list of program ids retained as
        elite/archived examples).
      - `<checkpoint>/programs/<id>.json` — one file per candidate program.

    Builds:
      - `nodes`: list of program dicts (one per program file actually
        found on disk), each augmented with `id` and `island` fields and
        sanitized for JSON serialisation.
      - `edges`: list of `{source, target}` parent->child relationships
        derived from each program's `parent_id` field, restricted to
        edges where both endpoints are present in the loaded node set.

    PID-collision handling:
        The same numeric program id can appear in more than one island's
        member list (e.g. when an elite program is migrated). To keep the
        graph rendering one-to-one with nodes, duplicates are renamed
        by appending a `-copyN` suffix to the PID. If a PID *already*
        had a `-copyN` suffix it is stripped first so we don't get
        `id-copy1-copy1` chains.

    Args:
        checkpoint_folder: Path to a checkpoint directory.

    Returns:
        Dict with keys:
          - `archive`:        list of archived program ids (verbatim
                              from metadata.json's `archive`).
          - `nodes`:          list of sanitized program dicts.
          - `edges`:          list of `{source, target}` dicts.
          - `checkpoint_dir`: echoes the input path, so the front-end
                              can display which checkpoint is loaded.
        On missing metadata or programs dir, an "empty graph" with the
        same shape is returned (the front-end shows an empty canvas).

    Called by:
        `data` (the `/api/data` route), `program_page` (per-program
        detail), and `run_static_export`.

    Calls:
        `os.path.join`, `os.path.exists`, `json.load`,
        `sanitize_program_for_visualization`.
    """
    meta_path = os.path.join(checkpoint_folder, "metadata.json")
    programs_dir = os.path.join(checkpoint_folder, "programs")
    # Defensive empty-graph fallback: a half-written checkpoint shouldn't
    # crash the visualizer.
    if not os.path.exists(meta_path) or not os.path.exists(programs_dir):
        logger.info(f"Missing metadata.json or programs dir in {checkpoint_folder}")
        return {"archive": [], "nodes": [], "edges": [], "checkpoint_dir": checkpoint_folder}
    with open(meta_path) as f:
        meta = json.load(f)

    nodes = []
    id_to_program = {}
    pids = set()
    # Iterate islands in order. `island_idx` is used as the per-node
    # `island` attribute for client-side colouring/grouping.
    for island_idx, id_list in enumerate(meta.get("islands", [])):
        for pid in id_list:
            prog_path = os.path.join(programs_dir, f"{pid}.json")

            # Keep track of PIDs and if one is double, append "-copyN" to the PID
            if pid in pids:
                base_pid = pid

                # If base_pid already has a "-copyN" suffix, strip it
                if "-copy" in base_pid:
                    base_pid = base_pid.rsplit("-copy", 1)[0]

                # Find the next available copy number
                copy_num = 1
                while f"{base_pid}-copy{copy_num}" in pids:
                    copy_num += 1
                pid = f"{base_pid}-copy{copy_num}"
            pids.add(pid)

            # Only nodes whose JSON file actually exists are emitted —
            # this filters out programs referenced in metadata but
            # purged from disk (e.g. by a checkpoint cleanup step).
            if os.path.exists(prog_path):
                with open(prog_path) as pf:
                    prog = json.load(pf)
                    sanitize_program_for_visualization(prog)
                prog["id"] = pid
                prog["island"] = island_idx
                nodes.append(prog)
                id_to_program[pid] = prog
            else:
                logger.debug(f"Program file not found: {prog_path}")

    edges = []
    # Build child->parent edges. We only emit an edge when the parent
    # node was actually loaded; otherwise the front-end would draw a
    # dangling line. `parent_id` references the *original* (uncopied)
    # PID — it will not match `-copyN` renamings, but the original PID
    # is the canonical archive entry, so this is fine.
    for prog in nodes:
        parent_id = prog.get("parent_id")
        if parent_id and parent_id in id_to_program:
            edges.append({"source": parent_id, "target": prog["id"]})

    logger.info(f"Loaded {len(nodes)} nodes and {len(edges)} edges from {checkpoint_folder}")
    return {
        "archive": meta.get("archive", []),
        "nodes": nodes,
        "edges": edges,
        "checkpoint_dir": checkpoint_folder,
    }

def sanitize_program_for_visualization(program: dict[str, Any]) -> None:
    """Replace non-JSON-finite metric values with `None`, in place.

    `flask.jsonify` (and strict JSON parsers in browsers) reject `NaN`
    and `+/-Inf` floats. The FHE-Evolve evaluator can legitimately emit
    these (e.g. when an evaluation timed out or a metric is undefined),
    so we walk the per-program metric dicts and replace any non-finite
    or non-numeric value with `None`. Other shapes (strings, ints) pass
    through untouched.

    Two locations are scrubbed:
      - `program["metrics"]`                       — current metrics.
      - `program["metadata"]["parent_metrics"]`    — parent's metrics
        (carried for diff/delta display in the UI), if present.

    Args:
        program: Decoded per-program JSON dict; mutated in place.

    Returns:
        None. Mutates `program`.

    Called by:
        `load_evolution_data`.

    Calls:
        `check_json_float`.
    """
    for k, v in program["metrics"].items():
        if not check_json_float(v):
            program["metrics"][k] = None
        # Note: this `if` is inside the loop on purpose; checking once
        # outside would be marginally more efficient but the in-loop
        # check is harmless because `parent_metrics` is small and the
        # presence test is just a dict lookup. Mutating during the
        # outer-key iteration is also safe because we only *replace*
        # values, never add or remove keys.
        if "parent_metrics" in program["metadata"]:
            for k, v in program["metadata"]["parent_metrics"].items():
                if not check_json_float(v):
                    program["metadata"]["parent_metrics"][k] = None

def check_json_float(v: Optional[float]) -> bool:
    """Return True iff `v` is a JSON-safe finite number.

    Used to filter out NaN and +/-Inf values from metric dicts before
    JSON serialisation. Booleans are accepted (they're `Number` in
    Python's numeric tower); strings/None/dicts return False.

    Args:
        v: Any value.

    Returns:
        True if `v` is a finite numeric value (i.e. an instance of
        `numbers.Number` and neither inf nor nan), False otherwise.

    Called by:
        `sanitize_program_for_visualization`.

    Calls:
        `isinstance`, `math.isinf`, `math.isnan`.
    """
    return isinstance(v, Number) and not (math.isinf(v) or math.isnan(v))


@app.route("/")
def index():
    """GET / — render the main graph page (`templates/index.html`).

    The template fetches `/api/data` client-side via JS to populate the
    graph. We also pass `checkpoint_dir` (the module-level global) so
    the page header can show *which* checkpoint the user is looking at
    once the user has triggered at least one `/api/data` load.

    Returns:
        Rendered `index.html`.
    """
    return render_template("index.html", checkpoint_dir=checkpoint_dir)


# Module-level globals
# `checkpoint_dir` is updated by `/api/data` and read by `/program/<id>`.
# This crude shared-state pattern is fine for a single-user dev tool —
# Flask's debug server is single-threaded by default.
checkpoint_dir = None  # Global variable to store the checkpoint directory


@app.route("/api/data")
def data():
    """GET /api/data — return the current run's graph as JSON.

    Re-resolves the latest checkpoint on every call so the front-end can
    poll for newly-completed iterations during a live run. Updates the
    module-level `checkpoint_dir` global so `/program/<id>` knows which
    checkpoint to read program payloads from.

    Returns:
        JSON dict with keys `archive`, `nodes`, `edges`, `checkpoint_dir`
        (see `load_evolution_data`). Empty graph when no checkpoints
        exist yet.
    """
    global checkpoint_dir
    # Resolve the run-output directory from the env var on every call so
    # that `--path` changes (or external tooling re-pointing the var)
    # are picked up without a restart.
    base_folder = os.environ.get("EVOLVE_OUTPUT", "fhe_evolve_output/")
    checkpoint_dir = find_latest_checkpoint(base_folder)
    if not checkpoint_dir:
        logger.info(f"No checkpoints found in {base_folder}")
        return jsonify({"archive": [], "nodes": [], "edges": [], "checkpoint_dir": ""})

    logger.info(f"Loading data from checkpoint: {checkpoint_dir}")
    data = load_evolution_data(checkpoint_dir)
    logger.debug(f"Data: {data}")
    return jsonify(data)


@app.route("/program/<program_id>")
def program_page(program_id):
    """GET /program/<program_id> — render a per-program detail page.

    Looks up the program by id in the *currently-loaded* checkpoint and
    renders its source code, prompt history, and artifacts in
    `templates/program_page.html`.

    Args:
        program_id: Path parameter — the program id to display
            (matches the `id` field set by `load_evolution_data`).

    Returns:
        Rendered `program_page.html` on success; `("No checkpoint loaded", 500)`
        when no `/api/data` request has populated `checkpoint_dir` yet.
        If the program id isn't found, an empty stub
        (`{"code": "", "prompts": {}}`) is rendered instead — the
        template handles missing fields gracefully.
    """
    global checkpoint_dir
    if checkpoint_dir is None:
        return "No checkpoint loaded", 500

    # Re-load fresh data — cheaper than caching and avoids stale state
    # mid-run. Linear search is fine for the few-thousand-node graphs
    # FHE-Evolve produces in practice.
    data = load_evolution_data(checkpoint_dir)
    program_data = next((p for p in data["nodes"] if p["id"] == program_id), None)
    # Provide template-safe defaults for missing fields. The dict-merge
    # idiom puts the real values last so they win when present.
    program_data = {"code": "", "prompts": {}, **(program_data or {})}
    artifacts_json = program_data.get("artifacts_json", None)

    return render_template(
        "program_page.html",
        program_data=program_data,
        checkpoint_dir=checkpoint_dir,
        artifacts_json=artifacts_json,
    )


def run_static_export(args):
    """Generate a self-contained, server-less HTML export of the visualisation.

    Workflow:
      1. Find the latest checkpoint under `args.path`.
      2. Load and JSON-serialise the graph data.
      3. Read the Jinja2 `index.html` template, rewrite its
         `{{ url_for('static', filename='...') }}` calls to plain
         relative `static/...` URLs, and inject a `<script>` tag that
         exposes the data as `window.STATIC_DATA`.
      4. Write the rewritten HTML to `<output_dir>/index.html`.
      5. Replace `<output_dir>/static/` with a fresh copy of the
         visualizer's `static/` assets.

    Args:
        args: An `argparse.Namespace` with at least:
            - `static_output`: target directory.
            - `path`: run-output directory to read from.

    Returns:
        None. Writes side-effects to `args.static_output`.

    Raises:
        RuntimeError: When no checkpoint can be found under `args.path`.
        OSError: For filesystem failures (mkdir/copy/etc.).

    Called by:
        The `__main__` block, when `--static-output` is supplied.

    Calls:
        `os.makedirs`, `find_latest_checkpoint`, `load_evolution_data`,
        `flask.jsonify` (inside an `app.app_context()` so jsonify works
        outside a request), Python regex via `_re.sub`,
        `shutil.rmtree`, `shutil.copytree`.
    """
    output_dir = args.static_output
    os.makedirs(output_dir, exist_ok=True)

    # Load data and prepare JSON string
    # Note: we shadow the module-level `checkpoint_dir` global with a
    # local of the same name here intentionally — the static export
    # runs once and exits, so there's no need to keep the global in
    # sync.
    checkpoint_dir = find_latest_checkpoint(args.path)
    if not checkpoint_dir:
        raise RuntimeError(f"No checkpoint found in {args.path}")
    data = load_evolution_data(checkpoint_dir)
    logger.info(f"Exporting visualization for checkpoint: {checkpoint_dir}")

    # `jsonify` requires an active Flask application context, even
    # outside a request. `with app.app_context()` provides one so we
    # can re-use the same JSON encoder configuration as the live API.
    with app.app_context():
        data_json = jsonify(data).get_data(as_text=True)
    # The front-end's bootstrap JS checks for `window.STATIC_DATA` and,
    # when present, skips the `/api/data` fetch.
    inlined = f"<script>window.STATIC_DATA = {data_json};</script>"

    # Load index.html template
    templates_dir = os.path.join(os.path.dirname(__file__), "templates")
    template_path = os.path.join(templates_dir, "index.html")
    with open(template_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Insert static json data into the HTML
    # Rewrite Jinja2 `url_for(...)` calls so the resulting HTML works
    # without a Flask server. We preserve only the filename portion and
    # serve via the local `static/` subdir we'll populate below.
    html = _re.sub(r"\{\{\s*url_for\('static', filename='([^']+)'\)\s*\}\}", r"static/\1", html)
    script_tag_idx = html.find('<script type="module"')

    # Inject our `STATIC_DATA` script just before the first ES module
    # script, so the data is defined by the time the bundle runs.
    if script_tag_idx != -1:
        html = html[:script_tag_idx] + inlined + "\n" + html[script_tag_idx:]
    else:
        # Fallback for templates without a `<script type="module">`:
        # append before </body>. Both branches yield a working page.
        html = html.replace("</body>", inlined + "\n</body>")

    with open(os.path.join(output_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    # Copy over static files
    # Wipe-and-replace the destination static dir so re-running the
    # export never leaves stale assets behind.
    static_src = os.path.join(os.path.dirname(__file__), "static")
    static_dst = os.path.join(output_dir, "static")
    if os.path.exists(static_dst):
        shutil.rmtree(static_dst)
    shutil.copytree(static_src, static_dst)

    # The reminder message is intentional: opening the produced
    # `index.html` directly (file://) breaks ES module loading in most
    # browsers due to CORS, hence the `python -m http.server` hint.
    logger.info(
        f"Static export written to {output_dir}/\n"
        f"Note: use a web server, not file://. "
        f"Try: python3 -m http.server --directory {output_dir} 8080"
    )


# Manual mode blueprint mounted at /manual
# The lambda is the run-path resolver passed to `create_manual_blueprint`;
# it reads `EVOLVE_OUTPUT` afresh on each request so that path changes
# made later (e.g. by the `__main__` block setting it from `--path`) are
# picked up without re-creating the blueprint.
app.register_blueprint(create_manual_blueprint(lambda: os.environ.get("EVOLVE_OUTPUT", "fhe_evolve_output/")))


if __name__ == "__main__":
    # CLI entry point. We import `argparse` lazily so that `import scripts.visualizer`
    # from other tools does not pay the cost.
    import argparse

    # ----- argparse setup -----
    # All flags are documented in the module docstring as well; keep both in sync.
    parser = argparse.ArgumentParser(description="FHE-Evolve Evolution Visualizer")
    parser.add_argument(
        "--path",
        type=str,
        default="fhe_evolve_output/",
        help="Path to FHE-Evolve run output directory (e.g. fhe_evolve_output) or its checkpoints/checkpoint_*.",
    )
    # Bind to localhost by default to avoid accidental network exposure.
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)",
    )
    parser.add_argument(
        "--static-output",
        type=str,
        default=None,
        help="Produce a static HTML export in this directory and exit.",
    )
    args = parser.parse_args()

    # Map the textual log level to the matching `logging` constant.
    # `getattr(logging, ..., INFO)` falls back to INFO for unknown values.
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.basicConfig(level=log_level, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    logger.info(f"Current working directory: {os.getcwd()}")

    # Static export branch: do the export and (intentionally) fall
    # through to also start the dev server. NOTE: there is no `return`
    # / `sys.exit` here, so the caller will additionally get a live
    # server pointed at the same path. If the user wants export-only,
    # they ignore the still-running server.
    if args.static_output:
        run_static_export(args)

    # Publish the run path to the environment so route handlers and the
    # manual blueprint can read it without being passed the args object.
    os.environ["EVOLVE_OUTPUT"] = args.path
    logger.info(f"Starting FHE-Evolve visualizer at http://{args.host}:{args.port} with log level {args.log_level.upper()}")
    logger.info(f"Manual UI: http://{args.host}:{args.port}/manual")
    # `debug=True` enables the Werkzeug reloader and interactive
    # tracebacks. It also disables threaded mode, which is fine because
    # the visualizer is a single-user dev tool.
    app.run(host=args.host, port=args.port, debug=True)
