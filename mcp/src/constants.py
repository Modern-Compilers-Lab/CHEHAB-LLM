"""Constants used by the CHEHAB MCP server."""

SERVER_NAME = "chehab-mcp"
SERVER_VERSION = "0.1.0"
SUPPORTED_PROTOCOL_VERSION = "2025-11-25"
ACCEPTED_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    ["2025-11-25", "2025-06-18"]
)

DEFAULT_MAX_OUTPUT_BYTES = 2_000_000
DEFAULT_MAX_CONTENT_LENGTH = 8_000_000
DEFAULT_TIMEOUT_SECONDS = 1_800.0
DEFAULT_MAX_WORKERS = 4

DEFAULT_CLEANUP_TMP_FILES = True
DEFAULT_CLEANUP_VECLANG_RUNS = True
DEFAULT_MAX_ERROR_MESSAGE_LENGTH = 5_000
DEFAULT_STDIO_HEADER_TIMEOUT_SECONDS: float | None = None
DEFAULT_JOB_SHUTDOWN_TIMEOUT_SECONDS = 10.0

TEMP_SUBDIR_NAME = ".mcp_tmp"
VECLANG_RUNS_SUBDIR = "veclang_runs"
VECLANG_RUNTIME_SUBPATH = ("benchmarks", "veclang_runtime")
VECLANG_RUNTIME_EXECUTABLE = "veclang_runtime"
HE_TEMPLATE_SUBDIR = "he_template"
HE_TEMPLATE_FILES: tuple[str, ...] = ("CMakeLists.txt", "main.cpp", "utils.cpp", "utils.hpp")
FHE_RL_MODULE = "fhe_rl"
DEFAULT_AGENTIC_TRACE_DIR = "results"
AGENTIC_TRACE_FILENAME = "agentic_mcp_trace.jsonl"
MATPLOTLIB_CONFIG_SUBDIR = "matplotlib-chehab"

ALLOWED_ARTIFACTS = {
    "generate-io-log",
    "compile-log",
    "compile-metrics",
    "he-build-log",
    "he-run-log",
    "he-run-metrics",
    "generated-he-cpp",
    "generated-he-hpp",
}
