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
