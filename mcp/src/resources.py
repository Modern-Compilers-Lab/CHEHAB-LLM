"""MCP resources provider for CHEHAB server."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from adapter.chehab_runner_impl import ChehabRunner
from constants import ALLOWED_ARTIFACTS
from jobs import JobManager

_BENCH_ARTIFACT_RE = re.compile(r"^chehab://benchmark/([A-Za-z0-9_]+)/artifact/([a-z\-]+)$")
_JOB_LOG_RE = re.compile(r"^chehab://jobs/([0-9a-fA-F\-]+)/log$")


@dataclass(frozen=True)
class ResourceContent:
    uri: str
    mime_type: str
    text: str

    def to_payload(self) -> dict[str, str]:
        return {
            "uri": self.uri,
            "mimeType": self.mime_type,
            "text": self.text,
        }


class ResourceProvider:
    """Handles MCP resources/list, resources/templates/list and resources/read."""

    def __init__(self, runner: ChehabRunner, jobs: JobManager) -> None:
        self._runner = runner
        self._jobs = jobs

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "chehab://benchmarks",
                "name": "Benchmarks",
                "description": "List of benchmarks and configuration paths.",
                "mimeType": "application/json",
            },
            {
                "uri": "chehab://config",
                "name": "Server Config",
                "description": "CHEHAB MCP runtime configuration.",
                "mimeType": "application/json",
            },
            {
                "uri": "chehab://jobs",
                "name": "Jobs",
                "description": "Current and completed background jobs.",
                "mimeType": "application/json",
            },
        ]

    def list_templates(self) -> list[dict[str, Any]]:
        return [
            {
                "uriTemplate": "chehab://benchmark/{name}/artifact/{artifact}",
                "name": "Benchmark Artifact",
                "description": "Read generated files, logs, or metrics for a benchmark.",
                "mimeType": "application/json",
            },
            {
                "uriTemplate": "chehab://jobs/{job_id}/log",
                "name": "Job Log",
                "description": "Read detailed status and output for a background job.",
                "mimeType": "application/json",
            },
        ]

    def read_resource(self, uri: str) -> ResourceContent:
        if uri == "chehab://benchmarks":
            payload = {
                "benchmarks": self._runner.list_benchmarks(),
                "workspace": self._runner.global_status()["workspace_root"],
                "build_dir": self._runner.global_status()["build_dir"],
            }
            return ResourceContent(uri=uri, mime_type="application/json", text=json.dumps(payload, indent=2))

        if uri == "chehab://config":
            payload = self._runner.global_status()
            return ResourceContent(uri=uri, mime_type="application/json", text=json.dumps(payload, indent=2))

        if uri == "chehab://jobs":
            jobs = [record.to_public_dict() for record in self._jobs.list()]
            return ResourceContent(uri=uri, mime_type="application/json", text=json.dumps({"jobs": jobs}, indent=2))

        bench_match = _BENCH_ARTIFACT_RE.match(uri)
        if bench_match:
            benchmark = bench_match.group(1)
            artifact = bench_match.group(2)
            if artifact not in ALLOWED_ARTIFACTS:
                raise ValueError(f"Unsupported artifact {artifact!r}")

            artifact_data = self._runner.get_benchmark_artifact(benchmark, artifact)
            if isinstance(artifact_data, str):
                mime_type = "text/plain" if artifact.startswith("generated-he") else "application/json"
                text = artifact_data
            else:
                mime_type = "application/json"
                text = json.dumps(artifact_data, indent=2)
            return ResourceContent(uri=uri, mime_type=mime_type, text=text)

        job_match = _JOB_LOG_RE.match(uri)
        if job_match:
            job_id = job_match.group(1)
            record = self._jobs.get(job_id)
            if record is None:
                raise ValueError(f"Unknown job id: {job_id}")
            payload = record.to_public_dict()
            payload["logs"] = record.logs
            return ResourceContent(uri=uri, mime_type="application/json", text=json.dumps(payload, indent=2))

        raise ValueError(f"Unknown resource URI: {uri}")
