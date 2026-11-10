"""
request_log.py - one structured (JSON) log line per API request (plan M3.9 monitoring)

Purpose: Cloud Run sends everything a container prints to Cloud Logging, and a line that is a
         JSON object becomes a structured entry: `severity` sets its level, `message` its
         summary, and every other key is a field of jsonPayload that can be filtered and
         counted. The log-based metrics and the dashboard in docs/monitoring.md are built on
         these fields. What Cloud Run measures by itself (requests, latency, instances) does
         not include what happens inside a request: how many candidates came back valid, how
         many outputs were not valid JSON, how fast the model decoded, whether scoring worked.
Inputs:  fields from main.py's middleware and endpoints; env GCP_PROJECT (to link a line to
         its Cloud Run request log through the trace id)
Outputs: one JSON line on stdout per /v1/* request
Run:     not a script; used by api_service/main.py

Logged per request: event, request_id, method, path, status, latency_ms, plus what the
endpoint adds (model, candidates, json_failures, tok_per_s, scores, ...). Never logged: the
client's IP and the brief's free text (product, details, audience): only its options.
"""

import json
import os
import sys
import time


def severity_for(status: int) -> str:
    """Cloud Logging level: 5xx is our failure, 4xx the caller's (or the rate limit)."""
    if status >= 500:
        return "ERROR"
    if status >= 400:
        return "WARNING"
    return "INFO"


def trace_field(trace_header: str | None) -> dict:
    """{"logging.googleapis.com/trace": ...} from Cloud Run's X-Cloud-Trace-Context header,
    so Logs Explorer shows this line under the request it belongs to; {} when not on GCP."""
    project = os.getenv("GCP_PROJECT", "").strip()
    trace_id = (trace_header or "").split("/")[0].strip()
    if not (project and trace_id):
        return {}
    return {"logging.googleapis.com/trace": f"projects/{project}/traces/{trace_id}"}


def emit(severity: str, message: str, **fields) -> None:
    """Write one log entry as a single JSON line (Cloud Logging parses it on arrival)."""
    entry = {"severity": severity, "message": message, "time": _now_iso(), **fields}
    # default=str: never let an odd value (a Path, a numpy float) break the request
    print(json.dumps(entry, default=str, ensure_ascii=False), file=sys.stdout, flush=True)


def _now_iso() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"
