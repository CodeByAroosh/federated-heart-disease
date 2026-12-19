"""Fail-closed Flower SuperNode quarantine controller.

Trusted incident JSON files placed in security/incidents/ identify a hospital.
Dry-run is the default. Pass --apply to permanently unregister its SuperNode.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECURITY_DIR = PROJECT_ROOT / "security"
INCIDENT_DIR = SECURITY_DIR / "incidents"
CONFIG_PATH = SECURITY_DIR / "quarantine_config.json"
AUDIT_PATH = SECURITY_DIR / "quarantine_audit.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    # utf-8-sig accepts both plain UTF-8 and PowerShell's common UTF-8 BOM.
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def load_config() -> dict[str, Any]:
    config = read_json(CONFIG_PATH)
    profile = config.get("superlink_profile")
    node_ids = config.get("node_ids")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("Set 'superlink_profile' in security/quarantine_config.json")
    if not isinstance(node_ids, dict):
        raise ValueError("Set 'node_ids' as a hospital-center-to-Flower-node-ID map")
    return config


def completed_incident_ids() -> set[str]:
    completed: set[str] = set()
    if not AUDIT_PATH.exists():
        return completed
    with AUDIT_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("outcome") == "revoked":
                completed.add(str(row.get("incident_id", "")))
    return completed


def append_audit(row: dict[str, Any]) -> None:
    SECURITY_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def process_incident(path: Path, config: dict[str, Any], apply: bool) -> bool:
    incident = read_json(path)
    incident_id = str(incident.get("incident_id", "")).strip()
    center_id = str(incident.get("center_id", "")).strip()
    reason = str(incident.get("reason", "")).strip()
    if not incident_id or not center_id or not reason:
        raise ValueError(
            f"{path.name} must contain incident_id, center_id, and reason"
        )

    if incident_id in completed_incident_ids():
        print(f"Already revoked for incident {incident_id}; skipping {path.name}")
        return True

    node_id = str(config["node_ids"].get(center_id, "")).strip()
    if not node_id or node_id.startswith("<"):
        raise ValueError(
            f"No Flower node ID configured for center {center_id}; "
            "update security/quarantine_config.json first"
        )

    profile = str(config["superlink_profile"])
    command = ["flwr", "supernode", "unregister", node_id, profile]
    print(
        f"{'APPLY' if apply else 'DRY RUN'}: hospital center {center_id}, "
        f"Flower node {node_id}, incident {incident_id}"
    )
    print(f"Reason: {reason}")
    print("Command: " + subprocess.list2cmdline(command))
    if not apply:
        return False

    if shutil.which("flwr") is None:
        raise RuntimeError("'flwr' is not on PATH; activate the project's .venv first")

    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True)
    outcome = "revoked" if result.returncode == 0 else "failed"
    audit = {
        "timestamp_utc": utc_now(),
        "incident_id": incident_id,
        "center_id": center_id,
        "flower_node_id": node_id,
        "superlink_profile": profile,
        "reason": reason,
        "outcome": outcome,
        "return_code": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }
    append_audit(audit)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    if result.returncode != 0:
        print("Quarantine failed; leave this hospital out of training manually.", file=sys.stderr)
        return False
    print(
        "SuperNode unregistered. Flower will reject its future requests; "
        "reconnecting requires issuing and registering a new key pair."
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true", help="watch the incidents folder")
    mode.add_argument("--once", action="store_true", help="process current incident files once (default)")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually revoke the Flower node; default is a safe dry run",
    )
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")

    if args.apply:
        print("WARNING: unregistering is permanent for this key; rejoining requires a new key pair.")

    try:
        config = load_config()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    INCIDENT_DIR.mkdir(parents=True, exist_ok=True)
    seen_this_process: set[Path] = set()
    while True:
        files = sorted(INCIDENT_DIR.glob("*.json"))
        for path in files:
            if path in seen_this_process:
                continue
            try:
                process_incident(path, config, args.apply)
            except Exception as error:
                print(f"Could not process {path.name}: {error}", file=sys.stderr)
            seen_this_process.add(path)
        if not args.watch:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
