#!/usr/bin/env python3
"""Relay shared metrics.jsonl to online W&B from an internet-connected host.

Each complete line is logged independently against trainer_step, without setting
W&B's own history step. The trainer needs no network. Raw logs remain untouched.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starVLA.training.trainer_utils.wandb_metrics import PRIMARY_METRICS, select_wandb_metrics


class MetricsFormatError(ValueError):
    """A complete metrics line violates the input contract."""


class JsonlReader:
    """Read only newline-terminated records; acknowledge after successful log."""

    def __init__(self, path, offset=0):
        self.path = Path(path)
        self.offset = offset

    def next_record(self):
        if not self.path.exists():
            return None
        with self.path.open("rb") as handle:
            if os.fstat(handle.fileno()).st_size < self.offset:
                raise MetricsFormatError("Metrics file was truncated")
            handle.seek(self.offset)
            line = handle.readline()
            if not line.endswith(b"\n"):
                return None
            end = handle.tell()
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError) as error:
            raise MetricsFormatError("Invalid complete JSON line") from error
        if (not isinstance(record, dict)
                or type(record.get("step")) is not int
                or not isinstance(record.get("metrics"), dict)):
            raise MetricsFormatError("Expected integer step and metrics dictionary")
        return record, end

    def acknowledge(self, end):
        self.offset = end

    def has_partial_line(self):
        return self.path.exists() and self.path.stat().st_size > self.offset


def stable_run_id(config):
    name = config.get("run_id")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Configuration must contain a nonempty run_id")
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:20]


def public_config(value):
    """Redact common credential fields before uploading a training config."""
    if isinstance(value, dict):
        return {key: ("[redacted]" if any(word in str(key).lower()
                    for word in ("password", "secret", "api_key", "access_token", "auth_token"))
                else public_config(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [public_config(item) for item in value]
    return value


def write_state(path, state):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def training_status(run_dir):
    try:
        value = json.loads((run_dir / "train_status.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None  # File may still be getting created/replaced.
    return value.get("status") if isinstance(value, dict) else None


def forward_available(run, reader, save_cursor):
    """Retain failed or partial records; acknowledge each successful log call."""
    count = 0
    while True:
        item = reader.next_record()
        if item is None:
            return count
        record, end = item
        metrics = select_wandb_metrics(record["metrics"])
        if metrics:
            run.log({**metrics, "trainer_step": record["step"]})
        reader.acknowledge(end)
        save_cursor(record["step"])
        count += 1


def relay(args, wandb_module=None, sleep=time.sleep):
    import yaml

    config = yaml.safe_load(args.config.read_text())
    if not isinstance(config, dict):
        raise ValueError("Expected YAML configuration mapping")
    run_id = stable_run_id(config)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.run_dir / "wandb_relay.json"
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    if previous and (previous.get("id") != run_id
                     or previous.get("project") != args.project
                     or previous.get("entity") != args.entity):
        raise ValueError("Existing relay belongs to a different run/project/entity")
    offset = previous.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid saved relay cursor")
    state = {"id": run_id, "url": previous.get("url"), "status": "starting",
             "project": args.project, "entity": args.entity, "offset": offset,
             "last_trainer_step": previous.get("last_trainer_step")}
    write_state(state_path, state)
    reader = JsonlReader(args.run_dir / "metrics.jsonl", offset)
    if wandb_module is None:
        import wandb as wandb_module
    run = None

    def save_cursor(step):
        state.update(offset=reader.offset, last_trainer_step=step, status="running")
        state.pop("error_type", None)
        write_state(state_path, state)

    def retry(error):
        # Exception messages may contain authentication headers or signed URLs.
        state.update(status="network_retry", error_type=type(error).__name__)
        write_state(state_path, state)
        print(f"W&B relay retry ({type(error).__name__}); raw metrics retained.",
              file=sys.stderr, flush=True)
        sleep(args.poll_seconds)

    try:
        while run is None:
            try:
                run = wandb_module.init(
                    project=args.project, entity=args.entity, id=run_id,
                    name=config["run_id"], resume="allow", mode="online",
                    config=public_config(config), dir=str(args.run_dir),
                    settings=wandb_module.Settings(silent=True, console="off", x_disable_stats=True),
                )
                run.define_metric("trainer_step", hidden=True)
                for metric in PRIMARY_METRICS:
                    run.define_metric(metric, step_metric="trainer_step")
                state.update(url=run.url, status="running")
                write_state(state_path, state)
            except Exception as error:
                run = None
                retry(error)
        while True:
            try:
                forward_available(run, reader, save_cursor)
            except MetricsFormatError:
                raise
            except Exception as error:
                retry(error)
                continue
            terminal = training_status(args.run_dir)
            if terminal in ("completed", "failed") and not reader.has_partial_line():
                # Drain again after reading terminal status to close the race
                # with a final metric appended immediately before that status.
                if reader.next_record() is not None:
                    continue
                exit_code = 0 if terminal == "completed" else 1
                try:
                    run.finish(exit_code=exit_code)
                except Exception as error:
                    retry(error)
                    continue
                state.update(status=terminal, offset=reader.offset)
                state.pop("error_type", None)
                write_state(state_path, state)
                return exit_code
            sleep(args.poll_seconds)
    except KeyboardInterrupt:
        state.update(status="interrupted", offset=reader.offset)
        write_state(state_path, state)
        if run is not None:
            run.finish(exit_code=130)
        return 130
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, offset=reader.offset)
        write_state(state_path, state)
        if run is not None:
            run.finish(exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--entity")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=5)
    args = parser.parse_args()
    if args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive")
    try:
        return relay(args)
    except Exception as error:
        print(f"W&B relay failed ({type(error).__name__}); raw metrics retained.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
