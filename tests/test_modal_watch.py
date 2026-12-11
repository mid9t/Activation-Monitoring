"""scripts/modal_watch.sh, driven by a fake `modal`: it stops the app at the first failure or at the
time limit, ignores client heartbeat warnings, and ends cleanly when the app stops."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WATCH = ROOT / "scripts" / "modal_watch.sh"

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="the watcher is a zsh script")

FAKE = """#!/bin/sh
echo "$@" >> "{calls}"
case "$1 $2" in
  "run --detach")
    echo "View run at https://modal.com/apps/x/main/ap-FAKE123"
    {run_body}
    ;;
  "app logs") {logs_body} ;;
  "app list") echo '[{{"app_id": "ap-FAKE123", "state": "{state}"}}]' ;;
  "app stop") echo stopped ;;
esac
"""


def _watch(tmp_path, *, run_body="sleep 30", logs_body="sleep 30", state="running", limit=0, timeout=40):
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "modal"
    fake.write_text(FAKE.format(calls=calls, run_body=run_body, logs_body=logs_body, state=state))
    fake.chmod(0o755)
    env = dict(os.environ, MODAL=str(fake), MODAL_POLL="0.2", PYTHON=shutil.which("python3"))
    local, app = tmp_path / "local.log", tmp_path / "app.log"
    subprocess.run([str(WATCH), str(local), str(app), str(limit), "job.py", "--mode", "x"],
                   env=env, timeout=timeout, check=True)
    return local.read_text(), calls.read_text()


def test_stops_the_app_at_the_first_container_failure(tmp_path):
    local, calls = _watch(tmp_path, logs_body='echo "Traceback (most recent call last):"; sleep 30')
    assert "WATCHER: failure seen, stopping ap-FAKE123" in local
    assert "app stop ap-FAKE123 -y" in calls
    assert "run --detach job.py --mode x" in calls and "app logs -f ap-FAKE123" in calls


def test_stops_the_app_at_the_time_limit(tmp_path):
    local, calls = _watch(tmp_path, limit=1)
    assert "WATCHER: time limit 1s reached, stopping ap-FAKE123" in local
    assert "app stop ap-FAKE123 -y" in calls


def test_ignores_client_heartbeat_warnings_and_ends_when_the_app_stops(tmp_path):
    body = 'echo "Loop attempt for heartbeat failed"; echo "Traceback (most recent call last):"; exit 0'
    local, calls = _watch(tmp_path, run_body=body, logs_body="exit 0", state="stopped")
    assert "WATCHER: app stopped; local client exited; done" in local
    assert "app stop" not in calls
