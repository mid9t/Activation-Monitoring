#!/bin/zsh
# Run a Modal job detached and watch it until it ends.
#
#   scripts/modal_watch.sh <local.log> <app.log> <limit_seconds> <modal run args...>
#   e.g. scripts/modal_watch.sh run.log app.log 5700 src/amon/cache/modal_app.py --mode full --smoke-image-id im-...
#
# Starts `modal run --detach <args>` (the app outlives a dropped connection), follows the app's
# container logs with `modal app logs -f`, and stops the app by ID at the first failure in
# either log, or once <limit_seconds> have passed since launch (set it from the approved spend
# ceiling; 0 means no limit). Ends when the app is stopped. Client heartbeat warnings in the
# local log are ignored: a detached app does not depend on the client.
# MODAL (the modal binary) and MODAL_POLL (seconds between checks) can be overridden.

local_log=$1; app_log=$2; limit=$3; shift 3
repo=${0:A:h:h}
M=${MODAL:-$repo/.venv/bin/modal}
poll=${MODAL_POLL:-10}
PY=${PYTHON:-python3}
cd $repo
: > $local_log; : > $app_log
t0=$(date +%s)
PYTHONPATH=src $M run --detach "$@" >> $local_log 2>&1 &
run_pid=$!
app=""; logs_pid=""

stop_app() {
  echo "WATCHER: $1, stopping $app at $(date +%H:%M:%S)" >> $local_log
  [[ -n $app ]] && $M app stop $app -y >> $local_log 2>&1
  kill $run_pid $logs_pid 2>/dev/null
}

app_state() {
  $M app list --json 2>/dev/null | $PY -c "import json,sys; print(next((a['state'] for a in json.load(sys.stdin) if a['app_id']=='$1'),'unknown'))" 2>/dev/null
}

while true; do
  if [[ -z $app ]]; then
    app=$(grep -oE "ap-[A-Za-z0-9]+" $local_log | head -1)
    if [[ -n $app ]]; then
      echo "WATCHER: app $app" >> $local_log
      $M app logs -f $app >> $app_log 2>&1 &
      logs_pid=$!
    fi
  fi
  if grep -qE "Traceback|failed during startup|crash-looping|PreflightError|OverflowStop|Runner failed" $app_log \
     || grep -qE "uncaught exception|Runner failed|failed during startup|crash-looping" $local_log; then
    stop_app "failure seen"; break
  fi
  if (( limit > 0 && $(date +%s) - t0 > limit )); then
    stop_app "time limit ${limit}s reached"; break
  fi
  if [[ -z $app ]] && ! kill -0 $run_pid 2>/dev/null; then
    echo "WATCHER: modal run exited before an app started" >> $local_log; break
  fi
  if [[ -n $app ]] && ! kill -0 $run_pid 2>/dev/null && [[ $(app_state $app) == stopped ]]; then
    echo "WATCHER: app stopped; local client exited; done at $(date +%H:%M:%S)" >> $local_log
    kill $logs_pid 2>/dev/null
    break
  fi
  sleep $poll
done
echo "WATCHER: end, elapsed $(( $(date +%s) - t0 ))s" >> $local_log
