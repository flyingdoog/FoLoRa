#!/system/bin/sh
# N5 supervisor: npu-gemm-server plus the trainer, restarted together after a server crash.
# A DSP error aborts npu-gemm-server inside ggml (it cannot be caught); the trainer then sees EOF on the socket (or no
# reply within NPU_TIMEOUT) and stops with NpuServerError. This script restarts the server, waits until it listens
# again (weights loaded, self-check passed) and restarts the trainer, which resumes from its newest checkpoint
# (train_personal.py --save-steps N --resume auto): a crash costs at most N optimizer steps plus the restart.
# Not restarted: a trainer that fails while the server is alive (e.g. NpuConfigError: wrong server for this model), a run
# the memory guard killed (guard.sh writes a "guard" line to its log before it kills trainer and server), and a server
# death right after MemAvailable fell below LOW_MEM_MB (likely the low-memory killer): restarting would recreate the
# memory pressure that once rebooted a phone through system_server's watchdog.
# POSIX sh (Android's mksh on the phone; dash, busybox sh or bash elsewhere).
# usage: supervise.sh <run dir>
#   <run dir>/server.sh    runs the server in the foreground (exec npu-gemm-server ...)    -> server-<i>.log
#   <run dir>/trainer.sh   runs the trainer in the foreground, with --resume auto          -> train-<i>.log, train.log
#   env MAX_RESTARTS (3), START_WAIT (900 s for "listening"), POLL (2 s),
#       RESTART_DELAY (15 s before a restarted server starts: a crashed DSP session may take seconds to come back),
#       START_TRIES (3 start attempts per restart; the first start gets one; a self-check refusal, status 2, gets one),
#       GUARD_LOG (<run dir>/guard.jsonl), LOW_MEM_MB (0 = off), RESTART_MEM_MB (0 = off: MemAvailable needed within
#       RESTART_MEM_WAIT = 60 s of a crash before restarting)
# writes <run dir>/sup.log (events), pid (trainer), server.pid, restarts (count), exit (0: the trainer finished; else its
# exit status, 90: the server did not start, 91: too many restarts, 92: memory: guard fired, server died under memory
# pressure or MemAvailable did not recover); removes <run dir>/.on at the end (guard.sh stops)
d=${1:?run dir}
MAX_RESTARTS=${MAX_RESTARTS:-3}; START_WAIT=${START_WAIT:-900}; POLL=${POLL:-2}
RESTART_DELAY=${RESTART_DELAY:-15}; START_TRIES=${START_TRIES:-3}
GUARD_LOG=${GUARD_LOG:-$d/guard.jsonl}; LOW_MEM_MB=${LOW_MEM_MB:-0}; RESTART_MEM_MB=${RESTART_MEM_MB:-0}
RESTART_MEM_WAIT=${RESTART_MEM_WAIT:-60}
log() { echo "$(date +%s) $*" >> "$d/sup.log"; }
alive() {  # running, not a zombie (an exited child stays visible to kill -0 until the shell reaps it)
  [ -n "$1" ] && [ -r "/proc/$1/stat" ] || return 1
  st=$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -c1)
  [ -n "$st" ] && [ "$st" != Z ] && [ "$st" != X ]
}
memavail_mb() { awk '/^MemAvailable/ { print int($2 / 1024) }' /proc/meminfo 2>/dev/null; }
guard_hits() { n=$(grep -c '"guard"' "$GUARD_LOG" 2>/dev/null); echo "${n:-0}"; }
stop_server() {  # TERM, then KILL; never blocks on a process stuck in the driver
  [ -n "$spid" ] || return 0
  if alive "$spid"; then
    kill "$spid" 2>/dev/null
    n=0; while alive "$spid" && [ $n -lt 10 ]; do sleep 1; n=$((n + 1)); done
    if alive "$spid"; then
      kill -9 "$spid" 2>/dev/null
      n=0; while alive "$spid" && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
    fi
    if alive "$spid"; then log "server pid $spid still there 40 s after SIGKILL (stuck in the driver?): not waiting for it"; return 0; fi
  fi
  wait "$spid" 2>/dev/null
  return 0
}
finish() { stop_server; echo "$1" > "$d/exit"; rm -f "$d/.on"; log "exit $1"; exit "$1"; }
start_server() {  # start_server <i>: 0 = listening; else 1 with $src = its exit status (124: not listening in time)
  sh "$d/server.sh" >> "$d/server-$1.log" 2>&1 &
  spid=$!
  echo $spid > "$d/server.pid"
  t=0
  while ! grep -q listening "$d/server-$1.log" 2>/dev/null; do
    if ! alive "$spid"; then
      wait "$spid" 2>/dev/null; src=$?
      log "server $1 exited before listening (status $src): $(tail -1 "$d/server-$1.log" 2>/dev/null)"
      return 1
    fi
    if [ $t -ge "$START_WAIT" ]; then log "server $1 not listening after $START_WAIT s"; src=124; stop_server; return 1; fi
    sleep 1; t=$((t + 1))
  done
  log "server $1 listening after ${t}s (pid $spid)"
  return 0
}

i=0; spid=""; tries=1
echo 0 > "$d/restarts"
log "start (max restarts $MAX_RESTARTS)"
while :; do
  : > "$d/server-$i.log"
  a=1
  until start_server $i; do
    if [ "$src" = 2 ]; then log "server $i refused to start (self-check failed): not retrying"; finish 90; fi
    [ $a -ge $tries ] && finish 90
    a=$((a + 1))
    log "server $i: start attempt $a of $tries in $RESTART_DELAY s"
    sleep "$RESTART_DELAY"
    echo "== supervise.sh: start attempt $a" >> "$d/server-$i.log"
  done
  g0=$(guard_hits)
  sh "$d/trainer.sh" > "$d/train-$i.log" 2>&1 &
  tpid=$!
  echo $tpid > "$d/pid"
  ln -sf "train-$i.log" "$d/train.log" 2>/dev/null || cp "$d/train-$i.log" "$d/train.log"
  log "trainer $i started (pid $tpid)"
  noted=0; sdied=0; lowt=0
  while alive "$tpid"; do
    if [ "$LOW_MEM_MB" -gt 0 ]; then
      m=$(memavail_mb)
      if [ -n "$m" ] && [ "$m" -lt "$LOW_MEM_MB" ]; then
        [ $lowt = 0 ] && log "MemAvailable $m MB, below $LOW_MEM_MB MB"
        lowt=$(date +%s)
      fi
    fi
    if [ $noted = 0 ] && ! alive "$spid"; then log "server $i died while the trainer runs"; noted=1; sdied=$(date +%s); fi
    sleep "$POLL"
  done
  wait "$tpid"; rc=$?
  log "trainer $i exited with status $rc"
  if [ "$rc" = 0 ]; then finish 0; fi
  if [ "$(guard_hits)" -gt "$g0" ]; then
    log "the memory guard killed the run ($(grep '"guard"' "$GUARD_LOG" | tail -1 | cut -c1-160)): not restarting into the same memory pressure"
    finish 92
  fi
  crash=0
  alive "$spid" || crash=1
  [ $crash = 1 ] && [ $sdied = 0 ] && sdied=$(date +%s)
  grep -q NpuServerError "$d/train-$i.log" 2>/dev/null && crash=1
  if [ $crash = 0 ]; then log "trainer failed with the server alive: not a server crash, stopping"; finish "$rc"; fi
  if [ $lowt -gt 0 ] && [ $sdied -gt 0 ] && [ $((sdied - lowt)) -le 30 ]; then
    log "the server died $((sdied - lowt)) s after MemAvailable was below $LOW_MEM_MB MB (low-memory killer?): not restarting"
    finish 92
  fi
  stop_server
  if [ $i -ge "$MAX_RESTARTS" ]; then log "server crashed, $i restarts used: giving up"; finish 91; fi
  if [ "$RESTART_MEM_MB" -gt 0 ]; then
    n=0
    while m=$(memavail_mb); [ "${m:-0}" -lt "$RESTART_MEM_MB" ] && [ $n -lt "$RESTART_MEM_WAIT" ]; do sleep 2; n=$((n + 2)); done
    if [ "${m:-0}" -lt "$RESTART_MEM_MB" ]; then log "MemAvailable ${m:-?} MB, below $RESTART_MEM_MB MB $n s after the crash: not restarting"; finish 92; fi
  fi
  i=$((i + 1)); tries=$START_TRIES
  echo $i > "$d/restarts"
  log "server crash: restart $i in $RESTART_DELAY s (the trainer resumes from its newest checkpoint)"
  sleep "$RESTART_DELAY"
done
