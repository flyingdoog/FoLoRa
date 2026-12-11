#!/bin/sh
# Tests of supervise.sh with stand-in server and trainer scripts (no ggml, no Python), under any POSIX shell:
#   crash     the server is killed while the trainer runs; the trainer exits with NpuServerError; the supervisor must
#             restart both, the second trainer "resumes" and finishes: exit 0, restarts 1
#   fail      the trainer fails with the server alive (NpuConfigError): not a crash, exit = the trainer's status
#   nostart   the server exits before listening: exit 90
#   giveup    the server dies every time: MAX_RESTARTS=1 -> exit 91
#   flaky     after a crash the restarted server fails its first start attempt: the second attempt (after
#             RESTART_DELAY) listens and the run finishes: exit 0, restarts 1
#   refuse    after a crash the restarted server refuses to start (status 2: self-check failed): no more attempts, 90
#   guard     the memory guard writes its "guard" line and kills trainer and server: no restart, exit 92
#   lowmem    the server dies while MemAvailable is below LOW_MEM_MB (low-memory killer): no restart, exit 92
#   nomem     after a crash MemAvailable stays below RESTART_MEM_MB: no restart, exit 92
# usage: SH=<shell> sh test_supervise.sh [workdir]   (e.g. SH="busybox sh", SH=dash, SH=mksh; default sh)
SH=${SH:-sh}
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:-/tmp/suptest.$$}
fail=0
export RESTART_DELAY=1 POLL=1
check() {  # check <name> <condition text> <test expression...>
  n=$1; shift; what=$1; shift
  if "$@"; then echo "ok   $n: $what"; else echo "FAIL $n: $what"; sed 's/^/     /' "$W/$n/sup.log"; fail=1; fi
}
setup() {  # setup <name> <server body> <trainer body>
  d=$W/$1; rm -rf "$d"; mkdir -p "$d"
  printf '%s\n' "$2" > "$d/server.sh"
  printf '%s\n' "$3" > "$d/trainer.sh"
}
LOOP='echo listening; while :; do sleep 1; done'
# a trainer that runs until the server dies, then fails as npu_linear does; restarted, it finds its checkpoint
TRAINER='d=@D@
if [ -f $d/ckpt ]; then echo RESUME $d/ckpt; sleep 1; exit 0; fi
touch $d/ckpt
while kill -0 $(cat $d/server.pid) 2>/dev/null && [ $(sed "s/.*) //" /proc/$(cat $d/server.pid)/stat | cut -c1) != Z ]; do sleep 1; done
echo "npu_linear.NpuServerError: connection lost"; exit 1'
trainer() { echo "$TRAINER" | sed "s|@D@|$W/$1|"; }
killer() {  # kill the server (SIGKILL) once the trainer has its checkpoint
  ( d=$W/$1; for i in $(seq 1 60); do [ -f $d/ckpt ] && break; sleep 1; done; sleep 2; kill -9 $(cat $d/server.pid) ) &
}

# crash
setup crash "exec $SH -c '$LOOP'" "$(trainer crash)"
killer crash
MAX_RESTARTS=2 $SH "$HERE/supervise.sh" "$W/crash"
wait
check crash "exit 0 after 1 restart" [ "$(cat $W/crash/exit)" = 0 -a "$(cat $W/crash/restarts)" = 1 ]
check crash "second trainer resumed" grep -q RESUME "$W/crash/train-1.log"

# fail: a configuration error with a live server
setup fail "exec $SH -c '$LOOP'" "echo 'npu_linear.NpuConfigError: the server s projection list (3) differs'; exit 3"
MAX_RESTARTS=2 $SH "$HERE/supervise.sh" "$W/fail"
check fail "exit 3, no restart" [ "$(cat $W/fail/exit)" = 3 -a "$(cat $W/fail/restarts)" = 0 ]
check fail "server stopped" sh -c "! kill -0 \$(cat $W/fail/server.pid) 2>/dev/null"

# nostart: the server never listens
setup nostart "echo 'no device HTP0'; exit 1" "exit 0"
MAX_RESTARTS=2 $SH "$HERE/supervise.sh" "$W/nostart"
check nostart "exit 90" [ "$(cat $W/nostart/exit)" = 90 ]

# giveup: the server dies under every trainer
setup giveup "exec $SH -c 'echo listening; sleep 2; exit 134'" "d=$W/giveup
while kill -0 \$(cat \$d/server.pid) 2>/dev/null && [ \$(sed 's/.*) //' /proc/\$(cat \$d/server.pid)/stat | cut -c1) != Z ]; do sleep 1; done
echo NpuServerError; exit 1"
MAX_RESTARTS=1 $SH "$HERE/supervise.sh" "$W/giveup"
check giveup "exit 91 after 1 restart" [ "$(cat $W/giveup/exit)" = 91 -a "$(cat $W/giveup/restarts)" = 1 ]

# flaky: start 1 listens, start 2 (first attempt of restart 1) fails, start 3 listens
setup flaky "n=\$(cat $W/flaky/starts 2>/dev/null || echo 0); n=\$((n + 1)); echo \$n > $W/flaky/starts
if [ \$n = 2 ]; then echo 'ggml_hexagon: session open failed'; exit 1; fi
exec $SH -c '$LOOP'" "$(trainer flaky)"
killer flaky
MAX_RESTARTS=2 START_TRIES=3 $SH "$HERE/supervise.sh" "$W/flaky"
wait
check flaky "exit 0 after 1 restart and 3 server starts" [ "$(cat $W/flaky/exit)" = 0 -a "$(cat $W/flaky/restarts)" = 1 -a "$(cat $W/flaky/starts)" = 3 ]
check flaky "second start attempt logged" grep -q "start attempt 2 of 3" "$W/flaky/sup.log"

# refuse: the restarted server fails its self-check (status 2): not retried
setup refuse "n=\$(cat $W/refuse/starts 2>/dev/null || echo 0); n=\$((n + 1)); echo \$n > $W/refuse/starts
if [ \$n -ge 2 ]; then echo 'npu-gemm-server: refusing to start'; exit 2; fi
exec $SH -c '$LOOP'" "$(trainer refuse)"
killer refuse
MAX_RESTARTS=2 START_TRIES=3 $SH "$HERE/supervise.sh" "$W/refuse"
wait
check refuse "exit 90 after 2 server starts" [ "$(cat $W/refuse/exit)" = 90 -a "$(cat $W/refuse/starts)" = 2 ]

# guard: guard.sh's kill (its log line first, then SIGKILL to both)
setup guard "exec $SH -c '$LOOP'" "$(trainer guard)"
( d=$W/guard; for i in $(seq 1 60); do [ -f $d/ckpt ] && break; sleep 1; done; sleep 1
  echo '{"time": 1, "guard": "MemAvailable below 1 GB for 30 s: killing trainer and server"}' >> $d/guard.jsonl
  kill -9 $(cat $d/pid) $(cat $d/server.pid) ) &
MAX_RESTARTS=2 $SH "$HERE/supervise.sh" "$W/guard"
wait
check guard "exit 92, no restart" [ "$(cat $W/guard/exit)" = 92 -a "$(cat $W/guard/restarts)" = 0 ]

# lowmem: every MemAvailable sample is "low" (limit far above any machine's memory)
setup lowmem "exec $SH -c '$LOOP'" "$(trainer lowmem)"
killer lowmem
MAX_RESTARTS=2 LOW_MEM_MB=1000000000 $SH "$HERE/supervise.sh" "$W/lowmem"
wait
check lowmem "exit 92, no restart" [ "$(cat $W/lowmem/exit)" = 92 -a "$(cat $W/lowmem/restarts)" = 0 ]

# nomem: MemAvailable never reaches RESTART_MEM_MB after the crash
setup nomem "exec $SH -c '$LOOP'" "$(trainer nomem)"
killer nomem
MAX_RESTARTS=2 RESTART_MEM_MB=1000000000 RESTART_MEM_WAIT=2 $SH "$HERE/supervise.sh" "$W/nomem"
wait
check nomem "exit 92, no restart" [ "$(cat $W/nomem/exit)" = 92 -a "$(cat $W/nomem/restarts)" = 0 ]

[ $fail = 0 ] && echo "all supervise.sh tests passed ($SH)" || echo "supervise.sh tests FAILED ($SH)"
exit $fail
