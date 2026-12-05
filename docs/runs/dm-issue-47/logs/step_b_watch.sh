#!/bin/bash
# #47 P-D34: watches step_b.py --r3 (the process tree under the pid given, the driver's /usr/bin/time) for the issue's stop rule (past 90 min, or memory above 32 GB: stop and report).
# Every 15 s it logs the elapsed time and the run's process tree's summed PSS (shared pages counted once: the memory the
# run uses) and summed RSS (shared pages counted in every process: an upper bound), in GB (1e9 bytes). Above a limit it
# terminates the run's processes (not /usr/bin/time, so the driver still records the exit) and says why; it does the
# same when STOP_PATTERN appears in STOP_LOG (P-D35's added stop rule: a failed baseline check).
cd /home/lvelho/rd/deep-motion
W=${W:-docs/runs/dm-issue-47/logs/step_b_r3_mem.log}
LIMIT_S=${LIMIT_S:-5400}                                   # 90 min
LIMIT_KB=${LIMIT_KB:-31250000}                             # 32 GB = 32e9 bytes, in KiB
STOP_LOG=${STOP_LOG:-}                                     # optional: the run's log, and a line in it that stops the run
STOP_PATTERN=${STOP_PATTERN:-}                             # (P-D35: "FAIL baseline", a failed baseline check)
t0=$(date +%s)
root=$1                                                    # the driver's /usr/bin/time process
[ -z "$root" ] || ! kill -0 "$root" 2>/dev/null && { echo "$(date -Is) no process $root to watch" > $W; exit 1; }
echo "$(date -Is) watching pid $root and its descendants ($(tr '\0' ' ' < /proc/$root/cmdline)); limits ${LIMIT_S} s, PSS ${LIMIT_KB} KiB" > $W
maxp=0
while kill -0 $root 2>/dev/null; do
  pids=$(ps -eo pid=,ppid= | awk -v root=$root '{p[$1]=$2} END {for (k in p) {x=k; while (x>1) {if (x==root) {print k; break}; x=p[x]}}}')
  read pss rss n <<< $(for p in $pids; do awk '/^Pss:/{s=$2} /^Rss:/{r=$2} END{print s+0, r+0}' /proc/$p/smaps_rollup 2>/dev/null; done | awk '{s+=$1; r+=$2; n++} END {print s+0, r+0, n+0}')
  el=$(( $(date +%s) - t0 ))
  [ "$pss" -gt "$maxp" ] && maxp=$pss
  awk -v d="$(date -Is)" -v t=$el -v p=$pss -v r=$rss -v n=$n 'BEGIN{printf "%s t=%ds pss=%.2fGB rss=%.2fGB procs=%d\n", d, t, p*1024/1e9, r*1024/1e9, n}' >> $W
  hit=0
  [ -n "$STOP_LOG" ] && [ -n "$STOP_PATTERN" ] && grep -q "$STOP_PATTERN" "$STOP_LOG" 2>/dev/null && hit=1
  if [ "$pss" -gt "$LIMIT_KB" ] || [ "$el" -gt "$LIMIT_S" ] || [ "$hit" = 1 ]; then
    why=$([ "$hit" = 1 ] && echo "'$STOP_PATTERN' in the run's log" || { [ "$pss" -gt "$LIMIT_KB" ] && echo "memory above the limit" || echo "past the time limit"; })
    echo "$(date -Is) STOP: $why; terminating the run" >> $W
    for p in $pids; do [ "$p" != "$root" ] && kill -TERM $p 2>/dev/null; done
    break
  fi
  sleep ${PERIOD:-15}
done
echo "$(date -Is) done; peak PSS $(awk -v p=$maxp 'BEGIN{printf "%.2f", p*1024/1e9}') GB" >> $W
