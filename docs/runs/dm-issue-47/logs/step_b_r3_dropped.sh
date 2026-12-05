#!/bin/bash
# #47 P-D35 step B with MF1's capture test dropped: step_b.py on R3 (development; tracks every seed with T1, MF2 with
# P-D19's sigma^ model, and with mirrored poses), with the watchdog for the issue's stop rules (step_b_watch.sh: past
# 90 min, above 32 GB, or a failed baseline check; its log step_b_r3_dropped_mem.log)
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-47/logs/step_b_r3_dropped.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-47/step_b.py --r3 --workers 12 --capture dropped --out docs/runs/dm-issue-47/step_b_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1 &
tp=$!
W=docs/runs/dm-issue-47/logs/step_b_r3_dropped_mem.log STOP_LOG=$L STOP_PATTERN="FAIL baseline" PERIOD=5 \
  docs/runs/dm-issue-47/logs/step_b_watch.sh $tp &
wp=$!
wait $tp
rc=$?
echo "$(date -Is) exit $rc" >> $L
wait $wp
exit $rc
