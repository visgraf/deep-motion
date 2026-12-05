#!/bin/bash
# #47 step A's follow-up (Code's, post hoc, not declared): step A's curve split by the true edge and MF1b's zone
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-47/logs/step_a_split_r3.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-47/step_a_split.py --workers 12 --out docs/runs/dm-issue-47/step_a_split_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
