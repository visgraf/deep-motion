#!/bin/bash
# #43 P-D25: own_support.py on R3 (development; a diagnostic, no tracking; reads MF3a's arrays in runs/mf3a/)
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-43/logs/own_support_r3.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-43/own_support.py --r3 --workers 12 --out docs/runs/dm-issue-43/own_support_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
