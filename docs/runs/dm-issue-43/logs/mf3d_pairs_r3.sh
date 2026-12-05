#!/bin/bash
# #43 P-D31: mf3d_pairs.py on R3 (development; a measurement, no tracking, nothing judged; reads MF3a's arrays in runs/mf3a/)
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-43/logs/mf3d_pairs_r3.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-43/mf3d_pairs.py --r3 --workers 12 --out docs/runs/dm-issue-43/mf3d_pairs_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
