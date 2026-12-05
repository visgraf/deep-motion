#!/bin/bash
# #43 P-D30 follow-up (Code, post hoc on mf3d_r3, not declared): baselines for mf3d_r3's support and precision columns
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-43/logs/mf3d_baseline_r3.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-43/mf3d_baseline.py --workers 12 --out docs/runs/dm-issue-43/mf3d_baseline_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files; mf3d_baseline.py not yet committed)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
