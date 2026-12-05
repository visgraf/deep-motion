#!/bin/bash
# #41 run 2: why T1a fails on the fresh path's sector psi 15-60 (Code's diagnostic after the verdict)
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-41/logs/t1a_fresh.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-41/t1a_fresh.py --workers 12 --out docs/runs/dm-issue-41/t1a_fresh.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files; script uncommitted until this record's commit)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
