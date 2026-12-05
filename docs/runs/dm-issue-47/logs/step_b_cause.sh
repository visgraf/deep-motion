#!/bin/bash
# #47: why step B's baseline check failed (Code's, post hoc): one reference's MF1c seeds tracked both ways, against MF3a
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-47/logs/step_b_cause.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-47/step_b_cause.py --path straight --ref 50 --out docs/runs/dm-issue-47/step_b_cause.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
