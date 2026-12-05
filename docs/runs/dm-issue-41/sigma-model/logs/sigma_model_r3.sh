#!/bin/bash
cd /home/lvelho/rd/deep-motion
L=docs/runs/dm-issue-41/sigma-model/logs/sigma_model_r3.log
CMD=".venv/bin/python -X faulthandler docs/runs/dm-issue-41/sigma_model.py --r3 --workers 12 --out docs/runs/dm-issue-41/sigma-model/sigma_model_r3.txt"
echo "$(date -Is) \$ $CMD (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
/usr/bin/time -v $CMD >> $L 2>&1
rc=$?
echo "$(date -Is) exit $rc" >> $L
exit $rc
