#!/bin/bash
# #41 render test: T0 on the straight path and the floor-diffuse turn (a diagnostic: no selection drawn), then the diagnostics
cd /home/lvelho/rd/deep-motion
D=docs/runs/dm-issue-41/floor-diffuse
mkdir -p $D/logs
run() {  # log, command...
    L=$1; shift
    echo "$(date -Is) \$ $* (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
    /usr/bin/time -v "$@" >> $L 2>&1
    rc=$?
    echo "$(date -Is) exit $rc" >> $L
    return $rc
}
run $D/logs/stage16_T0.log .venv/bin/python -X faulthandler -m deep stage16 --tiers T0 --r128 runs/r3-straight --r1024 runs/r3-straight-1024 --turn128 runs/r3-turn-floordiffuse --turn1024 runs/r3-turn-floordiffuse-1024 --workers 12 --out $D
echo "stage16 T0 exit $? (1 = no term selected, expected either way: nothing is drawn from it)"
run $D/logs/t0_cause.log .venv/bin/python -X faulthandler docs/runs/dm-issue-41/t0_cause.py --record $D/stage16_T0.json --turn128 runs/r3-turn-floordiffuse --turn1024 runs/r3-turn-floordiffuse-1024 --arrays runs/s16-logs/t0_cause_arrays_floordiffuse.npz --out $D/t0_cause.txt || exit 2
run $D/logs/t0_turn.log .venv/bin/python -X faulthandler docs/runs/dm-issue-41/t0_turn.py --arrays runs/s16-logs/t0_cause_arrays_floordiffuse.npz --turn1024 runs/r3-turn-floordiffuse-1024 --out $D/t0_turn.txt || exit 3
