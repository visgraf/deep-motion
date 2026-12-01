#!/bin/bash
# #41 render test: a reproducibility control (the original scene, looks 50-52, 128 spp), then the turn with the diffuse floor
cd /home/lvelho/rd/deep-motion
COMMON="--path turn90 --start 0.897,0.459,90 --height 1.6 --step 0.01 --width 720 --device OPTIX --drop-exr"
run() {  # log, command...
    L=$1; shift
    echo "$(date -Is) \$ $* (at $(git rev-parse --short HEAD); tree $(git status --porcelain --untracked-files=no | wc -l) changed files)" > $L
    /usr/bin/time -v "$@" >> $L 2>&1
    rc=$?
    echo "$(date -Is) exit $rc" >> $L
    return $rc
}
run runs/s16-logs/render_repro_original.log .venv/bin/python -m deep stage5b2-render $COMMON --blend scenes/classroom/classroom_eye.blend --spp 128 --run runs/r3-turn-repro --seed-base 25000 --first 50 --last 52 || exit 1
run runs/s16-logs/render_floordiffuse_128.log .venv/bin/python -m deep stage5b2-render $COMMON --blend scenes/classroom/classroom_eye_floor_diffuse.blend --spp 128 --run runs/r3-turn-floordiffuse --seed-base 25000 || exit 2
run runs/s16-logs/render_floordiffuse_1024.log .venv/bin/python -m deep stage5b2-render $COMMON --blend scenes/classroom/classroom_eye_floor_diffuse.blend --spp 1024 --run runs/r3-turn-floordiffuse-1024 --seed-base 28000 || exit 3
