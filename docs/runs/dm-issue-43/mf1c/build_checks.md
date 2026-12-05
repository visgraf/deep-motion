# MF1c's build checks (#43, P-D26; Chat sandbox, 2026-12-05)

The code: `deep/mflow.py` (`SETTINGS_C`, `own_support`, the test in `detect`), `deep/mtrack.py` (the detector in
`_one_reference` and `evaluate_path`, the rows reported beside the rule, `_random_control`), `deep/e2e.py`
(`fuse_fast`), `deep/confirm.py` (`model_gate`), `deep/__main__.py` (`stage16 --detector C`).

1. **MF1b is unchanged.** `detect(SETTINGS_B)` on the fixture room's line, references 50 and 100: every array equal
   (`np.array_equal`, nan equal), before (`7592af2`) and after the change. Same keys.
2. **MF1c's selection is the composition tested on R3.** `detect(SETTINGS_C)["detected"]` equals
   `detected_before_zone & ~maxf(jump, 6) & (support_map(I) >= 0.04)`, with `support_map` from `own_support.py`
   (references 50 and 100: 42,105 and 41,658 features). Control: it differs from the 6 px zone alone (45,640 and
   45,136).
3. **Stage 16 with MF1b is unchanged.** `stage16 --dry-run --n-refs 1 --max-seeds 3000 --model-rel 0.015`, at `7592af2`
   (a worktree) and on the changed code: the two records are identical, ignoring timings, the commit stamp, and the new
   `detector_name`. Control: one count changed by one is detected.
4. **The light fusion equals `cf.models`.** `cf.model_gate` against `cf.models` at 0.5 m, on MF1b's seeds at their own
   depth and at the true depth (fixture line, references 50 and 100): 1,877 and 4,919 confirmed cells, the same share
   right and gate. In each MF1c stage run the same check runs on the rule's T1 model, with a control.
5. **MF1c through the stage.** `stage16 --dry-run --detector C --n-refs 1 --max-seeds 3000 --model-rel 0.015`
   (`stage16_all_C_dry_fixture.json`, `.log`) runs end to end. With one reference no cell is confirmed, so the gates
   are not evaluated and the controls on empty models cannot fail: plumbing only.
