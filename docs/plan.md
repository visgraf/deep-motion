# deep-motion: depth from motion along curved paths

The plan, as decided by Luiz in Chat on 2026-11-16. Its editable original is a Claude doc,
"M6 reformulated: depth from motion along curved paths"; this file is the repository's record (rule 3). Decisions
taken later are added under "Decisions", numbered P-D1, P-D2, …

## Context

M6 asks for depth from motion along a smooth curved path. M6a's tests (visgraf/foveal-motion #21, #22; Chat sandbox,
calibration room; records in `docs/runs/issue-22/`) showed that the geometry gains, but extending M4's matcher does not
deliver the gain.

- **T0 (geometry).** The law about each frame's own epipole matches the exact projection to about 1e-12, and reduces to
  M4 when the epipole is on the axis. A both5 window on an arc spreads its epipoles over ±W·s/(2R), whatever the
  sensor's orientation.
- **T1 (pure rotation).** Derotation with the recorded poses is exact (1e-11°). It cannot remove the resolution cost:
  the reference's central degree, seen by a frame turned 30°, has six times the noise floor's residual.
- **T2 (crab dolly, epipole off the fovea).** M6's matcher equals M4 on M4's own run, decision for decision. The oracle
  shows the geometry's gain: the fovea becomes fully usable at 0.5 px once the epipole is 10° off, against 0.004 on
  the dolly.
- **T2 (RGB).** The matcher became more accurate as the epipole moved off (median error 0.61 to 0.30 %) but accepted
  less (field usable 0.34 to 0.27). The loss sits where the motion crosses M4's radial windows.
- **Option A (rectification about the epipole).** Accepted 0.302 against 0.320 at 6× the cost. It did not cure the
  loss.

The brainstorm that followed concluded that extending M4's representation is the wrong road. M6 needs a representation
built on the nature of the motion itself.

## Principles

**What transfers from biology, and what doesn't.** Marr's three levels keep the domains apart. The computational
theory (multi-view geometry) transfers completely: it is physics. Representations and algorithms transfer only as
hypotheses to test. Implementation does not transfer. The log-polar retina is an anatomical fact. Matching in
log-polar coordinates was a computational choice that suited forward motion; T2 showed it doesn't carry over once the
gaze is free.

**The ledger.** Every borrowing from biology is recorded with its claimed computational benefit and the evidence for
it.

| Borrowed feature | Claimed benefit | Status |
| --- | --- | --- |
| Foveation and log-polar coordinates under forward motion | Uniform radial flow, so cheap, well-shaped matching | Shown (M3, M4) |
| Fovea at the focus of expansion | None: the worst place for depth | Refuted (T0, T2 oracle) |
| Gaze decoupled from heading | A large depth gain in the fovea | Geometry yes (T2 oracle), matcher no (T2 RGB) |
| Fixation during motion | Fovea matched against fovea, epipole far away | Predicted only (T0 estimate) |
| Different time scales across the field | Sampling rate matched to each region's parallax rate | Proposed (this brainstorm) |

**Avoid correspondence rather than solve it.** Biology samples densely in time, fixates and tracks, and works sparsely
and by task. Discrete looks 10 cm apart turn correspondence into a search that a continuously sampling eye mostly
never faces.

**Time scales.** For a point 3 m away, 20° from the epipole, a 10 cm step moves it about 13 px in the fovea and 1.5 px
at 30° eccentricity (estimates). A 1 cm step moves it about 1.3 and 0.15 px. Regions with different parallax rates
want different sampling rates in time, which is what the eye does.

**Caution: representation is necessary but not sufficient.** Option A was the straight-line instance of the
formulation below, and it did not rescue T2's RGB. Real matching stays the hardest problem. As in the project's
binocular work, the formulation is built and judged with an oracle (perfect matcher) first, and real matching comes
last.

## The formulation

**Choose coordinates in which the motion is a shift.** Log-polar worked for M4 because forward translation, seen from
a camera on the heading, becomes a uniform shift in q = ln tan e for each axial inverse depth. That gave both the 1-D
search (one hypothesis, one shift) and the temporal reading (slit-scan traces). The generalisation is to adapt the
coordinates to the symmetry of the motion.

**Primitives.** A path of constant curvature κ = 1/R, travelled at constant speed with the head locked to the
tangent, is the orbit of a one-parameter group of rigid motions. One family covers three primitives:

| Primitive | κ | Group | Canonical coordinates | Depth invariant | Blind set |
| --- | --- | --- | --- | --- | --- |
| Line | 0 | translation | epipolar-plane pencil about the path line: plane angle ω, u = cot ψ | D, distance from the path line | the path line (focus of expansion and its opposite) |
| Arc | between 0 and ∞ | rotation about an axis offset by R | concentric mosaics: arc position θ, slit angle β to the tangent | ρ, distance from the turn axis | none for range (stage 3): the turn axis is stationary in the head, but every other range along its ray moves |
| Pivot | ∞ | rotation about the eye | azimuth relative to the heading | none: no parallax | everything |

**What the coordinates give.**

- *Line:* after moving t, u′ = u − t/D. A point's trace is a straight line in (t, u) with slope 1/D, for any gaze; the
  gaze only selects which rays the sensor covers.
- *Arc:* the rays at angle β to the tangent are all tangent to the circle of radius R cos β. A point at radius ρ
  appears in slit β at θ_P + f(β, ρ). Between two slits the disparity is a uniform shift in θ that depends on ρ alone.
- *Both:* the image sequence is stationary in time. Points with the same invariant leave traces that are time-shifts
  of each other. A depth hypothesis is one trace kernel for the whole field, and matching is a 1-D search over the
  invariant.
- *Trace-scan:* the slit-scan generalises to sampling the space-time volume along the trace a hypothesis predicts. The
  right hypothesis is the one along which appearance stays constant.

**On the Riemann sphere** (Luiz's question, 2026-11-19, in Chat; checks M1–M4 with controls in
[`deep/moebius.py`](../deep/moebius.py), all passing at `c7d755d`, Chat sandbox,
[record](runs/dm-issue-11/moebius_selftest.json)). Project the viewing sphere stereographically with the focus of
expansion at z = 0 and its opposite at ∞, and write ℓ = ln |z| = ln tan(ψ/2).

- *Rotations of the eye are Möbius maps:* SO(3) sits inside PSL(2, ℂ) as its unitary part, and a rotation preserves the
  cross-ratio of any four directions at any depths (M3). The pivot is an elliptic Möbius flow about the vertical, which
  is why it carries no depth.
- *Translation is not a Möbius map, but follows the hyperbolic ones.* The hyperbolic maps z ↦ kz fixing the focus of
  expansion and its opposite move every point along a meridian, the line's epipolar great circle, by the same shift
  in ℓ. A unit-speed translation moves each point along the same meridian at dℓ/dt = 1/r (M1). It is the hyperbolic
  generator weighted pointwise by inverse range, and depth is exactly what breaks the Möbius structure.
- *The line's coordinate is ℓ's sinh:* u = cot ψ = −sinh ℓ. A finite translation shifts sinh ℓ by t/D: the straight
  trace u′ = u − t/D (M2). M4's q = ln tan ψ ≈ ℓ + ln 2 near the focus of expansion, which is why log-tangent behaved
  as a shift in the fovea and less so towards 45°.
- *The arc is their sum:* at each instant, the turn's elliptic field (depth-free) plus the translation's 1/r-weighted
  hyperbolic field about the tangent (M4). Depth on an arc is a trace's departure from the turn-in-place diagonal.
- *Echoes to check in the literature:* PSL(2, ℂ) is the Lorentz group acting on the celestial sphere, where a boost is a
  hyperbolic Möbius map (aberration; Penrose 1959). Log-polar coordinates, w = log z, turn the hyperbolic and
  elliptic maps about the same fixed points into translations, which is the usual reading of Schwartz's retino-cortical
  log-polar map.

**Möbius Flow** (P-D11, 2026-11-30; checks F1–F5 in [`deep/mflow.py`](../deep/mflow.py)). The traces work with the
group: finite motions, which are Möbius maps only for rotations, so translations needed primitives. The flow works with
its Lie algebra, where the structure is exact for every rigid motion and every smooth path. In the stereographic
coordinate z, with frame (e1, e2, f) and the focus of expansion at 0 (e1 = left, e2 = up gives z = −z of
`deep/moebius.py`):

- *Any motion.* A head with angular velocity a and velocity v sees a point at inverse range ρ move by
  ż = −½ [ρ P_v(z) − i P_a(z)], with P_w(z) = w_c − 2w₃z − w̄_c z² and w_c = w₁ + i w₂. Both terms are holomorphic
  quadratics, generators in sl(2, ℂ): P_v the boost along v (hyperbolic), i P_a the rotation (elliptic). Each depth sees
  its own infinitesimal Möbius map, and depth is one real coordinate on a known line of generators (F1).
- *A planar path, head on the tangent,* per unit arc length: dz/ds = ρz − (κ(s)/2)(1 + z²), a real Riccati equation
  with generator ½[[ρ, −κ], [κ, −ρ]] in sl(2, ℝ). The path enters only through its curvature (F2). Line, arc and pivot
  are κ = 0, constant and ∞; primitives come back only as the osculating ones.
- *The turn's instantaneous horopter.* The generator is hyperbolic for r < R and elliptic for r > R. Its fixed points
  are the eye-level circle through the eye and the turn centre (r = R sin ψ) and the vertical turn axis (F3): the shape
  of the binocular theoretical horopter, with the turn centre as fixation point.
- *Detection.* The rotation carries no depth and is removed exactly; what changes is ΔI ≈ −ρ Δs ⟨∇I, Λ⟩, Λ = −½P_v.
  Its square over the noise is the Fisher information for ρ from one step.
- *Depth edges.* Möbius fields are the holomorphic ones, so ∂/∂z̄ removes every rotation:
  ∂_z̄ ż = −½ (∂_z̄ρ) P_v (F4; Koenderink and van Doorn's deformation component).
- *The aperture problem.* On a line, an edge parallel to the path stays in its epipolar plane; on a curve it does not.
  In the plane of motion it stays blind on any planar path (F5).
- *What it does not buy.* With known poses exact reprojection always works; the structure gives the exact split into
  depth-free and depth-carrying motion, rotation-free quantities, closed forms in κ(s) and design rules. A1 showed that
  one step is too imprecise as an estimate (12–16 % median at 2 cm on R1): precision comes from the length of a track.
- *The stages.* MF1, the detector and initializer (#38); MF2, a causal inverse-depth tracker (oracle first, then
  against N); MF3, depth edges ranged from each side, with occlusion predicted; MF4, a demo on the L-tour.

**General paths.** A general path is approximated by a sequence of (κ, length) pieces, joined by clothoids later if
curvature continuity matters. With known poses, a hypothesis's trace is exact on any path. The symmetry buys
uniformity and legibility, not correctness. The integration window lives inside one piece, which reconciles the action
with the representation.

**Prior art to check.** Epipolar-plane image analysis (Bolles, Baker, Marimont), concentric mosaics (Shum, He), stereo
panoramas from one moving camera (Peleg, Ben-Ezra), crossed-slits projections (Zomet, Feldman, Peleg, Weinshall). As
far as we know, none treats depth from motion along composed paths in this way; this needs a literature search before
it is claimed.

## The sensor

**Any sensor design is acceptable, as long as it does the job.** The foveated eye was an inspiration, not a
requirement. In the synthetic realm every design is just a choice of rays to trace, including non-uniform sampling in
space and in time.

**Candidate: a heading-locked slit fan.** A fan of vertical slits at angles β to the path tangent, laid out in the
canonical coordinates of the current primitive. It is locked to the heading, not to the gaze.

- **Time sampling per slit.** Lateral slits (β near ±90°) see the fastest parallax, about 0.2° per cm at 3 m, so they
  want centimetre steps. Slits near the heading see almost none and can be sampled every 10 cm or more.
- **Resolution by usefulness.** Lateral slits carry the most depth per metre travelled.
- **The gaze sensor stays separate.** A foveated eye can remain for attention and recognition, reading depth from a
  shared map. Remapping the foveated sensor's periphery to canonical coordinates is a middle option.

Rendering a slit fan needs rays outside fov-render's current sensors: either a new fov-render sensor (an issue there)
or a small tracer of our own.

## Decisions

All taken by Luiz in Chat on 2026-11-16.

1. **Problem.** Depth from motion along a curved path stays M6's focus. Binocular vision, transitions between regimes
   and the action policy are relevant but deferred.
2. **Representation.** Coordinates adapted to the motion's symmetry, giving 1-D search and direct temporal analysis
   (trace-scans).
3. **Paths.** Compositions of primitives: lines, arcs and pivots, parametrised by curvature. General paths are
   approximated by them.
4. **Sensor.** Any design that does the job, including non-uniform sampling in space and time.
5. **Quantities.** Estimate and integrate in the primitive's invariant (D on a line, ρ on an arc). Report, fuse and
   gate in world 3D and range along the ray, for continuity with M4.
6. **Order.** Formulation first, judged with an oracle (perfect matcher). Real matching comes last, with Luiz's ideas
   for it still to be discussed.
7. **No T2c.** M4a-style fixtures under the crab geometry are dropped.
8. **Where.** The work continues in this repository, visgraf/deep-motion, forked from foveal-motion at `08db383`
   (foveal-motion's M-D19).

Later decisions, numbered P-D1, P-D2, …:

- **P-D1** (Luiz, 2026-11-16, in Chat; #4). The slit fan is rendered on fov-render's existing Panorama sensor.
  Columns are slits, and per-slit time sampling is emulated by decimating dense looks. A `SlitFan` sensor in
  fov-render only if cost bites.
- **P-D2** (Luiz, 2026-11-16, in Chat; #4). Stage 5 is split. 5a (Chat) builds the oracle evaluation on short windows
  in the sandbox: a line, an arc and a pivot. 5b (Code) runs the full windows and a composed path at the design
  resolution on the GPU.
- **P-D3** (Luiz, 2026-11-16, in Chat; #5). 5b is split in two. **5b.1** (Code, #6, now): 5a's line, arc and pivot at
  the design resolution (0.1°/px), 1 m windows at 1 cm steps, with 5a's commands. **5b.2** (#7): Chat first builds
  and tests the composed path (line, arc, line; the reference look sliding along it) and the fusion into world 3D,
  gated in range, at 0.5°/px in the calibration room; then Code runs it at the design resolution in the calibration
  room and the Classroom.
- **P-D4** (Luiz, 2026-11-21, in Chat; #27). The process standard **S1**, [`docs/standard.md`](standard.md), is in
  force: each run declares a task profile (dry, fixture, oracle, ablation, build) before data, and its record carries
  it. Within it:
  - **errors first:** the model is the cells confirmed by references at least 0.5 m apart (provisional until #28), and
    its error gate is cells right ≥ 99.5 %, overall and in each sector of ψ the ray set includes; coverage comes second;
  - **noise:** a matcher may use the sensor's noise level σ, a calibration like its intrinsics;
  - **CLAUDE.md:** rule 7 and the project facts name the standard (approved);
  - **next:** the first run under S1 tests the confirmation distance (#28); after it, a test demo on the Classroom's
    straight path, as a video and PLY clouds.
- **P-D5** (Luiz, 2026-11-21, in Chat; #28). After stage 12 (#28):
  - **S2:** in S1's gate, a sector of ψ under 1,000 cells is listed as unverified and no longer blocks a pass; the gate
    still fails if any evaluated part fails (`docs/standard.md`, Versions);
  - **measure before the demo:** stage 12b compares two confirmation rules, the same 2 cm cell (S1's) and an estimate
    within 2 cm of the cell, at spans 0, 0.2, 0.5, 0.8 and 1.0 m; Luiz then picks the rule;
  - **the demo** on the Classroom's straight path, video and PLY, shows N1024 alone.
- **P-D6** (Luiz, 2026-11-21, in Chat, after stage 12b: "pick the option that gives the best result"; Chat's pick,
  #28). For the demo (#29), N1024's model uses the **within-2 cm rule**, references **at least 1.0 m apart**, and the ray
  set **ψ 1–120°**.
  - **Why:** by S1's rule 4, errors first, then coverage. On the full field, N1024 fails S2's gate under every rule and
    span; its failures sit in 120–180°.
  - **Without 120–180°** (estimated from stage 12b's per-sector counts, Code, `stage12b.json`):
    - within 2 cm at 1.0 m: 18,448 cells, 99.80 % right, every sector at least 5 cells clear of the line;
    - within 2 cm at 0.8 m: 35,008 cells, but its 60–120° sector exactly on the line;
    - the same-cell rule: 7,612 cells at 0.8 m and 2,866 at 1.0 m.
  - **Not a validation:** the rule, span and ray set were chosen on the data the demo shows. Testing them needs a path
    they were not chosen on.
  - **S2's defaults are unchanged** (same cell, 0.5 m, ψ 1–179°); the demo declares the three as departures.
- **P-D7** (Luiz, 2026-11-21, in Chat, after demo D3, #29). The opposite test: **coverage first.**
  - **Why:** S2's model covered 3.8 % of the surface, too little. Every cell N reported covered 17.1 % at 97.77 % right,
    an acceptable error.
  - **The question:** how far coverage can be pushed within a usable reconstruction, perhaps beyond 17 %.
  - **Stage 13a (#31):** from the caches, with no new matching. Anchor sources, ray sets and truth-free filters are
    reported as a frontier at 98, 97 and 95 % right.
  - **Then:** Luiz picks the floor that counts as usable. New matching follows if the frontier stops short, then a demo
    of the chosen map.
- **P-D8** (Luiz, 2026-11-21, in Chat, after stage 13a, #31): "the middle ground". The usable floor is **97 % right**,
  with the map that covers most at that floor: **N1024 joined with N on ±0.2 m windows, rays 1–179°, cells with at
  least 3 neighbours.**
  - **On the straight path** (measured, Code, `stage13a.json`): 284,561 cells, 97.91 % right, 26.5 % coverage, 3,679
    gross errors (over 25 %). That is 1.55 times demo D3's every cell (17.1 % at 97.77 %).
  - **By sector:** 99.0–99.1 % right in 0–60°, 96.5–96.8 % at the sides (60–165°).
  - **Next:** demo D4 of this map, video and PLY (#32).
  - **Not a validation:** like P-D6, it was chosen on the data the demo shows.
- **P-D9** (Luiz, 2026-11-21, in Chat, after demo D4, #32). **Validate on the tour,** by redoing demo D2 (#23) on the
  Classroom's L-tour, the straight path's first 2 m then the turn.
  - **The demo** stands the perfect matcher beside the coverage map (P-D8), renders the match video's 3-D maps in the
    scene's RGB colours, and writes the PLY files.
  - **First, N on curved paths.** N runs only where a reference's whole window is on one line. On the tour, 18 of the
    32 references touch the turn's arc and are refused, and the other 14 lie where the settings were chosen. So N is
    extended to arcs first (#34), then the demo (D5).
- **P-D10** (Luiz, 2026-11-21, in Chat; #34). Go on to D5 with G0 recorded as failed on its ζ bound alone; its cause is
  found, and its bound is not moved.
- **P-D11** (Luiz, 2026-11-30, in Chat; #38). **From Möbius Traces to Möbius Flow.**
  - **The idea** (Luiz): first detect the instantaneous changes that the head's motion makes in the images of a static
    scene; they should give good trackable features for a sparse reconstruction.
  - **The reading he accepted:** the flow detects features and initializes their depth; tracks along the path do the
    estimating. The instantaneous change, once the rotation is removed exactly (a Möbius map), is the parallax alone.
  - **First step: MF1,** the detector and initializer (#38), on R3's straight path and turn.
  - **The next note:** the link between the turn's instantaneous horopter and binocular vision goes into it.
- **P-D12** (Luiz, 2026-11-30, on #38). MF1's amendments, made after the dry run and before any Classroom data, are
  accepted:
  - two Gauss–Newton steps at the exact projection for the current ρ̂;
  - Keys' bicubic sampling;
  - a model term of 1.5 % of ρ̂ in σ̂;
  - the unit tests on a room band-limited in the image.

  Code's run (about 15–30 min of CPU, estimated) is approved. If D1 fails in the cones near the heading, the remedy (a
  model term in pixels, or S2's ray set from ψ ≥ 15°) is chosen after the Classroom numbers.
- **P-D13** (Luiz, 2026-11-30, in Chat, after stage 15's Classroom run; #38, #39). He accepted Chat's three recommendations:
  - **the heading cones:** S2's ray set narrowed to ψ 15–165° (declared on #39);
  - **foreground fattening:** an edge zone taken from the flow's own estimates now (MF1b), and shiftable windows later
    (MF3) to win the edges back;
  - **validation:** MF1b is judged on a fresh Classroom path, declared before its data. R3, already seen, serves
    development.
- **P-D14** (Luiz, 2026-11-30 and 2026-12-01, in Chat; #39). **MF1 closes; MF2 is next.**
  - **Accepted:** stages 15 and 15b. `experiment/p16-mflow` merges into `main` by PR.
  - **Next:** MF2, the tracker, before MF3, which wins back the edges.
  - **MF2's form, as proposed on #39:**
    - each kept seed (ρ̂, σ̂) is followed causally along the path at doubling baselines;
    - each step is a 1-D search within the prediction's ±2.5σ, sampled at the exact projection;
    - depth is updated by an inverse-depth filter;
    - a track ends where its photometric consistency breaks;
    - the oracle first, then the real images on S2's footing (R3 for development, the fresh path for validation).
  - **Amended on 2026-12-01:** the second rendered scene (other ranges, materials and clutter) waits until the method is
    tuned and its performance clearly assessed. Until then, generality beyond the Classroom is not claimed.
- **P-D15** (Luiz, 2026-12-01, in Chat; #41). **MF2's declaration is accepted:**
  - **Causal rungs**, 4–64 cm ahead.
  - **T0 (the oracle) first**, as its own run.
  - **The gated model, balanced:**
    - T1b gates S2's confirmed model: cells confirmed by references 0.5 m apart, comparable with N, its two witnesses
      independent.
    - The track-confirmed model (each feature confirmed by its own track over ≥ 32 cm) is reported in full.
  - **Before any MF2 data, a size check decides** whether the confirmed model can be large enough
    (`stage16-precheck`):
    - It counts the cells MF1b's seeds confirm at 0.5 m on R3 and the fresh path, at the seeds' own depth (a floor)
      and at the true depth (the sampling's ceiling).
    - If the ceiling reaches 2,000 cells on each path (twice S2's minimum), T1b gates the confirmed model.
    - Otherwise T1b gates the track-confirmed model, as a declared departure from S2.
  - **The size check's outcome** (Code, 2026-12-01, `5e1c2aa`): the ceiling reaches 12,383–14,693 cells at 0.5 m,
    so T1b gates the confirmed model.
- **P-D16** (Luiz, 2026-12-01, in Chat; #41). **MF2's amendments before any Classroom data**, from Chat's dry runs:
  - **A planar window:**
    - The window's inverse depth is linear across it: ρ + g_u·Δcol + g_v·Δrow.
    - The two gradients are estimated with ρ by the same Gauss–Newton steps, with a prior of 0 ± 3 % of ρ per pixel.
    - They carry over from rung to rung.
    - Why: one depth per window ended most tracks by 16 cm on q.
  - **The model term measured, then frozen:**
    - T0 on R3 sets it: the smallest of 0.5, 0.75, …, 2.0 % at which T0's tracked features on R3 (both paths pooled)
      reach 95 % calibration.
    - It is frozen for T1 and for T0 on the fresh path. T0a and T1a are judged on the fresh path and reported on R3.
    - Why: with MF1's 1.5 %, σ̂ was about twice the tracker's error, and the σ̂-halved control could not fail.
  - **T1b's model holds the tracked features** (at least one rung accepted). Seeds the tracker never matched are
    reported as MF1b's own model.
  - **Cost:** the Classroom run is a 20–30 min batch on the workstation (estimated), accepted.
  - **What happened:** run 1 (Code, `cf553e3`) found no model term. At 2 %, 90.4 % of T0's tracked features on R3
    were calibrated, and the error grew with the change of scale between the reference and the rung.
- **P-D17** (Luiz, 2026-12-01, on #41: option (c)). **MF2's measurement model fixed before T0 runs again** (code at
  `f8b3475`; evidence from Chat's sandbox in `docs/runs/dm-issue-41/scale_blur_sandbox.*`):
  - **The rung's blur is matched to the window's scale:**
    - Each rung samples a blur stack of its look (0.75–3 px, six levels per octave, interpolated in σ²) at 1.5 px × s.
    - s is the window's scale there: √|det| of the affine fit of its projected samples, from the centre's depth alone.
    - The rung's noise is scaled to match, by (1.5/B)², in q, the plane's prior and the GLS.
    - Why: with 1.5 px in each look's own pixels, the template and the rung carried different blurs, and the match
      shifted by a fraction of a pixel that grew with the change of scale.
  - **The seed enters the GLS with MF1b's whole σ̂** (noise and model term, as D1b validated), not its noise part
    alone, which overstated the seed's precision.
  - **A new unit test, V3:** σ̂ against Monte Carlo with the matched blur, on windows whose scale departs by more than
    20 %. Control: the rung's noise taken as the template's.
  - **The flow is unchanged:**
    - Run 1 (T0 on R3) reruns under P-D16's rule: grid 0.5–2 %, target 95 %.
    - If a term is selected, run 2 follows.
    - If not, Code stops for Luiz and reruns its two diagnostics on the new T0.
  - **What happened:** run 1 again found no term (Code, `52186a3`): 93.1 % at 2 %; the scale trend was gone. Code's
    render test (`39b4c5a`) showed the turn's extra error came from the floor's gloss. With the floor diffuse, the
    turn's floor went from 89.5 % to 98.7 % calibrated, and pooled T0 reached 95.7 % at 2 %. The σ̂-halved control
    stays at 78–84 % wherever calibration reaches 95 %.
- **P-D18** (Luiz, 2026-12-01, in Chat; #41). **A brightness model, and the noise part measured on the Classroom:**
  1. **The brightness model:** a gain and an offset per window and rung, fitted with ρ. A unit test, V4: a
     view-dependent sheen; control: no brightness model.
     - **Status:** on hold (Chat, 2026-12-01).
     - It passes V4, but with it on, V1 and V3 fail in Chat's sandbox: gain and offset 1.117 / 1.219, offset alone
       1.102 / 1.114.
     - The causes found so far:
       - the gain's column is the noisy template;
       - the offset keeps low-information windows whose σ̂ is too small;
       - on smooth texture, the offset doubles σ's noise part.
     - It stays off, outside TRACK, until those are resolved and V1–V4 pass.
  2. **The noise part on the Classroom:** R3's straight path rendered again at 1024 spp with other seeds, and T0 on
     both renders. The model errors are the same in both, so their difference isolates the noise part.
  3. **No term is set, and the σ̂-halved control is not touched.** The σ̂ model comes back to Luiz with item 2's
     evidence.
- **P-D19** (Luiz, 2026-12-04, in Chat; #41). **σ̂'s model term by its shape, and R3's tail first.**
  - **The diagnostic** (`deep/msigma.py`, `docs/runs/dm-issue-41/sigma_model.py`; Chat sandbox at `c5c204e`, Code on
    R3 at `1d0eaf4`): σ̂'s model term refitted by maximum likelihood on T0's errors, with four shapes, each with and
    without each rung's noise scaled by max(1, q²) (+Q):
    - M0: t·ρ, TRACK's shape;
    - M1: a pixel error per rung in the GLS, plus a·ρ;
    - M2: c·σ_gls·ρ plus (a·ρ)².
  - **What it found:** only M2's shape is calibrated flat across precision, in both sandbox rooms and on R3.
    - On R3 pooled, M2+Q has the best likelihood (c 0.0598, a 0) and is 95.5 % calibrated.
    - But its σ̂-halved control is 81.5 %. R3's errors are heavy-tailed under every candidate: the core is about 0.6 σ̂
      wide, and 1.7 % of the features lie beyond 3 σ̂, against a Gaussian's 0.27 %.
    - Chat's declared rule (≥ 93 % calibrated and halved < 80 %) was met on one condition only, so the choice went to
      Luiz.
  - **Not taken:**
    - M2+Q as fitted: it fails a declared control on development data, and on the fresh path (`turn90_right`) the
      control would pass or fail on the path's share of turning.
    - M1+Q: the wrong shape across precision.
    - σ̂ rescaled to the two bars: that fits σ̂ to its own control.
  - **Decided: R3's tail first,** before anything is frozen and before the fresh path is used
    (`docs/runs/dm-issue-41/sigma_tail.py`, declared before its data). It finds which features carry |z| > 3, and
    whether a flag the tracker can compute removes them.
    - **The flags:** the window's gradient, q_max, the track's length, and the depth jump among the tracked neighbours.
    - **A flag works** if it removes at most 20 % of the tracked features and M2+Q, refitted on what it keeps, meets:
      - pooled: ≥ 93 % calibrated and halved ≤ 77 %;
      - on each path, with the pooled fit frozen: ≥ 93 % and halved < 80 %.
    - **Its control:** the same share removed at random must not work.
    - **If one works:** P-D19 is M2+Q plus the selected flag (the eligible one that removes the fewest features),
      frozen. Run 2 follows with T0a's and T1a's bars unchanged.
    - **If none works:** the tail is intrinsic to the measurement, and the halved bar comes back to Luiz with a
      replacement declared before the fresh path's data.
  - **Why a flag:** errors first, coverage second (P-D4), and T1b's 99.5 % gate needs the tail handled anyway.
  - **What the tail diagnostic found** (Code, `f34159f`, `sigma_tail_r3.txt`): no flag works.
    - **The tail regenerates after every refit:** 1.1–1.8 % of the kept features land beyond 3 σ̂ each time, against a
      Gaussian's 0.27 %. So the errors are heavy-tailed at every scale.
    - **Even the truth's removals fall short:** removing every known cause (true depth edges, partly hidden windows,
      the turn's glossy floor) meets the bars only after removing 48 % of the features.
    - **The two paths sit on either side of one pooled fit:** the straight path is over-covered (97.2 % calibrated,
      86.6 % halved) and the turn under-covered (94.1 / 77.3 %). The straight path's halved stays at 80–87 % under
      every flag.
  - **Decided (Luiz, 2026-12-04, in Chat: "Yes, I trust you"), declared before the fresh path's data:**
    - **σ̂'s model:** M2+Q as fitted on R3 (c 0.0598, a 0, `sigma_model_r3.json`), frozen, with no flag. It runs inside
      the tracker (`stage16 --sigma-from … --sigma-candidate M2+Q`) in place of P-D16's model term.
    - **The σ̂-halved control of T0a and T1a:** halving σ̂ must make the check fail, that is, bring it below T0a's own
      90 % bar. This replaces D1's 80 % (`deep/mtrack.py`, `T_CONTROL_HALVED`). MF1's D1 keeps its own 80 %.
      - **Why:** the 80 % bar assumes near-Gaussian errors. On R3 an honest σ̂ (rms z 1.01) leaves about 81 % within
        0.98 σ̂, for reasons measured twice.
      - **What it still catches:** a σ̂ that is too large. Estimated from R3's measured distribution, the control fails
        for any σ̂ up to about 1.5 times too large (pooled; 1.2 times on the straight path, 1.7 times on the turn).
        MF1's 1.5 % term made σ̂ about twice the error.
      - **What it costs:** under Gaussian errors it is less sensitive than 80 % (1.7 times against 1.3 times), and it was
        chosen after R3's data. So it is judged on the fresh path only.
    - **Unchanged:** T0a's and T1a's 90 % bars (overall and per sector), every other control, and T1b's gate.
    - **Errors first:** σ̂ cannot cut the tail, so T1b (S2's confirmed model, 99.5 % of cells right) is where errors are
      kept out.
    - **Still open, reported per path:** the straight path's over-coverage against the turn's.
  - **Cost:** the tail diagnostic may run up to 30 min on the workstation (Luiz, 2026-12-04, in Chat).
  - **The chained flow is closed as a finding** (Luiz, 2026-12-04, in Chat; Chat sandbox, `29a74e3`,
    `docs/runs/dm-issue-41/chained-flow/`). MF1 was run at 30 positions along the path, each converted to the
    reference's ρ and fused.
    - **The noise averages down:** as 1/√N with disjoint looks.
    - **MF1's systematic part does not:** it is flat in N (0.45–0.64 % median), and the far-surface bias stays too.
    - **So the chain ends at MF1's floor,** 1.5–2.7 times T0's error on the same features, the sheen room included.
    - It is not pursued as an estimator, nor as a second measurement beside the tracker. No Classroom run.
- **P-D20** (Luiz, 2026-12-04, in Chat: "option 1 only"; #41). **MF2's verdict is recorded as judged, with the floor's
  gloss stated as its limitation.**
  - **Run 2 on the fresh path** (Code, `0895f02`):
    - T0a and T1b pass.
    - T1a fails in one sector, ψ 15–60°, at 89.85 % against the 90 % bar. Overall it is 94.2 %.
  - **The cause, attributed after the verdict** (Code's `t1a_fresh.py`, which reads the truth): in that sector the floor
    holds 41 % of the features, seen ahead at 1–3 m along the arc.
    - On the floor, T0 is at 88.0 % and T1 at 85.0 %, and the misses read too far (median −7.6 %).
    - Off the floor, the sector is at 93.9 % (T0) and 93.2 % (T1).
    - This fits the gloss that P-D18 item 1 left as a known limitation.
  - **Not confirmed by a direct test:** the diffuse-floor render was offered and not taken. The verdict stands, and
    nothing is changed to make T1a pass. The fresh path cannot be judged again.
  - Results: Stage 16 (MF2), below.
- **P-D21** (Luiz, 2026-12-04, in Chat: "Yes, I accept!"; #43). **MF3 wins back the edges.** MF2 is merged (#42,
  `d340872`), and #41 is closed.
  - **Why:** MF1b's edge zone removes 75–83 % of what MF1 detects on the Classroom, and 75–84 % of the removed seeds
    are calibrated (`stage15b.json`).
  - **The goal:**
    - seeds and tracks on both sides of a depth edge, each ranged from its own side;
    - depth edges as an output, with their two ranges;
    - occlusion predicted.

    T1b's gate (S2, 99.5 % of cells right at 0.5 m) still judges the model (P-D4).
  - **The steps:**
    - **MF3a,** what the zone costs now with MF2's tracker and the confirmation. It comes first, on R3 (development).
    - **Then** MF3b (one-sided windows), MF3c (occlusion predicted) and MF3d (depth edges as an output).
  - **Validation:** a new fresh path, chosen by Code before any of its data. R3 stays development. *Amended by P-D27
    for MF3b: `turn90_right` (MF1b's and MF2's fresh path), on which nothing of MF3 had run.*
  - **Branch:** `experiment/p18-edges`.
- **P-D22** (Luiz, 2026-12-05, in Chat: "Good! Go on.."; #43). **MF3a is accepted: the zone stays at 12 px, and MF3b is
  designed in the sandbox first.**
  - **MF3a** (Code, `0e3d2dc`, `edge_zone_cost_r3.txt`; R3, development):
    - The 12 px variant reproduces run 2's T1 exactly on both paths.
    - At 6 px, the track-confirmed model holds 2.5–3.6 times the cells at 0.5 m. Its added cells are 99.4–99.7 % right,
      and it passes S2's gate on the straight path, but fails the turn's 120–165° sector by 2 cells.
    - With no zone, every gate fails.
    - The errors sit within about 2 px of a true depth edge, and T1 reads them too near, as foreground fattening does.
      The flow's jumps locate those edges only coarsely.
  - **Chat's reading:** the band's width is MF1's and the tracker's own 5×5 window (half 2 px) on images pre-blurred at
    1.5 px. T1's share within 10 %, by the distance to the true edge:
    - ≤ 2 px: 51–54 %;
    - 3–4 px: 80–86 %;
    - 5–12 px: about 95 %.

    One-sided windows should lift the first band toward the second. What the blur mixes needs more.
  - **Next (Chat sandbox):** a step-edge room, the profile reproduced there, and shifted windows tested (post hoc
    first). Then MF3b's rule comes to Luiz.
- **P-D23** (Luiz, 2026-12-05, in Chat; #43). **Time-stamped rays and a voxel memory: MF3b's first candidate.**
  - **Luiz's idea:** each matched pixel's ray, stamped with its time, ends in a scene voxel at its depth. The voxels
    keep a memory of what reached them, and robust statistics over time tell the cases apart.
  - **What it would add to S2's fusion:**
    - **Free space.** A ray also says the voxels it crosses before its end were empty at its time. S2 already keeps
      which references hit a 2 cm cell, and confirms a cell hit from ≥ 2 references ≥ 0.5 m apart. But it never uses
      what a ray passes through. A fattened point beside a silhouette, or a floating outlier, is crossed by rays from
      other times.
    - **Agreement statistics** per voxel.
    - **Occlusion over time** (for MF3c).
  - **Why now:** Chat's sandbox (`edge_sandbox.txt`) found the flow's jumps to be MF1's local outliers rather than
    depth edges. With no zone, MF3a's track-confirmed model holds about 2.4 times 6 px's cells, but only 97.1–98.9 % of
    them right.
  - **The test** (declared on #43 before its data; `docs/runs/dm-issue-43/voxel_memory.py`): MF3a's tracks on R3
    (zone 12 px, 6 px and off; T1 and track-confirmed), in a voxel memory with each cell's hits and free-space passes.
    - **The rule, V:** keep an S2-confirmed cell if fewer references' trusted rays cross it than hit it. A trusted ray
      ends in a confirmed cell, and votes on the cells it crosses from 0.30 m to max(3σ_r, 4 cm) short of its end.
    - **By cell, not by footprint** (Chat sandbox, VM2: a grazing floor and a floating phantom). Voting on every cell
      a ray crosses removes 0.01–0.40 % of the true floor and 97–100 % of the phantom, at 4–1 % range noise. Voting
      only where the ray passes within 1 cm of the cell's point removes less floor but only 54–91 % of the phantom.
      Removing a true cell costs coverage, not correctness.
    - **Judged** with S2's metric and gate in MF1b's sectors, and by the distance to the sharp true edge.
    - **Controls:** as many cells removed at random, 50 draws, every one below V's share right; points moved 20 %, the
      gate must not pass.
  - **Precedent:** occupancy grids (Elfes), space carving (Kutulakos and Seitz), volumetric depth fusion with
    visibility constraints (Curless and Levoy; Merrell et al.), and depth filters with an inlier/outlier model
    (Vogiatzis and Hernández).
  - **The outcome** (Code, `e43a6dc`, `voxel_memory_r3.txt`; R3, development): **tested; free space does not help.**
    - VM1, VM2 and both joins pass with their controls, so the run is valid.
    - V removes 0–160 of S2's 4,351–50,896 cells per set and turns no failing gate into a pass.
    - It beats every random draw only with no zone's T1, by 0.02–0.06 points.
    - At the sharp edge it removes few cells, and 71–84 % of those are right.
    - 98.4–99.98 % of S2's cells get no free vote at all. Letting every tracked ray vote lifts straight, no zone, T1
      only from 92.88 to 93.52 %.
  - **Why** (Chat's and Code's reading, not measured):
    - **The margin.** The wrong points lie about 6 % of range off the true surface, and a voting ray stops about 8 %
      short of its end.
    - **The rays that could carve them share the error.** A fattened point lies within a few cm of the object's edge,
      so any ray through it is within a pixel or two of the edge in its own image, and fattened the same way.
    - VM2's phantom (0.6 m above the floor) was the wrong regime.
  - **Not tested:** the idea's agreement statistics and occlusion over time.
- **P-D24** (Luiz, 2026-12-05, in Chat: "Yes, accepted. That's the direction!"; #43). **P-D23's free space is closed as
  tested, and MF3b's next candidate is an edge-aware window, designed in the sandbox first.**
  - **What `edge_classes.py` established** (Code, `feeebe1`, `edge_classes_r3.txt`; R3, development):
    - **T1's misses are at the sharp depth edges** (an adjacent-pixel range jump > 1.10). At 0–1 px, 48–49 % are
      within 10 %, read +5.9 to +6.6 % too near; the damage falls off over about 4 px, and from 5 px on 94–97 % are.
    - **MF3a's target stands.** Its coarse "≤ 2 px" class is 86–91 % sharp edge.
    - **Grazing surfaces hold few of the misses:** 0.2–3.1 %.
    - **The flow's jumps sit at real edges on R3** much more than in the step-edge room: 56 % (straight) and 39 %
      (turn) of the features within 2 px of a jump are within 2 px of a sharp edge, against 1.3–2.3 % there.
      `edge_sandbox.txt`'s reading (jumps mark MF1's local outliers, not edges) does not hold on R3.
    - **Away from edges**, the misses are of another kind ("neither"): 45.5 % (straight) and 65.6 % (turn) of those in
      MF1b's kept set.
  - **Decided:**
    - **No retuning of V's margin.** It would move a threshold after the data, and even every ray voting gains little.
    - **The remedy goes into the window**, where the error is made: the 5×5 window and the 1.5 px blur straddle the
      edge, and the nearer surface's motion spreads onto the background beside it.
    - **The sandbox must reproduce R3's edge errors first.** The step-edge room did not: textured noise everywhere put
      few features at edges (350 of 122,343), and those were mostly right. On R3, 191,847 of 762,893 tracked features
      (straight) lie within 1 px of a sharp edge.
    - **The off-edge misses are their own item,** after MF3b.
- **P-D25** (Luiz, 2026-12-05, in Chat: "Yes, definitely!"; #43). **MF3b's candidate becomes a per-feature test, own
  support, checked on R3 before anything is built.**
  - **What the sandbox found** (Chat sandbox, post hoc on MF1, not gated; `flat_sandbox.txt`,
    `flat_walls_sandbox.txt`, `window_screen_walls.txt`):
    - **R3's mechanism is reproduced** in `FlatWallRoom` (textured panels in front of near-flat walls). Wall pixels
      within 1 px of a panel read about the panel's depth, and the panel's own edge pixels are right.
      - **The declared test passes on reference 100** (T1 at 0–1 px: 60 % within 10 %, +2.6 %).
      - **It misses on reference 50 by its median** (+1.8 % against +2 %).
    - **The window follows the side with more texture.** In `FlatPanelRoom` (flat panels in front of textured walls),
      the sign reverses.
    - **Changing the window barely helps:** bilateral weights, a split test, the centroid. Every edge error is on the
      far side, where the blur has already mixed the pixel.
    - **A per-feature test helps most.** Own support is the share of the gradient energy in a feature's 9×9 (at 0.7 px)
      that lies in its own 3×3. At ≥ 0.04, the far side within 4 px goes from 56–59 % right (S2's metric) to 78–79 %,
      keeping 56–60 % of it, 93–95 % of the near side and 89–90 % beyond 4 px.
  - **The test** (`docs/runs/dm-issue-43/own_support.py`, declared on #43 before its data): MF3a's tracks on R3, S2's
    model with the 12 px zone against the zone replaced by own support ≥ 0.04 (and 6 px + it).
    - **Judged** with S2's metric and gate in MF1b's sectors, and per feature by the sharp edge and side.
    - **Controls:** as many features removed at random (20 draws); the points moved 20 %.
    - **Candidate for MF3b if,** on both paths, it passes S2's gate where no zone and 6 px fail, with more cells than
      12 px, and beats every random draw.
  - **The outcome** (Code, `491238b`, `own_support_r3.txt`; R3, development): **zone 6 px + S meets the rule on both
    paths.**
    - It passes S2's gate in all four sets (99.79–99.89 %), where the 6 px zone alone fails (straight T1; the turn's
      T1 and track-confirmed).
    - It keeps 1.8–2.6 times the 12 px zone's cells, and beats every random draw.
    - **S alone fails everywhere.** At 0–1 px on the far side, the nearer surface's texture lies in the feature's own
      3×3 (median support 0.087–0.090), so S keeps those features. The zone removes the edge band; S cleans 2–4 px
      beyond it.
    - **Costs:** S refuses 23–30 % of the features ≥ 5 px from an edge, 91–97 % of them right. The margin over chance
      is thin on track-confirmed (0.045 and 0.058 points), and the draws' gates were not recorded.
    - **NaN support** (features near no-hit pixels; Code's `own_support_nan.py`, `7592af2`): refused, as tested.
- **P-D26** (Luiz, 2026-12-05, in Chat: "Yes, go ahead."; #43). **Zone 6 px + S is frozen as MF1c and validated on the
  fresh path.**
  - **The rule:** `mflow.SETTINGS_C`. MF1b with its zone grown 6 px from the same jumps, and own support ≥ 0.04 (0.7 px,
    3×3 over 9×9), a feature whose 9×9 holds a no-image pixel refused. Built and checked in the sandbox
    (`docs/runs/dm-issue-43/mf1c/build_checks.md`): MF1b and stage 16 with it are unchanged, and MF1c's selection is
    the composition tested on R3.
  - **The run:** `stage16 --detector C` on the fresh path (`turn90_right`, validation) and R3 (development), MF2 as
    merged (P-D19's σ̂ model). MF3's data on the fresh path has not been looked at.
  - **What judges MF1c:** T1b (S2's gate on the fresh path's confirmed model) with its controls:
    - mirrored poses and moved 20 %: the gate must not pass;
    - random from the 6 px set (20 draws of as many seeds as the rule keeps): no draw may pass the gate, and every
      draw's share right must stay below the rule's. This applies where the 6 px set alone fails the gate.
  - **Reported, not judged:** T0a and T1a (MF2's checks; P-D20's T1a sector on the fresh path is not judged again); the
    6 px set's model; S tested inside the 12 px zone only (the coverage variant); the cells against MF1b's run 2.
- **P-D27** (Luiz, 2026-12-05, in Chat: "I vote to Amend P-D21 and move on."; #43). **MF1c passes on `turn90_right`,
  and that is MF3b's validation: P-D21 is amended.**
  - **Chat's slip:** P-D21 set a new fresh path for MF3's validation. Chat proposed `turn90_right` (P-D26) without
    noticing, and Luiz approved the proposal as written.
    - **What still holds:** nothing of MF3 had run on that path, and the rule was frozen on R3 alone.
    - **What Luiz chose:** to accept it rather than render a new path.
  - **The verdict** (Code, `ee01cd0`, `stage16_all_C.json`): T1b passes with its three controls failing as they must.
    The results are in "MF3b (MF1c)", below.
  - **Known, and not judged:**
    - **The random control's gate half fails on R3's turn** (development): 8 of 20 thinnings of the 6 px set pass,
      though none reaches the rule's share right.
    - **The coverage variant** (S only inside the 12 px zone) passes on all three paths with 12–14 % more cells. It
      has no random control, and its numbers on `turn90_right` are now seen: adopting it needs its own validation.
  - **Next** (Luiz, the same day): MF1c is merged as MF1 and MF2 were (PR #44), and MF3 goes on to MF3c.
- **P-D28** (Luiz, 2026-12-05, in Chat: "Yes, agreed with (a)"; #43). **MF3c starts by locating each occluding edge
  and refusing only its far side, sandbox first.**
  - **What is left after MF1c:** the 6 px band around the flow's jumps. In it the near side's features are mostly right
    (R3, 0–1 px: 82–84 % within 10 %), and the far side's read the near surface's depth.
  - **The idea:** a pixel on the far side of an occluding edge carries little of the texture its window measured, so
    the edge lies where the image's own texture stops. Own support at 3×3 cannot see the edge itself; at pixel scale
    it may. Inside MF1b's 12 px zone, keep a feature where its own pixel's share of the gradient energy is high enough.
  - **Not taken now:** occlusion over time (P-D23's third part). It helps tracking near edges, but the error starts
    in the reference window.
  - **First step:** `docs/runs/dm-issue-43/side_screen.py`, a post-hoc screen on MF1 in three sandbox rooms.
  - **What the screen found** (Chat sandbox, post hoc on MF1, not gated; `side_screen.txt`):
    - **Pixel-scale support does not split the edge band by side.** With no zone, it keeps 53–80 % of the far side
      at 0–1 px, and 150–600 wrong features stay within 4 px per reference.
    - **What holds in all three rooms:** own support inside MF1b's 12 px zone, with a 2 px zone around the jumps.
      Within 4 px of an edge it keeps 850–1,900 right features per reference with 17–30 wrong, where MF1c keeps
      10–584.
- **P-D29** (Luiz, 2026-12-05, in Chat: "Great! Yes ; )"; #43). **MF3c's candidate, C2 (own support inside the 12 px
  zone, with a 2 px zone), goes to R3 first.**
  - **The test** (`docs/runs/dm-issue-43/mf3c_r3.py`, declared on #43 before its data): MF3a's tracks on R3, with C2
    against MF1b, MF1c and the zone-2 set. Reported beside it: the 3, 4 and 6 px zones (6 px is P-D27's coverage
    variant) and C2 + pixel support.
    - **Controls:** the zone-2 set thinned at random to C2's count at each reference (20 draws, each draw's gate
      recorded); moved 20 %.
    - **Checks:** the join, the zones against MF3a's rings, and MF1c reproducing `own_support_r3.json`.
  - **Candidate for MF3c if,** on both paths, T1 and track-confirmed, C2 passes S2's gate with more cells than MF1c,
    and the random control fails where it applies. It would then be validated on a new fresh path (P-D21).
  - **The outcome** (Code, `ed195a6`, `mf3c_r3.txt`; R3, development): **C2 fails S2's gate in all four sets**
    (straight T1 99.10 %; the turn's 120–165° sector 99.21 and 99.43 %). It keeps 1.9 times MF1c's cells and beats
    every random draw.
    - **Why:** on R3, a 2 px zone around the flow's jumps does not cover the far side of the sharp edges. Own support
      keeps 28–30 % of the far side's 0–1 px features, about half of them wrong. Zones of 3 and 4 px fail too; 6 px
      (C6) is the narrowest that passes on both paths.
    - **The sandbox misled:** its jumps sat close to the true edges, and R3's do not. Near edges, the sandbox shows
      mechanisms but cannot rank rules; R3's arrays can, in minutes, and a screen goes to them as soon as it has a
      candidate.
- **P-D30** (Luiz, 2026-12-05, in Chat: "Let's go with option (1)"; #43). **MF3c (a) is closed as tested; MF1c stays
  as it is; MF3 goes on to MF3d, depth edges as an output.**
  - **Not taken:** C6 as MF1d (about 13 % more cells, for a new fresh path), and the off-edge misses first.
  - **First step, as MF3a was for the zone:** `docs/runs/dm-issue-43/mf3d_r3.py`, a measurement on R3 of where the
    flow's jumps (on MF1's seeds and on T1's estimates) put the depth edges against the true occluding contours:
    precision and recall at 2, 4 and 6 px, and whether each recalled edge has a near-side and a far-side feature to
    range it from.
  - **What it found** (Code, `9b8cad2`, `mf3d_r3.txt`; R3, development):
    - **T1's jump test (9×9) locates the edges best:** precision at 4 px 79.6 / 64.8 % (straight / turn), recall
      84.2 / 86.2 %. That is 2.4–3.4 times chance (32.5 / 19.0 %), and better than MF1's map at every distance.
    - **Not tight:** precision at 2 px is 50–62 %, and the band holds 3–4 detected pixels per contour pixel.
    - **Chat's far-side measure was flawed:** its test holds on slopes too, at 57 % of the pixels far from any edge
      (Code's `mf3d_baseline_r3.txt`). So the run says where the edges are, not whether each can be ranged from both
      sides.
- **P-D31** (Luiz, 2026-12-05, in Chat: "Sure, let's go with the flow..."; #43). **MF3d's second measurement: the two
  ranges from each detected edge's own jump.**
  - **The test** (`docs/runs/dm-issue-43/mf3d_pairs.py`): at each pixel of T1's 9×9 jump map, its window's most
    confidently near feature (the largest ρ̂ − 2σ̂) and most confidently far one (the smallest ρ̂ + 2σ̂). Each is checked
    against the truth at its own pixel: within 10 %, whether a true edge lies between the two, and where the false
    edges lie (by sector and elevation).
  - **Control:** the far member's truth taken 16 columns away.
  - **Then:** MF3d's rule and its thresholds come to Luiz, declared before a new fresh path (P-D21).
  - **The outcome** (Code, `f876752`, `mf3d_pairs_r3.txt`; R3, development): **the window's two extremes do not give
    a ranged edge.**
    - Only 39–40 % of the detected pixels' pairs straddle a true edge; with the far member's truth 16 columns away it
      is 36 %.
    - The near member is right for 39 %, and both ranges are right on a true pair for 17–24 %.
    - **Why** (Code's reading): the most confidently near feature in a window is usually a far-side pixel that has
      taken the near surface's depth. The selection picks fattening.
- **P-D32** (Luiz, 2026-12-05, in Chat: "Yes, close MF3 and set up MF4. In hindsight, it was a rigorous
  comprehensively investigation with some valuable lessons learned."; #43). **MF3 is closed; MF4 follows.**
  - **MF3's result:** MF1c (P-D27), the 6 px zone and own support, validated on `turn90_right` and merged (#44). The
    model holds twice MF1b's cells at 99.8 % right.
  - **MF3's finding: the edge band is a limit of windowed matching at this resolution.** Within about 4 px of an
    occluding edge, every estimate mixes the two surfaces: MF1's 5×5 window, MF2's template and the 1.5 px blur all
    straddle it. On R3 the errors sit there, read about 6 % too near (`edge_classes_r3.txt`). Everything that worked
    avoids the band; everything that tried to read inside it failed:
    - free space in a voxel memory (P-D23);
    - window weights, splits and centroids (`window_screen_walls.txt`);
    - pixel-scale support (P-D28);
    - a 2 px zone (C2, P-D29);
    - each edge's own jump pair (P-D31).
  - **What MF3 leaves:**
    - **Depth edges can be located coarsely:** T1's jumps put 65–80 % of their pixels within 4 px of a true edge, and
      recall 84–86 % of the contours (`mf3d_r3.txt`). They cannot be ranged from the band's own features.
    - **Occlusion prediction was not pursued:** the error starts in the reference window, before any rung.
    - **Still open:** the off-edge misses (P-D24's item; the turn's floor) and C6 (P-D27's coverage variant).
  - **Lessons:**
    - **Near edges, the sandbox shows mechanisms but cannot rank rules.** Two candidates that looked good there failed on
      R3: the step-edge room's jumps, then C2. A screen goes to R3's arrays as soon as it has a candidate.
    - **A measure is tested on a baseline away from what it measures before it is read.** The far-side test held on
      slopes too (`mf3d_baseline_r3.txt`).
    - **A selection rule is checked for what it favours.** The most confident near feature was the fattened one.
    - **The runs were cheap, and Chat moved faster than its designs deserved.**
  - **Next:** MF4, the demo on the L-tour with MF1c and MF2 (#46; branch `experiment/p19-demo` from `main` once PR #45
    is merged).
- **P-D33** (Luiz, 2026-12-05, in Chat: "That's a good proposal! In the spirit of what I had in mind ; )"; #47). **A
  new direction: dense, incremental depth from motion along smooth planar paths. MF4 (#46) is set aside, not run.**
  - **The goal** (Luiz, in Chat, the same day): "good scene coverage (> 50%), at a reasonable bounded precision from
    arbitrary smooth planar paths". The first mark: "a result a little better than Mobius Traces, (i.e. N's coverage
    38 % at 97.7 % right)", which is D5's coverage map on the Classroom tour (38.1 % at 97.67 %).
  - **The constraints** (Luiz): depth from motion with tracking, "extending the classical forward-only motion methods
    to smooth planar paths"; a method "lightweight, but at the same time both efficient and effective"; no cost
    volumes and no large neural networks.
  - **Why MF4 is set aside:** its dry run showed how sparse its model is (17,154 confirmed cells against the perfect
    matcher's 268,382; Chat sandbox, `mf4_dry.json`). Luiz: "It looks very, very disappointing for what I can see...".
    Two filters account for most of the loss (Chat's reading of the records):
    - MF1 decides at the shortest baseline (z ≥ 3 on ±1–2 cm), and MF1b kept 7–12 % of the ray set (#39);
    - S2's confirmation then kept about one cell in ten: on R3's straight path, 123,369 fused T1 cells at 95.87 %
      right became 11,576 confirmed (`stage16_all_C.json`, measured by Code).
  - **The method (proposed by Chat):** per-pixel ("iconic") filtering of inverse depth, after Matthies, Kanade and
    Szeliski (1989), extended from lateral motion to smooth planar paths.
    - **The state:** ρ and σ² for each pixel of the current keyframe: two numbers per pixel, no volume.
    - **The prediction:** carried to the next look by the exact warp of the known head motion, with process noise.
    - **The measurement:** MF1's direct estimate at each look, with its σ.
    - **The update:** a Kalman gain per pixel; light smoothing only where σ² stays large.
    - **The output:** the pixels whose σ/ρ is under a bound, as points, fused as stage 8's.
  - **The decisive test, declared before data** (R3, development):
    - **Step A** (`docs/runs/dm-issue-47/step_a.py`, no new tracking): MF3a's tracks of every feature MF1 detected,
      each kept by its own final σ̂/ρ̂ alone (bounds 0.5–10 %), fused without S2's confirmation. The result is a curve of
      coverage against share right.
    - **Step B** (after A reports): seeds at z ≥ 1, no q test, no zone, MF2 unchanged; the same curve.
    - **The bar:** on the straight path, N's coverage map (P-D8, stage 13a) at the same 12 references: 26.5 % coverage
      at 97.91 % right. On the turn the map was not run; N1024 (stage 14), 26.6 % at 98.24 %, is reported beside it.
    - **The criterion:** a curve passes if, at some bound, its coverage on the straight path exceeds 26.5 % at 97.91 %
      right or better.
    - **What follows:** if A or B passes, the filter is built and tested on the tour against D5's 38.1 % at 97.67 %.
      If neither passes, that is a reason to stop this line, recorded with the curves.
  - **Step A's outcome: it fails** (measured by Code on the workstation; `step_a_r3.txt` at `08b229a`).
    - **The curves:** no bound reaches the bar's share right. The best with ≥ 1,000 cells is 94.35 % at 10.1 % coverage
      (straight) and 96.24 % at 13.3 % (turn). With no bound: 81.20 % at 31.1 % and 85.35 % at 41.6 %.
    - **Why** (Code's post hoc split, `step_a_split_r3.txt` at `fab3eeb`): the tracks within 4 px of a true depth
      edge are 40–55 % of them and 82–95 % right, with σ̂ as small as anywhere. Those 5 px or more away are 98.3–99.9 %
      right at the 2–3 % bounds. σ̂ measures noise; the edge error is a bias.
    - **Chat's reading (#47):** the edge rule, not S2's confirmation, keeps MF precise. With MF1c's rule and no
      confirmation, MF reaches 13.9 % coverage at 97.98 % right on the straight path (`stage16_all_C.json`), about
      half of N's map. Without an edge zone, S2's confirmation reaches 92.88 % (straight) and 97.18 % (turn).
      Step A dropped the zone and the confirmation together; the stage 16 rows should have been read first.
- **P-D34** (Luiz, 2026-12-05, in Chat: "Let's give a shot at option 1."; #47). **Step B, amended before its data:
  MF1c's edge rule is kept.**
  - **The seeds:** z ≥ 1 with no q test, MF1's capture test kept. They lie outside MF1c's 6 px zone and have own
    support ≥ 0.04, with the zone and support exactly as P-D27 validated them (the jumps from MF1's z ≥ 3 detections).
  - **The rest is P-D33's:** MF2's T1 unchanged, each track kept by σ̂/ρ̂ alone, and no S2 confirmation. The bounds
    run from 0.5 to 10 %, with 2.5, 4 and 7 % added before the data. The bar and the criterion are P-D33's.
  - **The baseline:** MF1c's own seeds, a subset of step B's; their rows must reproduce stage 16's.
  - **The stop rule:** if step B does not pass on the straight path, this line stops, and the record says why.
  - **The script:** `docs/runs/dm-issue-47/step_b.py`.
  - **The first R3 run was stopped** (Code, `514b84a`): its baseline check failed. `step_b.py` tracked without
    P-D19's σ̂ model (Chat's error; Code's `step_b_cause.py` found it). Its curve is not read. Fixed at `aeebb0a`.
- **P-D35** (Luiz, 2026-12-05, in Chat: "Yes, do it!", to Chat's option 1; #47). **P-D34 amended before its outcome
  data: MF1's capture test is dropped too.**
  - **Why:** Code's seed counts come from MF1's detector, before any tracking or truth (`step_b_r3.log`). They show
    that the capture test removes 84–90 % of the z < 3 candidates on the straight path. P-D34 as declared would add
    17 % to MF1c's 240,412 seeds, and could not double coverage.
  - **The run** (`step_b.py --capture dropped`): seeds at z ≥ 1 with no q test and no capture test, under MF1c's edge
    rule, 641,005 on the straight path. Two curves are reported: capture dropped, and capture kept. Each track is
    computed on its own, so the capture-kept curve is P-D34's as declared.
  - **The rule:** the line continues if either curve passes on the straight path, and stops if neither does. The
    straight path decides; the turn is read against N1024 alone and reported (Luiz accepted this in Chat, the same
    day).
  - **What step B leaves open, either way** (Chat, in Chat):
    - the edge band, which MF1c's rule cuts out;
    - low-texture surfaces, where no seed exists; the filter's light smoothing is not tested.
  - **Step B's outcome: neither curve passes on either path, so this line stops (P-D35's rule).**
    - **The run:** measured by Code on the workstation at `80b782d` (`step_b.py` as at `aeebb0a`); record
      `step_b_r3.txt` at `1d1800f`; 21 min 33 s. All 22 checks pass and every control fails. The baseline reproduces
      stage 16's MF1c rows exactly on both paths.
    - **Straight path:** the capture-kept curve's best is 15.3 % coverage at 98.03 % right (5 % bound), against the
      bar's 26.5 % at 97.91 %. The capture-dropped curve never exceeds 94.98 % right; with no bound it covers 25.5 %
      at 75.36 %, still under the bar's coverage.
    - **Turn:** the best at ≥ 98.24 % right is 17.1 % (capture kept, 3 %), against N1024's 26.6 %. With capture
      dropped and no bound, 38.0 % at 80.12 %.
    - **The weak seeds do not become precise:**
      - Of the z < 3 seeds that pass capture, 827 of 26,974 tracked reach σ̂/ρ̂ ≤ 3 % (straight).
      - The seeds that fail capture, fused alone at 3 %, are 84.86 % right on the straight path and 91.48 % on the turn.
    - **For MF1c's own seeds, a σ̂ bound does about what track confirmation does:** 14.2 % at 98.19 % (straight, 5 %),
      against 13.85 % at 97.98 %.
    - **In short:** MF, with the edge rule it needs and every seed MF1 can make, covers 55–65 % of what N covers at
      the same precision. Even unselected, its tracks cover less of the straight path than N's map does at 97.9 %
      right.

## The plan

Each stage ships checks with controls that must fail, as in M3 to M6a. Chat does the numpy and calibration-room work;
Code does the GPU and Classroom work.

1. **Close M6a.** Done in foveal-motion: M-D19, PR #24, merged at `08db383`.
2. **Geometry of the primitives** (numpy, no renders). Canonical coordinates for line, arc and pivot; trace
   prediction; invariants; blind sets. Checks: closed forms equal the exact projection; same-invariant traces are
   time-shifts; on a line the oracle reproduces M4's. Control: a wrong radius or a wrong path line. (Chat)
3. **Information atlas per primitive** (numpy). Precision of the invariant against slit angle, distance and time step.
   Output: the time-sampling rate each slit needs. (Chat)
4. **The sensor.** Design the heading-locked slit fan and its rendering path. Check, as in T1: every rendered ray is
   the designed ray. (Chat on the calibration room; Code for heavy renders)
5. **Oracle evaluation on renders.** Perfect traces from Position: coverage and precision of the invariant for a line,
   an arc, a pivot, and a composed line, arc, line path; fused into world 3D; gated in range. (Chat on the calibration
   room)
6. **Classroom.** A composed tour on the GPU, judged by the same oracle evaluation. (Code)
7. **Real matching.** Last, starting from Luiz's ideas. Trace-scans on dense time samples are the first candidate.

## Deferred topics and open questions

**Deferred, but recorded.**

- **Regimes and their transitions.** Binocular (lateral baseline, simultaneous), lateral sway (lateral, sequential)
  and forward motion (axial, growing) are one geometry with different baselines. Transitions can be read as weighting
  by information rather than switching. A binocular eye fills forward motion's blind spot at the fovea.
- **The action policy.** Choosing to verge, peer, walk or hold, driven by an uncertainty map.
- **Track and filter.** Pairs matched with exact geometry, folded into a per-point inverse-depth filter: causal, with
  fovea and periphery on different time scales.
- **Beyond planar lines and arcs.** Clothoid joints; helices (screw motions) for paths in 3D.
- **Far field and near field.** Priors, size and texture beyond parallax; accommodation and time-to-contact up close.

**Open questions.**

- [x] **Where the work lives.** This repository (decision 8).
- [ ] **Rendering the slit fan.** A new sensor in fov-render, or a small tracer of our own.
- [ ] **Planar paths first?** Lines, arcs and pivots in a horizontal plane before anything in 3D.
- [ ] **Literature search** on concentric mosaics, crossed-slits and EPI analysis for depth along composed paths,
  before any claim of novelty.

## Results

### Stage 2: the geometry of the primitives (#2; Chat sandbox)

`python -m deep selftest --out docs/runs/issue-2` at `0b04866` (clean), numpy 2.2.6, Python 3.13, about 1 s. Record:
[`stage2_selftest.json`](runs/issue-2/stage2_selftest.json). Module: [`deep/primitives.py`](../deep/primitives.py).
8 checks PASS; each of the 8 controls fails as it must:

| check | result | control (must fail) | control result |
|---|---|---|---|
| head axes are `motion.paths.head_axes` | 1.1e-16 | right flipped | ≥ 1.42 |
| line: u = (x_P − s)/D, ω constant, against exact projection | 6.8e-14 | path line turned 1° | median ≥ 0.046 |
| arc: slit β sees P at θ = φ_P − δ(β, ρ), v = dz cos β /(ρ sin δ), against exact projection (2,800 sightings, both branches) | 3.1e-15 | radius 2 % wrong | ≥ 2.1e-4 rad |
| same orbit, same trace shifted in time (line along f, arc about the axis), exact projection | 7.8e-16 | the moved point 5 % farther | median ≥ 4.1e-3 |
| blind sets: the path line and the turn axis keep their head direction | 2.2e-16 | 1 cm off | ≥ 3.2e-4 |
| pivot: rotation alone, at any depth | 3.3e-16 | pivot 5 cm behind the eye | ≥ 3.8e-3 |
| line with the gaze along it: −ln(u(s+t)/u(s)) is M4's d_k(ζ) | 3.6e-15 | head 1° off the path line | median ≥ 2.6e-4 |
| composition (line, arc, pivot, line) joins continuously | 0 | an arc 1 % short | 0.015 m gap |

Figure ([`stage2_primitives.png`](runs/issue-2/figures/stage2_primitives.png), `python -m deep figures`):
- **Line.** Traces in (u, s) are straight, with slope −1/D.
- **Arc.** θ − φ_P against β: one curve per ρ, the same for every point at that radius.
- **A composed path** from above, with the turn axis marked.

**An observation for stage 3.** On an arc, the traces of all radii converge as the slit turns sideways (β → ±90°).
For R = 1.6 m, the crossing angle's sensitivity to ρ at ρ = 3.1 m falls with cos β:

| β | 0° | 30° | 60° | 80° | 89° |
|---|---|---|---|---|---|
| ∂δ/∂ρ (deg per m) | 11.1 | 9.2 | 4.9 | 1.7 | 0.17 |

The sideways (radial) directions point at the turn axis, the arc's blind set. On an arc, the blind directions are
therefore the lateral ones, as the heading is on a line. The plan's "lateral slits carry the most depth per metre"
holds for lines; for arcs, the slits near the tangent carry the depth. Stage 3's atlas measures this properly, before
the sensor is designed.

**Correction (stage 3).** The observation above is wrong. It measured the sensitivity of a slit's *absolute* crossing
angle, which depends on the point's unknown angle φ_P. What carries range is the difference between slits, and at
β → ±90° the curves converge with different slopes (dθ/dβ = −(1 + R/ρ)). Stage 3's Fisher atlas shows that on an arc
the lateral directions are the most precise, as on a line, and that no direction is blind.

### Stage 3: the information atlas (#3; Chat sandbox)

`python -m deep selftest --stage 3 --out docs/runs/issue-3` at `ea67d0e` (clean). Records:
[`stage3_selftest.json`](runs/issue-3/stage3_selftest.json), [`stage3_atlas_summary.json`](runs/issue-3/stage3_atlas_summary.json).
Module: [`deep/atlas.py`](../deep/atlas.py). 6 checks PASS; each of the 6 controls fails as it must.

**The model** (a design model, not a measurement):
- an anchor ray at the window's centre, with the point on it at eye height;
- its bearing measured every 1 cm over a 1 m window, with 0.1° noise (a proposed angular resolution), the anchor's own
  bearing exact;
- known poses, so the arc's rotation is predicted;
- σ_r is Fisher's bound on range along the ray.

| check | result | control (must fail) | control result |
|---|---|---|---|
| analytic d b/d r equals the numerical derivative | 4.2e-8 of its median size | steps 2 % longer | 1.9e-2 |
| line, 10 steps of 0.1 m: equals T0's Fisher bound (`motion/derotate.py`) | 2.9e-15 relative | T0's bound with steps 20 % longer | median 21 % |
| an arc with R = 1e7 m is the line | 1.0e-7 relative | R = 20 m | 5.2 % |
| line: no information on the path line | I = 1.9e-33 | 1 cm off | I = 1.4e-6 |
| arcs: no blind cell on the grid; the turn axis's range carries information | 0 blind cells; I = 1.28 | the line's grid | 60 blind cells |
| time step: the parallax spread is \|sin ψ\| (1/r_lo − 1/r_hi) | 3.5e-8 relative | arcs with the rotation left in | ≥ 10 % off |

Three checks were corrected on their first run. No threshold moved, and the reasons are in the code and the commit:
- Check 1's error was first measured relative to the derivative, which is undefined where the derivative crosses zero.
  It is now measured against the derivative's median size.
- Check 1's control, a constant yaw, cannot change d b/d r. It now lengthens the steps by 2 %.
- Check 4 declared the turn axis blind (I ≤ 1e-20) and **failed at I = 1.28**. That is how the arc's lack of a blind
  direction was found. The check now states what is true, and the line's blind cells are its control.

**σ_r / r at 3 m, by bearing from the heading** (1 m window, 1 cm steps, 0.1°):

| bearing | 1° | 10° | 30° | 90° | 150° | 179° |
|---|---|---|---|---|---|---|
| line | 0.097 | 0.0097 | 0.0035 | 0.0019 | 0.0035 | 0.097 |
| arc R = 4 m | 0.038 | 0.011 | 0.0036 | 0.0018 | 0.0036 | 0.038 |
| arc R = 1.6 m | 0.015 | 0.011 | 0.0037 | 0.0018 | 0.0037 | 0.015 |

Exactly on the heading, the line is blind; the arcs give 0.034 (R = 4 m) and 0.014 (R = 1.6 m).

**The largest time step** that keeps the unpredicted parallax within one resolution element (0.1°), in cm:

| angle from travel ψ | 5° | 10° | 30° | 60° | 90° |
|---|---|---|---|---|---|
| prior band, 0.5–20 m | 1.0 | 0.52 | 0.18 | 0.10 | 0.09 |
| converged ±10 % at 3 m | 30 | 15 | 5.2 | 3.0 | 2.6 |

Figures: [`stage3_atlas.png`](runs/issue-3/figures/stage3_atlas.png) (precision around the head, polar),
[`stage3_profiles.png`](runs/issue-3/figures/stage3_profiles.png) (the 3 m profile and the time steps).

**Reading:**
- **Arcs have no blind direction.** Curving the path fills the line's blind cone at the heading: tighter turns fill
  it more. Elsewhere, lines and arcs agree within about 10 % (at 10° from the heading the arcs are slightly worse). Lateral directions are the most precise
  on both, at about 0.2 % at 3 m.
- **Time sampling should be driven by uncertainty, not fixed.** Before a point's range is known, lateral rays need
  sub-millimetre steps to stay within a resolution element. Once range is within ±10 %, 2.6 cm suffices laterally and
  30 cm near the heading. Sampling can start fine and coarsen as each point converges: coarse-to-fine in time,
  per direction and per point.
- **For the sensor (stage 4).** Lateral slits deserve the finest angular resolution and the densest time sampling. On
  arcs, slits near the heading also carry range, which a line never gives. M4's windows of 10 cm steps sit far
  outside the tracking regime for lateral rays: one 10 cm step moves a lateral point at 3 m by about 1.9°, about
  19 resolution elements.

### Stage 4: the sensor, a slit fan on fov-render's Panorama (#4; Chat sandbox)

**Rendering path** (proposed on #4; a decision for Luiz, reversible). fov-render's existing **Panorama** sensor
(head-locked, equirectangular) carries the slit fan, so fov-render needs no change.
- With the head locked to the tangent, each column is a vertical slit at bearing −lon from the heading, and each row an
  elevation. That is exactly the arc's concentric-mosaic (β, v = tan lat); the line's pencil coordinates come from the
  same rays.
- Per-slit time sampling is emulated by rendering dense looks and keeping each slit's samples at its own rate.
- A `SlitFan` sensor in fov-render (rendering only the needed columns, per look) is worth it only if cost bites.
- Cost (Chat sandbox, calibration room, width 720 = 0.5°/px): 10.1–10.3 s per look at 16 spp; 39 s at 64 spp in a
  first, untracked trial (one look, not in the repo). The design resolution of 0.1° (width 3600) is Code's, on the GPU.

**The schedule is solved exactly.** Stage 3's ds_max is the first-order step. Over a finite step a near point gets
closer and its parallax grows. S4.3's first run caught this: at 10° from travel, a point at 0.5 m overshot one pixel
by 5.5 %. `SlitFan.step` now solves the straight step exactly by bisection on the bearings of the band's two ends.

**Run** (`runs/stage4-arc`, record [`run.json`](runs/issue-4/run.json)): `python -m deep stage4-render --run
runs/stage4-arc` at `e7d821a` (clean). Three looks on a left-turning arc (R = 1.6 m) from the calibration room's
EYE, heading +Y, at s = 0, 1 and 10 cm; width 720, 16 spp, seeds 9000 + k, CPU, 31 s.

**Checks** (`python -m deep selftest --stage 4 --run runs/stage4-arc` at `e7d821a`, clean; record
[`stage4_selftest.json`](runs/issue-4/stage4_selftest.json)). 3 checks PASS; each control fails as it must:

| check | result | control (must fail) | control result |
|---|---|---|---|
| S4.1 the carrier's pixel rays have the designed slit coordinates (bearing = −lon, v = tan lat) | 5.9e-16 | bearing sign flipped | median 1.61 rad |
| S4.2 every rendered ray is the designed ray R_head d_local; its bearing is its column's | 6.4e-15°, bearing 2.5e-14° | designed head yawed 0.5° | median 0.43° |
| S4.3 each slit at its scheduled step: unpredicted parallax within one pixel (line and arc, 7 slits, band 0.5–20 m) | ≤ 1.002 px | twice the step | ≥ 1.93 px |

**The schedule at 0.5°/px**, largest step per slit in cm, while 0.5–20 m uncertain / once ±10 % at 3 m (figure
[`stage4_slit_fan.png`](runs/issue-4/figures/stage4_slit_fan.png), at `efbc768`):

| angle from travel | 12° | 30° | 60° | 90° | 120° | 150° |
|---|---|---|---|---|---|---|
| uncertain, 0.5–20 m | 2.1 | 0.88 | 0.51 | 0.45 | 0.52 | 0.91 |
| converged, ±10 % at 3 m | 45 | 23 | 14 | 13 | 16 | 31 |

At the design resolution of 0.1° the steps are five times shorter (stage 3's table).

**Reading.** The sensor exists without new code in fov-render: a panorama is a slit fan whose columns can each be kept
at their own rate. What it does not give for free is cost: the dense looks that the uncertain phase needs (sub-cm
laterally) are many renders. That is the case for Code's GPU, and later perhaps for a `SlitFan` sensor that renders
only the slits due at each look.

### Stage 5a: the oracle on renders, short windows (#5; Chat sandbox)

**What it is.** [`deep/oracle.py`](../deep/oracle.py): a perfect matcher, as M4's O-M. Every hit of the reference look
(a window's middle) has its true point P from Position. P is projected into every other look and kept where that look
sees the same surface (M1.3's agreement, 2 px at the range). There its bearing and elevation are exact or carry
Gaussian noise of σ ∈ {0.25, 0.5, 1} px (0.5°/px). Range along the anchor ray is fitted by Gauss–Newton through the
known poses, with analytic derivatives. Usable: a 95 % interval within ±10 % (as M4).

**Runs** (calibration room, from the EYE heading +Y, Panorama 720 × 360, 16 spp, CPU; records in
[`runs/issue-5/runs/`](runs/issue-5/runs)):

| run | looks | window | rendered at | seconds |
|---|---|---|---|---|
| line20 (`s5a-line`) | 21 | 20 cm, 1 cm steps | `5ec7a6f` | 222 |
| arc20 (`s5a-arc`), R = 1.6 m, left | 21 | 20 cm, 1 cm steps | `5ec7a6f` | 225 |
| pivot (`s5a-pivot`) | 21 | 20°, 1° steps | `5ec7a6f` | 221 |
| line50 (`s5a-line50`), addendum | 21 | 50 cm, 2.5 cm steps | `43e6177` | 234 |
| arc50 (`s5a-arc50`), R = 1.6 m, addendum | 21 | 50 cm, 2.5 cm steps | `43e6177` | 236 |

Commands: `python -m deep stage5a-render --kind {line,arc,pivot} --run runs/s5a-K --seed-base 9200|9300|9400`, and for
the addendum `--ds 0.025 --seed-base 9500|9600`.

Three departures from #5, said here:
- The pivot has 21 looks over 20°, not 11 over 10°; `run_poses` shares the look count, and a longer pivot is the
  harder control.
- #5 named the sectors but not the angle they are measured in. The first report used bearing over all elevations,
  where floor and ceiling anchors straight ahead sit far from the heading in 3-D and hide the line's blind cone. The
  tables now give three ways: the 3-D angle ψ from the heading (primary), bearing at eye height (|lat| < 10°, stage 3's
  setting), and bearing over all elevations. The checks did not change.
- The 50 cm windows are an addendum, with tables only and no checks. The 20 cm windows cannot show the arc's heading
  gain; the atlas predicted that, and the addendum tests it.

**Checks** (`python -m deep stage5a --line runs/s5a-line --arc runs/s5a-arc --pivot runs/s5a-pivot --out
docs/runs/issue-5` at `60dd9cb`, clean; record [`stage5a.json`](runs/issue-5/stage5a.json)). 3 checks PASS; each control
fails as it must:

| check | result | control (must fail) | control result |
|---|---|---|---|
| O5.1 no noise: the fit recovers the true range on every anchor seen by another look | 1.4e-13 | the looks' centres off by 1 cm | median 2.8 % |
| O5.2 eye height, every look sees it: the oracle's Fisher equals stage 3's atlas (line and arc; 2232 and 2316 anchors) | median 9.4e-5 | the atlas over a window twice as long | median 100 % |
| O5.3 the pivot carries no range | I ≤ 9.8e-24 of the line's; none usable | the line is usable | 90.9 % |

**Usable fraction, %, by the 3-D angle from the heading** (`python -m deep stage5a-table line20=… arc20=… line50=…
arc50=… pivot=… --out docs/runs/issue-5` at `594c7cc`, clean; record [`stage5a_table.json`](runs/issue-5/stage5a_table.json)):

| run | σ | heading ψ < 15° | lateral 60–120° | behind ψ ≥ 165° | all |
|---|---|---|---|---|---|
| line20 | 0.25 px | 0 | 100 | 0 | 90.9 |
| | 0.5 px | 0 | 90.9 | 0 | 69.0 |
| | 1 px | 0 | 62.5 | 0 | 39.4 |
| arc20 | 0.25 / 0.5 / 1 px | 0 / 0 / 0 | 99.9 / 90.9 / 62.6 | 0 / 0 / 0 | 90.9 / 68.8 / 39.4 |
| line50 | 0.25 px | 27.8 | 100 | 59.1 | 98.3 |
| | 0.5 px | 16.6 | 100 | 0 | 93.5 |
| | 1 px | 0 | 99.8 | 0 | 78.3 |
| arc50 | 0.25 px | 16.2 | 100 | 63.2 | 98.2 |
| | 0.5 px | 5.8 | 100 | 0 | 93.4 |
| | 1 px | 0 | 98.8 | 0 | 78.0 |
| pivot | every rung | 0 | 0 | 0 | 0 |

At eye height (the walls, 1.7–5 m), the lateral sector is usable at 99.8 / 50.3 / 1.2 % (line20, 0.25 / 0.5 / 1 px)
and 100 / 99.9 / 98.9 % (line50); arcs within a point of the lines, except arc50 at 1 px (92.5 %). The usable anchors'
95 % intervals cover the truth 94.9–95.0 % of the time on every run and rung.

**Near the heading** (median 95 % half-interval / range at 0.25 px, by ψ; the profile in the same record and figure):

| ψ | 0–2° | 2–5° | 5–10° | 175–178° | 178–180° |
|---|---|---|---|---|---|
| median range, m | 4.8 | 4.8 | 4.8 | 2.7 | 2.7 |
| line20 / arc20 | 3.33 / 1.88 | 1.01 / 0.95 | 0.49 / 0.52 | 0.60 / 0.56 | 1.57 / 1.14 |
| line50 / arc50 | 1.14 / 0.44 | 0.39 / 0.30 | 0.18 / 0.19 | 0.25 / 0.19 | 0.65 / 0.25 |

Figures (at `60dd9cb`): [`stage5a_maps.png`](runs/issue-5/figures/stage5a_maps.png) (the half-interval over each
reference panorama, the ±10 % contour) and [`stage5a_profile.png`](runs/issue-5/figures/stage5a_profile.png) (its
median against ψ).

**Reading:**
- **The oracle works on renders and agrees with the atlas.** It recovers range exactly without noise, its Fisher bound
  is stage 3's to 1e-4, the pivot carries nothing, and its intervals are calibrated (95.0 % coverage).
- **The calibration room does not test visibility.** Over windows up to 50 cm, every anchor is seen by another look
  (≥ 99.999 %). Occlusion is the Classroom's question (5b, stage 6).
- **Window length and pixel noise set precision.** At 0.5°/px, 20 cm windows give the walls only at 0.25 px; 50 cm
  windows give the lateral walls at 1 px. Precision near the heading and behind grows fastest with the window.
- **The arc's heading gain is real on renders but small at these lengths.** At 20 cm, arc and line are the same
  everywhere but the innermost cone. At 50 cm the arc's median interval in the 2° cone is 2.6 times narrower than the line's
  (±44 % against ±114 %), and behind it is also better. The wall ahead is at 4.8 m, and neither reaches
  ±10 % there; the atlas puts the arc at ±10 % at 1.5 m with a 50 cm window and 0.25 px. Between 5° and 15° the arc is
  slightly worse than the line, as stage 3 found, so the ±15° sector counts fewer usable anchors on arc50 than on
  line50. The gain needs longer windows, nearer surfaces or finer pixels (the design's 0.1° is five times finer):
  that is 5b's question.

### Stage 5b.1: 5a's windows at the design resolution (#6; Code, RTX 4090)

**What Code ran.** 5a's commands with `--width 3600 --n 101 --ds 0.01 --device OPTIX`: 1 m windows at 1 cm steps, and
the pivot at 21 looks. Renders were at `b36d8c6`; the tables at `b36d8c6` (stride 25) and `6b0a87b` (stride 7).
Records, logs and timing are in [`runs/dm-issue-6/`](runs/dm-issue-6). The measured numbers are Code's, on the workstation;
the full report is on #6.

- **Cost.** About 12.2–12.8 s per look. Of that, 1.55 s is Cycles; the other ~10.6 s is fov-render writing the EXR
  (207 MB) and the record (183 MB). About 40 GB per 101-look run. The oracle evaluation peaks at 58–61 GB, because it
  holds every record at once.
- **Departures.**
  - `deep/figures.py` (`6b0a87b`): at a stride, each map pixel takes its nearest anchor along its row. The profile's
    pixel angle now comes from the run.
  - A stride-7 addendum. Stride 25 divides 3600, which puts the whole 2° cone on one column.

**Results** (σ = 0.25 / 0.5 / 1 px, at 0.1°/px; stride 7):

| run | ψ 0–2° usable | 2–5° | 5–15° | median 95 % half-interval, 0–2° / 178–180° (0.25 px) |
|---|---|---|---|---|
| line | 93.9 / 60.0 / 1.7 % | 100 / 100 / 76.5 % | 100 / 100 / 99.9 % | ±4.6 % / ±3.3 % |
| arc, R = 1.6 m | 100 / 100 / 100 % | 100 / 100 / 100 % | 100 / 99.4 / 97.4 % | ±1.1 % / ±0.7 % |
| pivot (stride 25) | 0 everywhere | | | |

Everywhere else, line and arc are usable at every rung. Coverage is 94.8–95.1 %. Every anchor is seen by another look.

**Chat's review.**
- The tables match the records.
- The arc's median in the 2° cone (±1.08 %, wall at 4.7 m) matches stage 3's atlas for a 1 m window at 0.025°:
  ±1.10–1.14 % at bearings 0.25–1.5° and 4.7 m (Chat sandbox, `deep/atlas.py`).
- Code's figure change is correct for a scene where every pixel is a hit, as its comment says.

**Reading.**
- With 1 m windows and 0.1° pixels, **the arc makes the heading usable**: ±1.1 % at 4.7 m in the 2° cone, against ±4.6 %
  on the line. In 5a it was ±44 % against ±114 %.
- Between 5° and 15° the arc remains slightly worse at 1 px (97.4 % against 99.9 %), as stage 3 predicted.
- **Two costs to cut for longer paths.** The EXR write is unneeded by the oracle. The oracle's evaluation holds every
  record at once: `deep/fusion.py` (5b.2) loads them one at a time; `deep/oracle.py` should too.
- **Done at `981f361`** (Chat):
  - `deep/oracle.py` loads records one at a time. Stage 5a's checks reproduce their record exactly.
  - `--hit-stride` bins a random share of each look's hits, so it no longer falls on fixed columns.
  - `--drop-exr` deletes each EXR once its record exists. That saves disk only: fov-render always writes the EXR,
    because it builds the record from it. Saving the write time would be an fov-render issue.
  - The map's colour floor follows the runs.
### Stage 5b.2, Chat part: the composed path and the fusion in world 3D (#7; Chat sandbox)

**What it is.** [`deep/fusion.py`](../deep/fusion.py). The design and the checks were declared on #7 before the code
was written.
- **Why not windows.** Sliding windows share looks. Merging their estimates would count the same measurement several
  times. So the oracle's fusion is a joint fit.
- **Cells.** Surface cells are 2 cm voxels of the true points.
- **The fit.** Each cell's 3-D point is fitted by Gauss–Newton to its bearing and elevation in every look that sees it
  (M1.3's agreement), each look counted once. A step that raises the cost is halved.
- **Covariance.** σ² × the pixel angle² × H⁻¹.
- **Usable.** The 95 % interval along the ray is within ±10 % of range from every look that sees the cell.

**Runs** (calibration room, from the EYE heading +Y, Panorama 720 × 360, 16 spp, CPU, 37 looks every 2.5 cm). Each
path is rendered as two runs (looks 0–18 and 19–36). Records are in [`runs/dm-issue-7/runs/`](runs/dm-issue-7/runs).
- **composed:** 30 cm line, then a 30 cm left arc (R = 1.6 m, 10.7°), then a 30 cm line. Rendered at `5d34b5f`,
  194 + 187 s.
- **straight:** a 90 cm line, for comparison. Rendered at `f5dfa76`, 191 + 181 s.

Commands: `python -m deep stage5b2-render [--path straight] --run runs/s5b2-{a,b,sa,sb} --first 0|19 --last 18|36
[--seed-base 11000]`.

**Checks** (`python -m deep stage5b2 runs/s5b2-a runs/s5b2-b --out docs/runs/issue-7` at `b8300e9`, clean; record
[`stage5b2.json`](runs/dm-issue-7/stage5b2.json)). 3 checks PASS; each control fails as it must. The straight path passes
the same checks at `f5dfa76` ([`stage5b2_straight.json`](runs/dm-issue-7/stage5b2_straight.json)). There, the F1 control
moves every look, since a straight path has no join.

| check | result | control (must fail) | control result |
|---|---|---|---|
| F1 no noise: the fused points are the true points (432 633 cells, 99.95 % seen by two looks) | 7.4e-14 of range | looks after the first join moved 1 cm | median 1.0e-2 |
| F2 the fused σ is honest: std of along-ray error / Fisher σ (30 draws, 0.5 px, 2000 usable cells) | 0.9993 | each look counted twice (the window-overlap mistake) | 1.413 |
| F3 the usable cells' 95 % intervals cover the truth (0.25, 0.5, 1 px) | 95.0, 94.9, 94.9 % | σ halved | ≤ 67.4 % |

**F1 failed on its first run, at `5d34b5f`** (record kept:
[`stage5b2_first_run_F1_fail.json`](runs/dm-issue-7/stage5b2_first_run_F1_fail.json)).
- **The failure.** Two cells were off by up to 2.3e5 of range: one on the ceiling straight above the path, one on the
  floor straight below. Both are seen at up to 89.8° elevation, where lon is singular, and a full Gauss–Newton step
  threw them away.
- **The fix.** The fit now halves such steps. No threshold moved.
- **Also changed.** A dry run on 5a's line50 run (not a record) had found one such cell still moving after 15 steps,
  so the fit now iterates to convergence.

**Results** (from the same records):

| path | σ | usable cells | coverage | median / 95th-percentile 3-D error |
|---|---|---|---|---|
| composed | 0.25 px | 96.7 % | 95.0 % | 1.3 / 10.1 cm |
| | 0.5 px | 91.5 % | 94.9 % | 2.5 / 15.9 cm |
| | 1 px | 77.0 % | 94.9 % | 4.1 / 20.4 cm |
| straight | 0.25 / 0.5 / 1 px | 96.7 / 91.6 / 76.7 % | 95.0 / 95.0 / 95.0 % | 1.3 / 2.5 / 4.1 cm median |

**By bearing from the path's middle, relative to the start heading** (Fisher gate at 0.5 px;
[`stage5b2_cones.json`](runs/dm-issue-7/figures/stage5b2_cones.json), at `db65ef7`):

| path | ahead < 15° | ahead 15–30° | lateral 60–120° | behind > 165° |
|---|---|---|---|---|
| composed | 65.6 % | 78.5 % | 100 % | 91.0 % |
| straight | 61.7 % | 82.2 % | 100 % | 90.7 % |

Figures (at `db65ef7`): [`stage5b2_topdown.png`](runs/dm-issue-7/figures/stage5b2_topdown.png) (the cells from above,
usable or not, with each path) and [`stage5b2_progress.png`](runs/dm-issue-7/figures/stage5b2_progress.png) (the usable
fraction as the path is travelled).

**Reading:**
- **Joint fusion is right, and window fusion would not be.** The fused σ is honest to 0.1 %. Counting each look twice
  (what merging overlapping windows does) makes σ too small by √2, and F2's control shows it at 1.413.
- **A 90 cm path in the calibration room fuses most of the room at 0.5°/px.** 91.5 % of the visible surface is usable
  at 0.5 px, and 77 % at 1 px.
- **A short arc changes almost nothing overall.** A 10.7° turn moves the totals by under half a point, and the
  progress curves lie on each other. It shifts precision between neighbouring directions: more ahead within 15° of the
  start heading (65.6 against 61.7 %), less at 15–30° (78.5 against 82.2 %). Stage 3 predicted that trade.
- **What is not usable off the heading is mostly what few looks see.** Off the heading, cells that fail are seen by a
  median of 13 of the 37 looks, against 37 for those that pass. If every look saw them, only 0.5 % would fail (a
  diagnostic, not in the records). They are surfaces at grazing incidence, where M1.3's 2 px agreement rejects most
  looks, or cells occluded behind the boards; this run does not separate the two.
- **Cost.** The checks take 5.7 min in the Chat sandbox, just over the ~5 min batch rule. On Code's machine, at
  3600 wide, the cells stay the same (2 cm voxels), but each look has 25× the samples to load and bin. Code may need to
  subsample the hits before binning, and should say how.

**Addendum: a 90° turn** (Luiz agreed on #7 to a real turn, 2026-11-16, in Chat).
- **The path.** 30 cm line, then a left arc of 90° at **R = 1 m**, then a 30 cm line. The turn was proposed at
  R = 1.6 m, but at 1.6 m the arc runs into a board of the calibration room: 0.8 cm from its surface points, against
  18 cm at 1 m.
- **The run.** `python -m deep stage5b2-render --path turn90 --step 0.1 --run runs/s5b2-turn --seed-base 12000` at
  `4892e22` (clean). 22 looks every 10 cm, ending at 2.1 m of the path's 2.17 m; 240 s. Record:
  [`runs/dm-issue-7/runs/s5b2-turn`](runs/dm-issue-7/runs/s5b2-turn).
- **What else changed.** `run.json` now records the path, its start and its step. Records are loaded one at a time.
  `--hit-stride` and `--max-cells` bound memory and time for Code. The refactored fusion reproduces the composed
  path's record exactly (cells, F1–F3, rungs, progress).

**Checks** (`python -m deep stage5b2 runs/s5b2-turn --out docs/runs/issue-7` at `4892e22`, clean; record
[`stage5b2_turn90.json`](runs/dm-issue-7/stage5b2_turn90.json)). All pass: F1 3.2e-14 (control 4.2e-3); F2 1.0018
(control 1.417); F3 95.0 / 95.0 / 94.9 % (σ halved ≤ 67.3 %).

| path | length | looks | usable at 0.25 / 0.5 / 1 px | median 3-D error at 0.5 px |
|---|---|---|---|---|
| straight | 0.9 m | 37 | 96.7 / 91.6 / 76.7 % | 2.5 cm |
| turn90 | 2.1 m | 22 | 99.5 / 98.4 / 92.8 % | 1.6 cm |

By bearing from the path's middle, relative to the start heading, at 0.5 px
([`turn90/stage5b2_cones.json`](runs/dm-issue-7/figures/turn90/stage5b2_cones.json)):
- turn90: ahead < 15° 98.6 %, 15–30° 98.0 %, behind 100 %;
- straight: 61.7 %, 82.2 % and 90.7 %.

On the turn, 92.8 % of the cells first become usable on the arc, 5.4 % on the first line and 0.3 % on the last. 1.5 %
never do. Figure: [`turn90/stage5b2_topdown.png`](runs/dm-issue-7/figures/turn90/stage5b2_topdown.png).

**Reading:**
- **A real turn closes the line's blind cone and most of the grazing losses.** As the heading sweeps, the wall ahead
  and the boards seen edge-on from the straight path come into view from other directions.
- **Turning, not only length** (an equal-length straight path, added after the first reading). `straight_long` is a
  2.17 m line from 2 m further back (`--start 0,-2,90`, so it clears the box ahead), 22 looks every 10 cm, rendered at
  `ff7f8ee`; checks at `ff7f8ee`, all pass ([`stage5b2_straight_long.json`](runs/dm-issue-7/stage5b2_straight_long.json)).
  The figures are in [`turn90_vs_long/`](runs/dm-issue-7/figures/turn90_vs_long).

  | path | usable at 0.25 / 0.5 / 1 px | median 3-D error at 0.5 px | ahead < 15° | ahead 15–30° |
  |---|---|---|---|---|
  | turn90 | 99.5 / 98.4 / 92.8 % | 1.6 cm | 98.6 % | 98.0 % |
  | straight_long | 98.0 / 94.2 / 85.3 % | 1.3 cm | 74.3 % | 89.9 % |

  At equal length and sampling, the turn fuses 4 to 7 points more of the room, and it closes the cone ahead (98.6 %
  against 74.3 %). The straight path's median error is smaller: it sees more of the room from the side, at longer
  baselines. The starts differ by 2 m, so the scene each path sees is not quite the same.
- **Subsampling hits changes the cell set.** With `--hit-stride 5 --max-cells 50000` (a smoke test of the options,
  Chat sandbox, not a record), the turn gives 99.1 % at 0.5 px. Paths compared against each other must use the same
  stride and cell settings.

### Stage 5b.2, Code part 1: the calibration room at the design resolution (#7; Code, RTX 4090)

**What Code ran.** The 90° turn and the equal-length straight path at 3600 wide, 1 cm steps (218 looks each), with
`--drop-exr`. Renders were at `0b125a5`. Checks used `--cell 0.02 --hit-stride 23 --max-cells 200000`; records are at
`53b81c8` and `1fd9b3d`, in [`runs/dm-issue-7/code/`](runs/dm-issue-7/code). The numbers are Code's, measured on the
workstation; the full report is on #7.

**Cost.** About 12–13 s a look (1.6 s of it Cycles): 45 and 43 min per path. Each fusion check took about 17 min.

**Results.**
- `straight_long` passes every check.
- `turn90` passes F2, F3 and every control.
- Usable at 0.25 / 0.5 / 1 px: turn 99.95 / 99.87 / 99.75 %, straight 99.87 / 99.71 / 99.36 %.
- The 3-D error at 0.5 px has a median of 1.1 mm on both paths. Its 95th percentile is 7.4 mm on the turn and 19.9 mm
  on the straight.
- Ahead within 15°: 99.63 % on the turn against 98.19 % on the straight. From about 0.66 m the turn pulls ahead,
  reaching 95 % of the cells at about 0.68 m against about 0.87 m.

**F1 failed on the turn: one cell of 199,991, at 2.6 % of range.** Code traced it to `fuse`.
- **The cause.** The cell is a floor point 0.34° from a look's nadir, under the arc. Starting 5 % beyond the truth
  along one ray, the fit stalled on another look's nadir, where lon is undefined.
- **Reproduced in the Chat sandbox without renders.** 5 of 2000 synthetic floor cells under the turn's looks stall
  the same way.
- **The fix** (Code's option a, `5a00828` → `3edf1ac`). Each cell starts from the least-squares intersection of its
  observed rays, or from the earlier start, whichever fits the observations better. A numerically singular step falls
  back to the pseudo-inverse. Two intermediate versions crashed on noisy, almost parallel rays in the sandbox (see the
  commits).
- **New check F1b.** No noise; the 2000 floor cells under the turn's looks are all recovered (7.6e-16). Its control,
  the earlier start, stalls on 5.
- **Sandbox reruns at `3edf1ac`** ([`runs/dm-issue-7/rays/`](runs/dm-issue-7/rays)). The composed, turn90 and straight_long
  paths pass F1, F1b, F2, F3 and every control. Usable fractions and coverage are unchanged to four decimals.
- **The estimator and every threshold are unchanged.**

**The Classroom.** Code's smoke test renders `scenes/classroom/classroom_eye.blend` with `sensor.render` as it stands:
97.6 % of rays hit, and the window band carries `inf`, which the oracle and the fusion already skip. Chat accepted
Code's recommended start poses (2026-11-17, #7):
- the turn from `0.897,0.459,90` (up the aisle at x = 0.897; the arc ends toward the front-door side);
- the straight from `0.897,-1.541,90`, 2 m behind the turn's start, as in the room.

### Stage 5b.2, Code part 2: the room after the F1 fix, and the Classroom (#7; Code, RTX 4090)

Every step ran at `3d82252` with `deep/` clean. Records are at `28e3ac2`, in [`runs/dm-issue-7/code/rays/`](runs/dm-issue-7/code/rays)
and [`runs/dm-issue-7/code/classroom/`](runs/dm-issue-7/code/classroom). The numbers are Code's, measured on the
workstation; the report is on #7. Chat checked them against the records.

**The room again.** Both paths pass F1, F1b, F2, F3 and every control. F1 on the turn went from 0.026 to 6.5e-14 of
range, and every other number is part 1's.

**The Classroom** (`classroom_eye.blend`; turn from `0.897,0.459,90`, straight from `0.897,-1.541,90`; 218 looks each
at 1 cm, 3600 wide, about 14.5 s a look; `--cell 0.02 --hit-stride 23 --max-cells 200000`). Every check passes on
both paths.

| | turn90 | straight_long |
|---|---|---|
| seen by two looks | 99.978 % | 99.959 % |
| usable at 0.25 / 0.5 / 1 px | 99.71 / 99.23 / 98.33 % | 99.64 / 99.28 / 98.59 % |
| median / p95 3-D error at 0.5 px | 1.5 / 25.4 mm | 1.4 / 21.6 mm |
| coverage at 0.25 / 0.5 / 1 px | 94.96 / 95.03 / 94.99 % | 95.06 / 94.96 / 94.96 % |
| 95 % of cells usable at | 1.35 m | 1.36 m |

- **The window band's edge** (Code's diagnosis, no check changed). Cells within 2 px of a missed ray (7–8 %) are exact
  under F1, at least as usable as the rest, and their coverage stays within 95 ± 1 %. Of the cells seen by fewer than
  two looks, 3 of 44 (turn) and 7 of 82 (straight) are at the band.
- **Cells outside the room.** The map holds some: through the front door, through an opening in the left wall, and
  beyond the right-hand windows.

**Reading (Chat).**
- **With perfect correspondences at the design resolution, both paths saturate.** About 99 % of the surface is usable
  at 0.5 px in both scenes, so the ±10 % gate no longer separates paths.
- **The geometry shows only at the margins, and the margins depend on the scene.**
  - The room: the turn reaches 95 % sooner (0.68 against 0.87 m) and has the smaller error tail (p95 7.4 against
    19.9 mm).
  - The Classroom, mostly near desks and chairs: the curves coincide, and the straight path's tail is smaller (21.6
    against 25.4 mm).
- **The comparison is of paths with their own surroundings.** The starts are 2 m apart, so each path sees a different
  cell set.
- **What decides the result from here is matching, not the path.** Under the oracle, a smooth path with a real turn
  costs nothing and closes the line's blind cone (5b.1: the heading becomes usable). The open question is which
  correspondences a real matcher can deliver along such a path: stage 7.

### Demo: the Classroom tour (#9; Chat, then Code)

**The tour.** The straight path up the aisle to the turn's start (2.00 m), then the 90° turn: 418 looks at 1 cm,
4.17 m. It reuses #7's renders (3600 wide).

**What it shows.** `deep/demo.py`, after D1, draws two videos: range and error. Each frame has the panorama, a top
view, a 3-D view and the progress curve. The depth is the oracle's at 0.5 px (DERIVED: a display).

**Checks.**
- Chat sandbox at `06153e1`: V1 (the video's first-order points equal `fusion.fuse`, median 0.0014 σ) and V2 (the tour
  is the planned curve, 5e-16) pass, and their controls fail.
- Code, Classroom at `2213227`: V1 0.00013 σ and V2 6.7e-16 pass, and their controls fail. 99.3 % of the cells are
  usable at the end. The run took 37 min at 1.4 GB.
- Records: [`runs/issue-9/`](runs/issue-9).

**Code's one change** (`2213227`, display only): the 3-D views fit the projected cells per azimuth with one scale for
the orbit. Cells seen outside the room (door, opening, windows) had pulled the fixed framing off the room.

**Where the videos are.** On the workstation, 2 × about 140 MB, 27.9 s each, with sha256 sums in the records. Luiz
decided (2026-11-18, in Chat) that they stay on the workstation only: not attached to the issue, not a release asset.

### Stage 7a: real matching on a Lambertian world (R0) and on renders (R1) (#14, #15; Chat sandbox)

**The question.** Can traces be matched from images alone, now that their geometry is known? The test is on the anchors with texture along the trace: 20,000 per run, from the 15 % with the strongest gradient along the trace. The truth is the reference look's positions.

**The data.**
- **R0:** one clean 256-spp panorama of the room, re-projected to every pose. It is point-sampled: no noise, but pixels change in whole jumps.
- **R1:** Code's renders (#15): the calibration room at 720 wide and 128 spp; 101 looks at 1 cm on a 1 m line and on a 1 m arc (R = 1.6 m). The release is `data-r1-calib-720`; the sha256 sums were checked in the Chat sandbox.

**The three matchers** (`deep/match.py`):
- **B, the trace sweep:** a global search over inverse range along each anchor's ray. It is scored by the truncated spread of the image along the predicted trace over the 101 looks, and it marks an anchor reliable when its best cost is low and twice as good as the second-best.
- **A2, Lagrangian:** Gauss–Newton on inverse range from a 2 m start, with the window of looks doubling from ±1 to ±50. Temporal continuity takes the place of the search.
- **A1, Eulerian:** the instantaneous flow at fixed pixels from three looks (2 cm), solved for inverse range with the flow's direction known.

The checks K1–K7 were declared on #14 before each was built.

**Results** (Chat sandbox; records `docs/runs/issue-14/stage7a_b.json` at `26bb99e`, `stage7a_k3.json` at `d1c0ba8`, `stage7a_a_r0.json` and `stage7a_a_r1.json` at `41b2177`). Each cell gives the anchors within ±10 %, with the median |error| in brackets.

| | R0 line | R0 arc | R1 line | R1 arc |
|---|---|---|---|---|
| B, all anchors | 79.3 % (1.3 %) | 79.0 % (1.5 %) | 87.1 % (0.9 %) | 86.9 % (0.9 %) |
| B, off depth edges | 92.8 % | 91.4 % | 96.9 % | 95.5 % |
| B, at depth edges (about 21 % of anchors) | 32.1 % | 34.4 % | 51.0 % | 52.0 % |
| B, marked reliable: kept, then within ±10 % | 51.9 %, 99.3 % | 49.5 %, 99.3 % | 77.6 %, 94.8 % | 75.6 %, 95.2 % |
| A2, all anchors | 72.7 % (1.5 %) | 70.9 % (1.8 %) | 85.6 % (1.0 %) | 84.8 % (0.9 %) |
| A2, marked reliable: kept, then within ±10 % | 59.0 %, 98.3 % | 54.6 %, 97.9 % | 79.5 %, 93.6 % | 76.1 %, 94.2 % |
| A1, ψ 15–165° | 14.7 % (44 %) | 16.7 % (39 %) | 43.4 % (11.9 %) | 36.6 % (15.5 %) |
| anchors per second, B / A2 / A1 | 1,507 / 3,364 / 134,133 | 1,509 / 3,267 / 138,044 | 1,556 / 3,762 / 134,119 | 1,537 / 3,774 / 137,155 |

**The checks:**
- **K1, K2 (B on R0) fail**, at 79 % against 90 %.
- **K3 (B's mark on R0):** the line passes; the arc fails on coverage.
- **K4 (A2 on R0) fails.**
- **K4b, the hypothesis that temporal continuity recovers the anchors B refuses, fails.** On B's unreliable anchors off depth edges, A2 is 65.9 % (line) and 63.1 % (arc) within ±10 %, against B's own 79.3 % and 77.6 % there. The no-schedule control does fail (40.2 % and 37.7 %): the growing window matters to A2, but it does not beat the global sweep.
- **K5 (A1 on R0) fails.**
- **K6 (the marks on R1):** B on the arc passes. B on the line fails, at 94.8 % against 95 %. A2 fails on both.
- **K7 (A1 on R1) fails.**
- Every control fails, as it must: the mirrored path, random marking, and A2 without its schedule.

**What it says:**
- **Renders are easier than R0.** Area-sampled pixels make the traces smooth, so B and A2 both gain about 8 points. At depth edges they gain about 18 points.
- **On R1, B and A2 nearly agree.** Both are right on 84 % of the anchors, only one of them on 4–5 %, and neither on 12 %. The failures are where both fail:
  - depth edges (about half right);
  - the heading cone at 0–15° (37–49 % right). At 720 wide the oracle is also weak there (#15: heading ±15° usable 70 % (line) and 89 % (arc) at σ = 0.5 px).

  So what is left is in the data, not in the search.
- **The search is not the bottleneck.** A2 reaches B's answers without sweeping, at 2.4 times B's speed.
- **The repeated-texture reading of K3 is not supported.** B's unreliable anchors off depth edges are 78–79 % right, so its ratio test is cautious, not confused.
- **The instantaneous flow is dense and fast** (90 times B), **but at 2 cm it carries too little baseline:** a median of 12–16 % on R1. Precision comes from the length of the trace, so the flow's use would be as a dense start for a filter, not as an estimate. This answers the note's §9 for now.

**Next.**
- Depth edges, about a fifth of the anchors and the larger part of the failures: the two-depth handling (one surface before the edge, another after).
- Then the anchors without texture, seeded from the reliable ones.

**Depth edges, method E (K8, declared on #14; Chat sandbox, `9b707d9`, record `docs/runs/issue-14/stage7a_k8.json`).**

- **The diagnosis** (`diag_edge.py`). At the R1 depth-edge anchors B gets wrong:
  - the pixel centre is on the far surface for 94 % of them;
  - B's estimate sits on the near surface for 65–67 %.
  
  B follows the occluding contour, which moves with the foreground. This is stereo's foreground fattening.
- **E:** two flanks at ±2 px along the trace, each ranged by B, with the near or far range picked by pixel coverage.
- **K8 fails on both runs.**
  - At true edges: 50.3 % (line) and 55.7 % (arc), against B's 51.0 % and 52.0 % and the 70 % bar.
  - Off edges, E loses 4–5 points.
  - The controls fail as they must. The coverage rule does carry information: at edges it beats the flipped rule by 7–14 points and the coin by 2.5–6.
- **Why it fails** (`diag_flanks.py`, `diag_flanks_line.txt`).
  - At edge anchors, the flanks are ranged no better than the anchors themselves: 50–51 % against 94 % off edges.
  - This holds whatever the flank's own gradient, so the flanks are not short of texture.
  - The fattening reaches beyond 2 px: over the 1 m window, the foreground's contour sweeps across the background next to it. A background point there is hidden in part of the window, and the contour's coherent motion wins the cost.
  
  An edge cannot be split in space alone. The far surface has to be scored only on the looks where the near one does not hide it.

**Depth edges, method F (K9, declared on #14; Chat sandbox, `2ebef0a`, record `docs/runs/issue-14/stage7a_k9.json`).**

- **F:** the occlusion ordering in time. A far hypothesis, at least 10 % beyond B's range, is scored on each half-window. It replaces B's estimate when its cost is under half of B's.
- **K9 fails on both runs.**
  - At true edges F reaches 49.3 % (line) and 49.9 % (arc), against B's 51.0 % and 52.0 % and the 70 % bar.
  - Off edges it loses 5 points.
  - Both controls fail as they must, but the ordering is barely better than its reversal (49.3 against 47.1 %).
  - The far ranges taken (12 % of anchors, 26–28 % of the edge anchors) are right only 22–26 % of the time, with medians of 15–17 %.
- **What E and F share, and why both fail.** Each scores the far surface against the anchor's own value. At a contour that value is a mixture of both surfaces, which no single surface reproduces. On a half-window, a wrong range at the far side then fits it better than the near trace does.
- **What remains.** Two directions are left, and the choice between them is Luiz's:
  - **A two-layer model per contour anchor:** value = α·near + (1 − α)·far, each moving on its own trace.
  - **An evaluation that accepts what B does.** Most of B's wrong edge anchors sit at the near surface's range, on its silhouette, within a pixel. As 3-D points they lie on a true surface. Judging them by distance to the nearest true surface, rather than by range along the pixel centre's ray, would score them right. That changes the metric, so it is Luiz's decision.

**(b), the surface metric for contour anchors (K10, declared on #14; Chat sandbox, `c28a479`, record `docs/runs/issue-14/stage7a_k10.json`; residual diagnostic `diag_residual.py`, `diag_residual_{line,arc}.txt`).**

- **The metric:** an estimate is surface-right if it is within ±10 % of the true range at any pixel of the anchor's 3×3 neighbourhood. The old metric stays beside it in every record.
- **K10 passes on both runs** (B on R1):

  | | line | arc |
  |---|---|---|
  | at true depth edges, surface-right (old metric) | 75.6 % (51.0 %) | 75.1 % (52.0 %) |
  | overall, surface-right (old metric) | 92.4 % (87.1 %) | 91.6 % (86.9 %) |

  Off edges nothing changes.
- **The controls fail, as they must:**
  - the blend between the neighbourhood's surfaces: 43–45 % at edges;
  - off by 25 %: 2–3 %;
  - the mirrored path: 5–7 %.
- **The reliable marks under the new metric** (reported, not gated):
  - B: 98.3 % and 98.6 %;
  - A2: 97.3 % and 97.8 %.
  
  K6 stays failed: it was declared on the old metric.
- **Half of B's old edge failures were the metric.** The rest, about a quarter of the edge anchors and 5 % of all anchors:
  - mostly lies between the surfaces of its 5×5 neighbourhood (65–71 %), at large depth jumps (median ratio 2.8–3.0);
  - 21–26 % lies in front of every surface;
  - 36 % would count right within 2 px, and widening to 11×11 adds only 3 points;
  - only 18–21 % of it is marked reliable.
  
  So the residual is chiefly blends at big discontinuities: (a)'s target.

**(a), method G, two layers per contour anchor (K11, declared on #14; Chat sandbox, `aa67307`, record `docs/runs/issue-14/stage7a_k11.json`; diagnostic `diag_g.py`, `diag_g_line.txt`).**

- **G:** the flanks at ±3 px are the candidate layers.
  - Each flank is ranged as the near layer on the whole window.
  - Each is ranged as the far layer on each half-window, restricted by the ordering and scored against the flank's own value.
  - A far layer counts as found when B's mark passes it. Pixel coverage then decides near or far.
- **K11 fails, and G does harm.** On the old metric:
  - overall 65.3 % (line) and 67.1 % (arc), against B's 87.1 % and 86.9 %;
  - at edges 48.9 % and 52.7 %;
  - off edges 69.8 % and 70.6 %, against B's 96.9 % and 95.5 %.
  
  Both controls fail as they must.
- **Why.** G finds a "far layer" for 64–65 % of the anchors off depth edges. The diagnostic (line, + flank, the half-window after the reference) traces this to texture:
  - false far layers depend on the flank's texture: 66 % where the flank's gradient along the trace is under a tenth of the anchor's, 29 % where it is over half;
  - they are not a bound effect (0.1 % at the bound).
  
  A half-window fit on a flank with little texture passes B's mark at a wrong range. The flank is not an anchor, and B's mark was calibrated on anchors.
- **Where the edge work stands.** Three ways to model edges (E, F, G) have failed: per-anchor layer decisions are fragile. What does work is B with its mark, judged in 3-D:
  - 92 % surface-right overall;
  - 98 % among the 76–78 % it marks reliable.
  
  The residual is blends, 80 % of them already marked unreliable.

**Anchors without texture, method H (K12, declared on #14; Chat sandbox, `37bd5d8`, record `docs/runs/issue-14/stage7a_k12.json`).**

- **H:** every pixel on a 2-px grid (50,400 targets) takes the best of its 8 nearest reliable seeds' ranges (15,100–15,500 seeds), verified by B's trace cost and refined.
- **The checks:**
  - **K12a fails on coverage:** 75.3 % of the targets, against the 95 % bar. The accuracy part holds: 86.2 % (line) and 87.0 % (arc) surface-right, against 85 %.
  - **K12b passes.** In the least-textured third, H is surface-right 78.3 % and 78.2 %, against B alone at 63.1 % and 62.8 %: +15 points.
  - **The shuffled-seed control fails, as it must:** 75.5 % and 76.4 %.

| surface-right on the targets (line / arc) | coverage | all | least texture | at true edges | ψ 0–15° | ψ 60–120° |
|---|---|---|---|---|---|---|
| H | 75.3 % | 86.2 / 87.0 % | 78.3 / 78.2 % | 75.4 / 74.5 % | 54.0 / 60.6 % | 94.5 / 94.5 % |
| the nearest seed, unverified | 75.3 % | 87.6 / 88.0 % | 80.9 / 79.3 % | 78.2 / 74.2 % | 73.9 / 72.1 % | 96.5 / 95.8 % |
| B alone at every target | 100 % | 76.7 / 76.7 % | 63.1 / 62.8 % | 69.6 / 68.5 % | 44.3 / 53.2 % | 75.7 / 75.9 % |
| control: shuffled seeds | 75.3 % | 75.5 / 76.4 % | 70.3 / 71.2 % | 60.5 / 57.4 % | 38.5 / 28.9 % | 82.4 / 81.3 % |

**What it says:**
- **Seeding is what helps:** +10 points over B alone overall, and +15 where texture is least.
- **Coverage is set by the reach.** The 3×3 block of 10-px cells leaves a quarter of the targets with no seed nearby: the large walls without texture.
- **Verification by the trace cost hurts slightly.** The unverified nearest seed is 1–1.5 points better overall, and 12–20 points better in the heading cone, where traces barely move and the cost cannot tell ranges apart. Yet the cost does carry information where traces move: shuffled seeds are rescued to 75–76 %, and laterally to 81–82 %.
- **So the cost should decide only where it discriminates.** That is a declared change for a next method, not a retune of H.

**Method H2, grown in rounds (K13, declared on #14; Chat sandbox, `971a45a`, record `docs/runs/issue-14/stage7a_k13.json`; diagnostic `diag_rounds.py`, `diag_rounds_line.txt`).**

- **H2:** H's search in rounds, each round's filled targets seeding the next, with the trace cost used only where it discriminates.
- **K13a and K13b fail on both runs.** The control fails, as it must.
  - Coverage reaches 100 %, but H2 is 72.5 % (line) and 73.0 % (arc) surface-right, below B alone at 76.7 %.
  - Round 1 is H's: 75 % of the targets, 88 % right. The later rounds are mostly wrong: 40–44 % in round 2, and 9–32 % after it.
  - The gate seldom engages: H2 is within 0.3 points of "never verify." Always verifying gives 75.5–75.7 %.
- **Where the later rounds land.** 90 % of the targets they fill lie above 30° of elevation, at a true height of 3.2 m: the ceiling, which has no texture.
- **What it means.** Nothing in the images ranges the ceiling: there is no texture on it, so there is no trace to match. Carrying a constant range across it is a guess, and a wrong one, because a plane's range varies across the image.
  - Filling it needs a prior: planes fitted to the reliable seeds, or a room model. That is reconstruction, not matching.
  - The 95 % coverage bar of K12 and K13 was a guess that ignored this. It stays failed as declared.

**The planar prior, method P (K14, declared on #14 after Luiz's decision of 2026-11-20 to stop at H; Chat sandbox, `76e090f`, record `docs/runs/issue-14/stage7a_k14.json`; diagnostics `diag_ceiling.py`, `diag_planes.py` and their outputs).**

- **P:** sequential RANSAC planes (≤ 8, ≥ 500 inliers within 3 cm) on H's points. It fills H's empty targets at the nearest plane met within its support.
- **K14a and K14b fail on both runs.** The control (shuffled ranges) fails, as it must.
  - P fills 28 % of H's empty targets, at 53.3 % (line) and 51.2 % (arc) surface-right.
  - H with P covers 82.3 %, at 83.4 % and 83.9 % surface-right.
- **What P finds:**
  - the floor (twice, 1.7–5 cm apart), all four walls (x = ±3.0, y = ±2.5 m), and a slanted spurious plane or two;
  - **no ceiling.**
  - What it fills on the floor is 100 % right. The ceiling rays it fills meet the walls near their top, and are 37–39 % right.
- **Why** (diagnostic, line):
  - H's 4,374 ceiling points lie a median of 38 cm off the true ceiling; only 604 are within 3 cm. The floor's lie 2 cm off.
  - B's reliable anchors whose pixels are on the ceiling (676) lie a median of 52 cm off it; 134 are within 3 cm. They are mostly fixture and junction edges: right by the surface metric, but not on the ceiling plane.
  - **The calibration room's ceiling carries almost no evidence of its own,** not even enough to fit a plane to.
- **What would close it:** a stronger prior on the room's layout, not on the evidence. For example, a Manhattan room: the ceiling parallel to the floor, closing the walls at their top. That is Luiz's decision.

**Decision (Luiz, 2026-11-20, in Chat): (ii).**
- **The ceiling stays "no evidence."** The planar prior is kept where it is supported, and reported, not gated.
- **The coverage work stops here.** The matcher (B with its mark, then H) goes to the Classroom: R2, #17.
- **On #14's closing:** Luiz closed #14 before K14 was declared, so K14's declaration and its result are comments on the closed issue.

**Stage 7a in short.**
- **The matcher's output:** B's reliable anchors, 98 % surface-right on R1; then H, seeded from them, which covers 75 % of the pixels at 86–87 % surface-right.
- **The ceiling of the calibration room** has no evidence to range it from, and a fitted plane cannot find it.
- **Edges:** three ways of modelling them (E, F, G) failed. Half of the edge "failures" were the old metric, and K10's surface metric records it.

### Stage 7c: R2, the matcher in the Classroom (#17; Code, RTX 4090)

**The run.** 720 wide, 128 spp, 101 looks at 1 cm:
- **line:** `straight_long` from (0.897, −1.541), looks 0–100;
- **arc:** `turn90` from (0.897, 0.459), looks 30–130, R = 1 m.

Renders and matcher at `a0fc8a6`. Records are on `experiment/p7c-r2`, in `docs/runs/issue-17/`:
- `stage7a_r2.json` at `922b117`;
- `diag_r2.txt` at `1407393`.

**The checks, declared on #17 before the data:**
- **K15 fails on coverage only.** B's reliable anchors are 95.4 % (line) and 95.9 % (arc) surface-right, but 45.9 % and 45.5 % are kept, against 50 %.
- **K16 fails.** H is 70.4 % and 78.4 % surface-right on what it fills.
- **K17 fails.** Seeding gains 6.3 and 7.5 points where texture is least, against 10.
- **Every control fails, as it must.**

**Reported:**
- **The Classroom's edges:** 44 % and 31 % of the anchors are at true depth edges, against about 20 % in R1.
- **B off edges:** 84.2 % and 83.9 % surface-right, against 96.9 % and 95.6 %.
- **A2 off edges:** 77.0 % and 75.4 %, worse than B.
- **The planar prior P:** fills 91 % and 98 % of what H leaves empty, at 89.8 % (line) and 34.6 % (arc) surface-right. The arc is not diagnosed.

**Why B drops off edges** (`diag_r2.py`; truth-based; Chat wrote it and ran it on R1, Code ran it on R2). B's wrong anchors off edges are 15.8 % and 16.1 % of the off-edge anchors, against 3.1 % and 4.4 % on R1. They divide among three causes, each of which grows two to five times as a share of the off-edge anchors:
- **occluded:** 22 % and 15 % of the wrong ones;
- **photometric** (the true trace is not consistent where it is seen): 38 % and 31 %;
- **ambiguous** (consistent, but another range costs less): 36 % and 51 %.

**What it says:**
- **B's mark already excludes most of the wrong anchors.** Only about 2 % of all anchors are both marked reliable and wrong.
- **So what is lacking is anchors that are confidently right,** not a better mark.
- **About two-thirds of the wrong ones** (photometric and ambiguous) are failures of B's cost: a single pre-blurred pixel value compared with the reference value. It is too weak a descriptor to tell repeated structures apart, and it is not tolerant of shading or gloss.
- **Temporal continuity does not help:** A2 is worse than B.

**B2, a patch cost (declared on #17; Luiz, 2026-11-20).**
- **What it is:** B's sweep, unchanged, with a different cost per look: 1 − ZNCC of a 5×5 patch translated to the predicted point, truncated at 1.
- **Its mark:** B's rule, restated: mean cost ≤ 0.25 and ratio ≥ 2.

**K18 passes on R1** (Chat sandbox, `5237ca3`, record `docs/runs/issue-17/stage7a_b2_r1.json`):

| surface-right (line / arc) | all | off edges | at edges | reliable: kept, surface-right |
|---|---|---|---|---|
| B | 92.4 / 91.6 % | 96.9 / 95.6 % | 75.6 / 75.1 % | 77.6 / 75.6 %, 98.3 / 98.6 % |
| **B2** | **93.2 / 94.6 %** | **97.5 / 98.1 %** | 77.6 / 80.3 % | 72.8 / 69.6 %, 98.3 / 98.7 % |

- **The controls fail, as they must:**
  - the mirrored path: median 76 % and 79 %;
  - random marking: 93.4 % and 94.5 %. That is close to the bar on the arc, because B2 is mostly right on R1 anyway.
- **B against B2 on the same anchors:**
  - B2 only: 3.0 % and 4.6 %;
  - B only: 2.1 % and 1.6 %;
  - neither: 4.7 % and 3.8 %.
- **Seconds:** B2 takes 217–230 s per path in the Chat sandbox, against B's 14 s (16 times as long).

**K19 fails in the Classroom** (Code, workstation; `c2ae775`, record `docs/runs/issue-17/stage7a_b2_r2.json` at `88fc197`; run through `run_k19.py` because `--rung` lacked `r2`, which Chat fixed at `c4bde89`):

| surface-right (line / arc) | off edges | at edges | reliable: kept, surface-right |
|---|---|---|---|
| B | 84.2 / 83.9 % | 77.5 / 76.0 % | 45.9 / 45.5 %, 95.4 / 95.9 % |
| B2 | 78.1 / 82.2 % | 80.6 / 80.8 % | 28.8 / 30.7 %, 91.7 / 93.5 % |

- **Both bars fail on both paths. The controls fail, as they must.**
- **B2 changes which anchors are right more than how many.** About 8 % of the anchors are right only by B, and 8 % only by B2.
- **H seeded from B2's anchors** covers 68.1 % and 60.5 %, at 66.0 % and 75.6 % surface-right.
- **Why is not diagnosed.** Scale change over the window, or occlusion of the patch, are the candidates; `diag_b2.py` measures both and was not run.

**Decision (Luiz, 2026-11-20, in Chat): B2 stops here.**
- **B is the matcher.** Its reliable anchors are 95–96 % right in the Classroom, at 46 % kept.
- **The next question is end to end:** what B's reliable anchors give once fused along a composed path, against the oracle.

### Records folders (#20; Luiz, 2026-11-20, in Chat: option (a))

- **The problem.** foveal-motion's records came with the fork as `docs/runs/issue-N/`, numbered by its own issues. Deep-motion had been writing its records to the same names, so `issue-6`, `issue-7`, `issue-11` and `issue-19` held both projects' records.
- **The move.** Deep-motion's files in them moved to `docs/runs/dm-issue-N/` (`git mv`; nothing recomputed):
  - 18 from `issue-6`, 80 from `issue-7` and 6 from `issue-11`;
  - stage 8's 6 from `issue-19`, earlier, at `e903425` on `experiment/p8-e2e`.
- **The rule.** A file is foveal-motion's if it is in the tree of `c54f774`, foveal-motion's last commit. The folders it left behind now hold exactly that tree.
- **The links.** This document's links point to the new paths. Commands quoted as they were run keep their `--out` paths, and so do the usage lines inside the moved scripts.
- **From now on,** deep-motion's records go to `dm-issue-N/` (CLAUDE.md, project facts).
- **Exceptions.** `issue-5`, `issue-9`, `issue-14`, `issue-15` and `issue-17` are deep-motion's alone, and stay.

### Stage 8: end to end, B's reliable anchors fused along the Classroom's paths (#19)

**The run.**
- **Renders:** Code's, at `430f029`, R3. The Classroom's full `turn90` and `straight_long` paths: 218 looks each, 720 wide, 128 spp, from #7's starts.
- **The stage:** run by Code at `aee1891`, CPU, 3 min, record [`stage8.json`](runs/dm-issue-19/stage8.json) at `3910b0a`.
- **The method:**
  - B, with its mark, at five reference looks per path (m = 50, 79, 108, 138, 167), each over its own ±50-look window, on 20,000 textured anchors.
  - The reliable estimates are fused into 2 cm world cells keyed by the estimated point, with no truth used. A cell's point is the median of its estimates.
  - A cell is judged right by K10's surface metric, seen from the reference that contributed most to it.
- **The checks** were declared on #19, with two amendments made after the R0 dry run and before any Classroom data:
  - E2's control: members moved 20 %, cells kept;
  - E3's statistic: yield.
- **The dry run** on R0's calibration room ([`stage8_r0.json`](runs/dm-issue-19/stage8_r0.json), Chat sandbox, not gated) had E1 and E2 passing, and E3 failing.

| Classroom (Code, workstation) | turn | straight |
|---|---|---|
| reliable kept, surface-right, per reference | 42–46 %, 95.1–96.0 % | 46–51 %, 95.3–95.7 % |
| **E1:** fused cells right (≥ 95 %) | **94.81 %, FAIL** (35,434) | **95.10 %** (37,452) |
| E1 control: mirrored path | 4.3 % | 0.9 % |
| **E2:** cells from ≥ 2 references right (≥ 97 %) | **98.66 %** (5,239) | **97.74 %** (5,405) |
| E2 control: members moved 20 % | 36.3 % | 35.7 % |
| **E3:** yield within 15° of the heading | **15.8 %** | **17.8 %** |
| E3 control: yield at 60–120° | 50.2 % | 44.0 % |
| coverage of the surface (2 cm cells) | 7.8 % | 6.5 % |

**The checks:**
- **E1 fails on the turn** by 0.19 points; it passes on the straight path.
- **E2 passes on both.**
- **E3 fails:** the turn's yield in the cone is 1.95 points *behind* the straight path's, against the +10 required.
- **Every control fails, as it must.** No threshold was moved.

**What it says:**
- **Fusion along a path works with real matching. Agreement between references is the strong signal.**
  - The cells that a single reference supports are 85 % of all cells, at about 94 % right.
  - The cells that two or more references support are 97.5–100 % right, rising with their number.
- **Coverage is the cost of sparse, cautious anchors:** 7–8 % of the surface's 2 cm cells, from five references of 20,000 anchors each.
- **The turn's geometric advantage does not survive real matching.**
  - Under the oracle at the same 720 wide (#15, calibration room), the arc's heading cone was 19 points more usable than the line's: 89 % against 70 % at σ = 0.5 px.
  - With B in the Classroom, the turn is no better at the heading. It moves yield between sectors instead: +6 points at 60–120° and +12 at 165–180°, but −4 at 15–60° and −15 at 120–165°.
  - **So in the cone, the matcher, not the geometry, is the limit at this resolution.**
- **The Classroom gives far more yield at the heading than R0** (16–18 % against 1–2 %). Its ranges are short (median 1.8–2 m), so even near the heading the parallax is larger.

### Stage 9: the assessment. The perfect and the real matcher on the same data, through the same pipeline (#22)

**The question** (Luiz, 2026-11-20, (i)): how good is the method with the real matcher?
- **The setup:** both matchers ran on R3 (the Classroom, 720 wide, the full turn and straight paths) at the same 12 references per path (every 10 looks, ±50-look windows), through stage 8's fusion and metric.
- **The perfect matcher** is stage 5a's oracle fit: every pixel on a 2-px grid, true bearings with noise of σ = 0.5 px, kept if usable.
- **The real matcher** is assessed in two tiers: B alone, and B + H, as amended on #22 before any data.
- **Provenance:** Code ran it at `e443110` on the workstation's CPU, in 16 min; record [`assess.json`](runs/dm-issue-22/assess.json) at `0792136`. The dry run on R0 is [`assess_r0.json`](runs/dm-issue-22/assess_r0.json) (Chat sandbox).

| the Classroom (turn / straight) | cells right | coverage of the surface | covers, of the perfect matcher's coverage |
|---|---|---|---|
| perfect matcher | 99.99 / 99.98 % | 86.2 / 80.4 % | — |
| real, B | 93.98 / 94.59 % | 10.6 / 8.8 % | 11.7 / 9.8 % |
| real, B, cells from ≥ 2 references | 97.35 / 96.70 % | | |
| real, B + H | 79.0 / 71.9 % | 34.9 / 26.5 % | 39.1 / 30.2 % |

**The checks:**
- **A1 passes.** Its control (mirrored poses) gives 2.9 % and 0.0 %.
- **A2 fails on both paths,** about a point under the 95 % bar. Its control gives 1.5 % and 0.9 %.
- **A3 passes on the turn and fails on the straight path,** by 0.3 points. Its control gives 32–33 %.
- **No threshold was moved.**

**The assessment:**
1. **The geometry is not the limit.** With perfect correspondences, a 4 m walk in the Classroom recovers 80–86 % of the surface at 720 wide, essentially without error. What it misses lies beyond 3 m (61 % covered there), where the intervals widen at this resolution.
2. **What the real matcher reports, it mostly gets right, but it reports little.**
   - B's cells are 94–95 % right, and those from four or more references 97.5–98.9 %.
   - B covers 9–11 % of the surface, about a ninth of what the perfect matcher covers.
3. **The gap is texture first.** Of the cells the perfect matcher covers and B doesn't:
   - **73–74 %** lie where B has no anchor (not among the 15 % most textured pixels);
   - **15–18 %** have anchors but none marked reliable (the mark's caution);
   - **9–12 %** are errors.
4. **H triples B's reach, at a cost.** B + H covers 30–39 % of the perfect matcher's coverage, at 72–79 % right. Its cells from four or more references are 93–98 % right.
5. **The scene matters.** In the calibration room (R0, dry run), the same pipeline gets B 99.3–99.6 % right, and B + H covers 40–43 % of the perfect matcher's coverage at 86–87 % right. The Classroom's clutter costs B about 5 points of accuracy and B + H about 10 points.
6. **Agreement between nearby references is weaker evidence than it looks** (Code's reading). References 10 looks apart share 91 of their 101 looks. Against stage 8 (5 references, 29 looks apart), denser sampling raised B's coverage (7–8 → 9–11 %) and lowered its confirmed accuracy (98.7 / 97.7 → 97.4 / 96.7 %).

**Where the open experiments stand against this:**
- **Coverage is the method's main shortfall with the real matcher, and it is a matching problem, not a geometric one:** the perfect matcher covers 80–86 %.
- **The lever is texture:** the share of pixels that become anchors, and H's accuracy where it seeds.
- **Resolution bears on two things:** the far range (where even the perfect matcher thins out at 720) and the heading cone (stage 8). Neither is the main shortfall.

### Stage 10: demo D2, the perfect and the real matcher side by side along the Classroom tour (#23)

**The demo** (Luiz, 2026-11-20, (ii)).
- **The tour:** #9's L-tour from R3, the straight path's first 2 m and then the turn: 418 looks, 4.17 m.
- **Both matchers, as in the assessment:** references every 10 looks (32 in all), each released when its window is complete (0.5 m behind the current look), fused into 2 cm cells and judged against the truth.
- **The frame:** the current look, the curves of coverage and cells right, and the two 3-D maps side by side, with wrong cells in orange.
- **Provenance:** Code ran it at `666851e` on the workstation (CPU, 25 min). Record [`demo2.json`](runs/dm-issue-23/demo2.json) and end frames ([`last_match.png`](runs/dm-issue-23/last_match.png), [`last_error.png`](runs/dm-issue-23/last_error.png)) at `d7dc3fd`.
- **The dry run on R0** ([`demo2_r0.json`](runs/dm-issue-23/demo2_r0.json), [`last_match_r0.png`](runs/dm-issue-23/last_match_r0.png); Chat sandbox).
- **The videos** (`demo2_match.mp4`, `demo2_error.mp4`) stay on the workstation, as for #9. `.gitignore` now keeps any `.mp4` under `docs/runs/` out of the repo.

**The checks.** V2 (the tour is the planned curve), V3 (the map grown frame by frame ends at the batch fusion) and V4 (nothing is shown before its window is complete) pass. Every control fails, as it must.

| end of the tour | cells | cells right | coverage of the surface |
|---|---|---|---|
| Classroom, perfect matcher | 649,153 | 99.97 % | 88.9 % |
| Classroom, real matcher (B + H) | 1,008,509 | 73.6 % | 41.4 % |
| calibration room (R0), perfect | 571,845 | 99.98 % | 98.7 % |
| calibration room (R0), real | 901,548 | 88.0 % | 63.1 % |

**What it shows:**
- **Along the tour,** the perfect matcher's coverage rises to 65 % by the turn (2 m) and 89 % at the end. The real matcher's rises steadily to 21 % and 41 %, at a nearly constant 72–75 % right.
- **In the Classroom, the real map's wrong cells gather in bands across the room:** the rows of desks and chairs, where clutter, repeated structure and occlusion meet (Code's reading from the end frames). That is where the assessment located the gap.
- **Elsewhere,** the walls and the floor's open areas, the real map is mostly right.

### Stage 11: why the real matcher falls short, on the straight path alone (#26)

**The question** (Luiz, 2026-11-21, in Chat). If the motion is a straight line, the only differences between foveal-motion and deep-motion should be the sensor and the coordinates. What is the real cause of the gap that stage 9 and D2 showed? This stage looks only at the straight path.

**Decision (Luiz, 2026-11-21, in Chat; recorded on #26).** He accepted the plan on #26, C2 as amended there, C3, and the two re-renders, with batch work of up to about 1 h on the workstation.
- **The ablation:** on R3's `straight_long`, at its 12 references, through stage 9's fusion and metric:
  - B and N (M4's matcher on exact traces), at 128 and 1024 spp;
  - the frozen M4 on the Foveated `classroom_dolly`, at 1024 spp (#11's run) and 128 spp.
- **The same line:** R3's `straight_long` lies on M4's `classroom_dolly`, at x = 0.897, 1.6 m high, facing +Y. Its references sit within 2 cm of M4's dolly frames 28–39 (computed in Chat from the two specs).
- **C0:** the rerun reproduces stage 9's straight-path numbers.
- **C1:** N passes M4's fixture gates on the panorama.
- **C2:** between 18° and 44°, at 1024 spp, N is no worse than M4: cells right ≥ M4's − 3 points, coverage ≥ M4's ÷ 1.25.
  - Its control: B1024 in place of N must fail.
  - It is one-sided because the panorama's pixels are as fine as M4's or finer in that band.
- **C3:** at 1024 spp on the full field, N covers at least twice B's coverage, at cells right at most 2 points below B's.
  - Its control: N with the mirrored path's poses must fall below 50 % right.
- **The variant with a one-pixel patch** has no ZNCC, so it is redefined as N with B's per-look cost.

**Results** (#26; stage 11 at `dade15d`, 11b at `0b9d4f2`, 11c at `b19b525`; Classroom numbers measured by Code on the workstation; records in `docs/runs/dm-issue-26/`).
- **C0–C3 pass, and every control fails as it must.**
  - C0: stage 9 is reproduced exactly.
  - C1: N passes M4's fixture gates on the panorama (Chat sandbox).
  - C2: between 18° and 44°, N covers 33.8 % against M4's 35.5 %, at 99.25 % right against 98.53 %.
  - C3: N covers 21.6 % of the full field against B's 10.1 %.
- **The coordinates are not the cause.** With the same matcher at the same noise, the panorama does what the Foveated sensor does outside the fovea. Inside 18°, the fovea's finer pixels win: 75.7 % against 50.4 %.
- **The impression that M4 works and deep-motion does not rested on three confounds:**
  - **B was a much weaker matcher.** One pixel, no photometric model, and an anchor rule that picks depth edges.
  - **Deep-motion's real matcher was judged at 128 spp, M4 always at 1024.** At 128 spp M4 itself halves, from 41.9 % to 22.7 %, and fails its own gate.
  - **The perfect matcher ignores the image.** M4 was never measured against it.
- **The noise floor.** Even at 1024 spp, half of the surface's pixels have a gradient SNR under 1.65, though the texture is there (median 0.081).
  - Below SNR 1, NCC < 0.8 rejects 72–92 % of N's anchors at every range.
  - Much of the perfect matcher's 80 % is coverage no photometric matcher can reach from these renders.
- **M4's depth-edge tolerance does not carry over.** 0.5 px of the longest step's displacement is about five times stricter in depth to the side than in M4's cone (estimated).
  - At 10 % of ζ (stage 9's edge ratio), N covers 29.6 % of the full field at 95.16 % right, 2.9 times B1024's coverage at higher precision.
  - In 18–44° it covers 41.7 % at 98.22 % right, against M4's 35.5 % at 98.53 %.
  - Near the heading 10 % is the stricter tolerance: 40.6 % in 1–18° at 99.92 % right.
- **To the side, at the same SNR, near surfaces fail NCC most.** At SNR 3–10, NCC rejects 44 % in 60–120° against 13 % in 15–60°, and 41 % at 1–2 m against 18 % at ≥ 3 m.
  - This points to the change of appearance over the window, a viewpoint sweep of about 31° at 1.8 m, which N's patch model (shift, slope along the trace, gain and offset) does not capture.
  - In the Classroom, range and sector are confounded.
  - At high SNR to the side every matcher is only 75–88 % right. Code reads these as likely occlusion boundaries; that is not measured.

### Stage 14: N on curved paths (#34)

**The method** (accepted by Luiz, 2026-11-21).
- **Off the reference's line,** N's coarse search takes one pencil per frame, about its baseline from the reference.
  Both images are sampled on it by world direction, so the motion is a pure translation and N's row-shift law holds
  per frame.
- **Pixels per unit ζ** are taken per anchor, from the baselines.
- **Unchanged:** the fine fit, the patch, every threshold, and the line's path.

**Results** (Classroom numbers measured by Code on the workstation; records in `docs/runs/dm-issue-34/`).
- **G1 passes** (Chat sandbox). M4's fixtures, rendered along a 1.0 m arc, pass M4's gates on the per-frame path:
  front 96.6 % accepted at a median of 0.033 px. All three controls fail.
- **G2 passes.** On R3's turn at 1024 spp, all 12 references on the arc, N covers 26.61 % at 98.24 % right, against
  B1024's 13.12 % at 94.07 %. That beats N on the straight path (21.63 % at 97.23 %). The control fails.
- **C0 passes:** stage 9's turn numbers are reproduced exactly.
- **G0 fails on its ζ bound alone.**
  - Decisions (2,345,468 of 2,345,469), cells right and coverage pass.
  - Three anchors' ζ differ by up to 2.2e-8 relative, against the declared 1e-9.
  - **The cause, measured (Chat sandbox):** for frames behind the reference, the per-frame grid is N's grid mirrored,
    equal up to the last bits.
  - **The cause, inferred:** the float32 coarse sums round differently, and the fixed 8-iteration fit keeps a trace of
    the different start.
  - **Chat's mistake:** the bound was set from one bit-identical CPU test.
- **The turn's render** at 1024 spp took 10 min 38 s.
- **A one-off crash:** signal 11 in the NVIDIA driver, not reproduced.

### Demo D5: D2 redone on the L-tour, the perfect matcher beside the coverage map (#35)

**The run** (measured by Code on the workstation, at `d360177`; record `docs/runs/dm-issue-35/demo5.json`).
- **The tour:** D2's, 418 looks with 32 references.
- **The perfect matcher:** D2's, end map reproduced exactly (V0).
- **The map:** P-D8's coverage map, with N's line path at the 14 references on one line and its per-frame path at the
  18 whose windows leave it.
- **The checks:** V0, V2, V3, V4, C and P1 pass, and every control fails.
- **The time:** 26 min.

**The validation, declared before data: yes.** Where N's windows leave the line (data P-D8 was not chosen on), the map
is 97.76 % right on 272,609 cells, against 97.60 % on the 328,313 cells from windows on one line.

**The whole map:** 600,922 cells, 97.67 % right, 38.1 % coverage (the perfect matcher 88.9 %).
- **By sector:** about 99 % right in 15–60°, 96.2–96.7 % at the sides (60–165°), where #26 located N's weakness.

**The files:** the RGB match video, the error video and three PLY files stay on the workstation (`runs/demo5-classroom/`).

### Stage 15 (MF1): Möbius Flow's detector and initializer on R3 (#38)

**The method** (`deep/mflow.py`): the change between the looks at ±1 and ±2 cm after exact derotation, two Gauss–Newton
steps at the exact projection for the current ρ̂, and σ̂ from the measured noise plus a 1.5 % model term. The amendments
were made after the dry run and before any Classroom data (P-D12).

**Chat sandbox** (records in `docs/runs/dm-issue-38/`):
- MF0's identities F1–F5 and the unit tests U1–U3 pass, each with a control that fails.
- U4 fails at a 16× stress noise level (+2.5 %) and passes at the run's levels.
- The dry run on the synthetic rooms gave 27–31 % of the ray set as features, the seeds' median error at 1.4–1.5 %,
  and 93–95 % calibrated; it missed D1 in the cones near the heading and behind.

**The Classroom** (measured, Code, workstation, at `b1ad874`; record `stage15.json` at `e2c9420`; 8.5 min):

| | straight | turn |
|---|---|---|
| features (share of the ray set) | 901,596 (38.4 %) | 959,941 (40.8 %) |
| D1: calibrated (bar 90 %) | **78.5 %, fails** | **85.0 %, fails** |
| beyond 4 px of any depth edge (diagnostic, truth) | 91.5 % | 91.8 % |
| seeds' median \|error\|, within ±10 % | 8.9 %, 61.7 % | 7.8 %, 64.5 % |
| N's accepted anchors MF1 detects (N right on them / on the rest) | 74.1 % (98.4 / 96.4 %) | 74.8 % (99.2 / 98.1 %) |
| MF1's features beyond N's (seeds right) | 678,152 (60.2 %) | 768,659 (62.2 %) |

Every control fails as it must.

**Reading (Chat, on #38):**
- **Where a window sees one parallax, MF1 is honest.** Beyond 4 px of a depth edge and outside the cones, 91.4–93.1 %
  of the features are calibrated by sector, and z has a robust sd of 0.92–1.03. The 1024- and 128-spp renders agree
  within their noise on 93–94 %.
- **The seeds' error is mostly noise, by design.** Detection admits σ̂ up to ρ̂/3; away from edges the error falls with
  ρ̂/σ̂ as predicted, from 15 % to 2 %.
- **The failure is foreground fattening.** The footprint of about ±6 px straddles occluding contours, and the far side
  reads the near ρ (+9.5 % at edges). In the Classroom, 40–56 % of the features lie within 4 px of a depth edge; the
  synthetic rooms had almost none, so the dry run could not show it.
- **The lamps** (+35 %) are probably the extreme case; the mechanism is not verified.
- **The heading cones** fail on their own (77.6–86.3 % away from edges).
- **Next:** MF1b (#39, P-D13).

### Stage 15b (MF1b): the edge zone and ψ 15–165°, validated on a fresh path (#39)

**The rules** (P-D13; declared on #39 before the fresh path had data; `mflow.SETTINGS_B`):
- MF1 as at #38, with S2's ray set narrowed to ψ 15–165°.
- **An edge zone from the flow's own estimates:** a jump is two detected features within 9×9 px whose bounds
  ρ̂ ∓ 2σ̂ differ by more than 1.10; features within 12 px of a jump are rejected.
- **The fresh path,** `turn90_right` from (−2.1, −0.6), was chosen by Code before any of its data and rendered at 1024
  and 128 spp: the left aisle, turning into the front-left, 0.34 m from the wall. R3 was development.

**Chat sandbox:** U5 passes; the dry run gave D1 95.2 % and 95.8 %, and E1 3.2 and 2.8.

**The Classroom** (measured, Code, workstation, at `bda9080`; record `stage15b.json` at `61a4a0b`):

| | **fresh (validation)** | R3 straight (development) | R3 turn (development) |
|---|---|---|---|
| D1b: calibrated (bar 90 %); 15–60 / 60–120 / 120–165° | **94.2 %**; 95.5 / 93.1 / 95.7 % | 95.0 %; 96.5 / 93.6 / 96.1 % | 95.0 %; 96.1 / 94.4 / 95.2 % |
| E1: miss rate removed / kept (control) | **16.3 / 5.8 % = 2.83** (0.98) | 5.04 (0.98) | 3.45 (1.01) |
| features kept (share of the ray set) | 284,640 (12.2 %) | 154,929 (6.8 %) | 183,960 (8.0 %) |
| removed by the zone (misses among them, of all misses) | 74.6 % (89.2 %) | 82.5 % (96.0 %) | 80.5 % (93.4 %) |
| seeds' median \|error\|, within ±10 % | 3.6 %, 84.1 % | 5.6 %, 74.6 % | 5.8 %, 72.7 % |

Every control fails as it must.

**Reported, not gated:**
- Under 90 % on the fresh path: ≥ 3 m (88.3 %) and gradient SNR ≥ 10 (89.8 %).
- The zone removes 95–99.6 % of the lamps' features; those kept are under 0.4 % of all kept.
- On R3, N's accepted anchors that MF1b keeps are 99.8 % right; MF1b's features beyond N's have seeds right ~70 %
  of the time.

**Reading (Chat, on #39):**
- **MF1's question is answered.** The instantaneous change, after exact derotation, gives features whose initial depths
  are honest, on data the rules never saw and on a line, a left turn and a right turn.
- **The price is coverage.** The zone keeps 13,000–24,000 seeds per reference: ample for a sparse reconstruction, but it
  throws away three good seeds in four, and nearly every edge. Winning them back is MF3's.
- **The seeds are starting points, not estimates.** Precision is the tracker's (MF2).

### Stage 16 (MF2): the causal tracker, validated on a fresh path (#41)

**The rules** (P-D15–P-D17 and P-D19, declared on #41 before the fresh path had MF2's data):
- **The tracker:** TRACK at `b13389e`.
- **σ̂'s model:** M2+Q as fitted on R3 (c 0.0598, a 0), inside the tracker.
- **The checks:**
  - T0a (oracle) and T1a (real): ≥ 90 % calibrated at 1.96 σ̂, overall and in each sector of ψ. Their σ̂-halved
    control must fall below that 90 % bar (P-D19).
  - T1b: S2's error gate on the confirmed model, references 0.5 m apart, ≥ 99.5 % of cells right.
- **The paths:** the fresh path (`turn90_right`) was judged; R3 was development.

**The Classroom** (measured, Code, workstation, at `69658b0`; record
[`stage16_all.json`](runs/dm-issue-41/stage16_all.json) at `0895f02`; 13 min 23 s wall):

| | **fresh (validation)** | R3 straight (development) | R3 turn (development) |
|---|---|---|---|
| T0a: calibrated; 15–60 / 60–120 / 120–165° | **95.0 %**; 91.5 / 95.1 / 96.6 % | 97.2 %; 97.1 / 97.2 / 97.2 % | 94.1 %; 95.2 / 93.1 / 95.2 % |
| T1a: calibrated; 15–60 / 60–120 / 120–165° | **94.2 %; 89.85 (FAIL)** / 94.5 / 96.1 % | 96.5 %; 96.8 / 96.1 / 96.8 % | 92.5 %; 93.8 / 91.3 / 94.1 % |
| σ̂ halved, T0 / T1 (control, < 90 %) | 81.7 / 80.0 % | 86.6 / 85.3 % | 77.3 / 75.0 % |
| T1b: cells at 0.5 m, right | **7,723, 99.88 %** | 6,328, 99.86 % | 5,963, 99.80 % |
| T1: tracked; median error seed → final | 259,486; 3.45 → 0.92 % | 139,636; 5.25 → 1.00 % | 165,315; 5.53 → 1.43 % |
| T1: reach 4 / 8 / 16 / 32 / 64 cm | 0.91 / 0.86 / 0.77 / 0.66 / 0.51 | 0.90 / 0.87 / 0.83 / 0.74 / 0.55 | 0.90 / 0.87 / 0.82 / 0.71 / 0.52 |

Every control fails as it must.

**Reported, not gated:**
- **At 0.5 m:**
  - the seeds' model is 93.9–96.3 % right;
  - the track-confirmed one is 99.89–99.98 %;
  - N has about 3.4 times T1's cells on R3, but fails the gate (99.19 % and 99.68 %).
- **T1 against T0:** T1 trails T0's reach by 5–7 points at 4 cm and 2–4 at 64 cm. It is the only tier that stops at
  the search interval's end.

**Reading (P-D20):**
- **MF2's main question is answered.** On a path its rules never saw, the real tracker builds a model that is 99.88 %
  right at 0.5 m, from MF1b's seeds at 3.45 % median error.
- **The limitation, stated:** σ̂'s calibration misses its bar in one sector, where the floor's gloss is seen ahead
  along the arc. This is attributed after the verdict and not confirmed by a direct test.
- **R3's paths sit on either side of one fitted σ̂:** the straight path is over-covered and the turn under-covered.

### MF3b (MF1c): the 6 px zone and own support, validated on `turn90_right` (#43)

**The rule** (P-D25, P-D26; `mflow.SETTINGS_C`): MF1b with its zone grown 6 px from the same jumps, and own support
≥ 0.04 (the share of a feature's gradient energy in its 9×9, at 0.7 px, that lies in its own 3×3). Features whose 9×9
holds a no-image pixel are refused. MF2 as merged.

**The Classroom** (measured, Code, workstation, at `c2a75f8`; record `docs/runs/dm-issue-43/stage16_all_C.json` at
`ee01cd0`; 22 min 42 s wall):

| | **`turn90_right` (validation)** | R3 straight (development) | R3 turn (development) |
|---|---|---|---|
| T1b: cells at 0.5 m, right | **15,143, 99.84 %** | 11,576, 99.79 % | 14,405, 99.82 % |
| sectors 15–60 / 60–120 / 120–165° | 99.89 / 99.89 / 99.72 % | in the record | in the record |
| MF1b (run 2): cells, right | 7,723, 99.88 % | 6,328, 99.86 % | 5,963, 99.80 % |
| the 6 px set alone | 20,046, 99.43 %, fails | 15,587, 99.45 %, fails | 19,373, 99.62 %, fails |
| random thinnings of it (20): passing; best share | **0; 99.61 %** | 0; 99.57 % | 8; 99.72 % |
| T1a: calibrated (reported) | 93.9 % (MF1b 94.2 %) | 94.3 % (96.5 %) | 92.1 % (92.5 %) |

The mirrored and moved-20 % controls fail everywhere, as they must. The R3 rows reproduce `own_support_r3.json` to the
last digit.

**Reading (P-D27):**
- **MF3b's question is answered.** On a path it never saw, a per-feature test lets the zone shrink from 12 to 6 px: the
  model holds twice MF1b's cells and stays 99.8 % right.
- **What it does not do:** range the edge band itself. The 6 px zone still removes it (MF3c, MF3d).
- **Its contribution shows in the share right everywhere,** and in the gate where the 6 px zone fails by more than
  thinning can make up.

### MF3: depth edges (#43), closed (P-D32)

**The result:** MF1c, above. On `turn90_right`, the model holds 1.96 times MF1b's cells at 99.84 % right, and it is
merged (#44).

**The finding:** within about 4 px of an occluding edge, windowed matching at this resolution mixes the two surfaces,
and no test, weighting or pairing tried on #43 unmixes them. The band is refused more precisely than before, not read.

| step | what it tested | outcome |
|---|---|---|
| MF3a, `edge_classes.py` | the zone's cost; where R3's misses lie | at sharp edges, ~6 % too near |
| P-D23, `voxel_memory.py` | free space from time-stamped rays | removes 0–160 cells, mostly right ones |
| sandbox rooms, `window_screen.py` | window weights, splits, centroid, own support | own support helps most |
| P-D25–P-D27, MF1c | the 6 px zone and own support | **validated: twice MF1b's cells** |
| P-D28, `side_screen.py` | the edge's side at pixel scale | does not split the band |
| P-D29, `mf3c_r3.py` | own support with a 2 px zone (C2) | fails S2's gate on R3 |
| P-D30, `mf3d_r3.py` | where T1's jumps put the edges | 65–80 % within 4 px; recall 84–86 % |
| P-D31, `mf3d_pairs.py` | each edge's two ranges from its jump pair | 17–24 % ranged right |
