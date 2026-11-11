# Strict finite-band comparison plan

Baseline: annotated tag `protection-band-baseline-d39e108`, commit
`d39e10858e37df02f54b87bb5522c8ab3cd74e71`. Its source-only snapshot is
verified against `baseline/snapshot_manifest.json`; the separately preserved
native DLL/manifest hashes are in `baseline/native_files.json`. No baseline
source or native bytes are rewritten.

Candidate: default strict finite support; zero outside side/end margins and
outside feather; hard alpha inside the nominal corrected band. Optional
0.5px inward AA is a separate ablation, not the default. Independent correction
is stateless, confidence-weighted and smoothly bounded by the smaller of 2px,
one visible target width and the existing search bound. Widths are never fitted
back into the output. Disabling that new correction bound is another ablation.

No colour/brightness threshold is added to the final alpha. The existing LSD
evidence checks remain observations only. Foreground protection remains an
independent compositor input. The strict raster extends the native C source;
old/new libraries use the same compiler and strict floating-point flags, but
have distinct verified source and DLL hashes. Results include that build change.

## Quality replay (before formal execution)

- 7 original ROI photos, each once; 7 generated motion sequences, 60 frames
  each; 3 independently labelled synthetic sequences, 60 frames each at 1080p.
- Baseline, current hard band, 0.5px inward-AA ablation and unbounded-correction
  ablation use identical externally supplied projected endpoints/widths.
- Independent mode, up to 4 synchronous caller threads; method order rotates
  between batches. All calls, failures and transitions must be retained.
- Projection, input generation, composite/scoring, rendering, video and I/O are
  outside segmentation call timers. This is a quality replay, not the dedicated
  frame-lane latency benchmark below.
- Photos have no semantic paint/grass GT: use geometric outside-support/prior
  proxies and visual review. Synthetic GT separately measures paint intrusion,
  background protection, missing-paint grass slots and geometric errors.
- Temporal metrics use the supplied generated motion, with alpha L1/union,
  effective ad change, image residual change and geometry residual changes.
- Save original/composites/alphas/detail crops and continuous review videos.
  These derived photo and synthetic sequences are not real live-match evidence.

## Dedicated runtime primary and reverse repeat

Use the existing `benchmark_independent_latency.py` from each immutable/current
tree. Its driver and generator are unchanged between the two source trees.
1080p `zoom_cut_occlusion`, seed 20261030, 18 width warmup frames, native backend,
3 observer processes, 4 frame lanes, auto granularity, tile group 2, minimal
diagnostics, metadata-only preallocation, 4 external callers. Camera estimation,
generation, startup, compositing and I/O are excluded; all module copies, IPC,
computation, return work and resource waits are included.

Primary: 600 frames per view, run baseline one/two then candidate two/one.
One reverse repeat is fixed now, before inspecting primary timing results:
240 frames per view, candidate one/two then baseline two/one. Only compare paired
inputs within each round; the shorter normalized trajectory is not a subset of
the primary. Never pool the rounds or replace slower primary results.

Record mean/P95/P99/max, >=10ms counts/runs, full per-frame records, same-input
hashes and observer work counters. Each version must be exact between its own
serial and concurrent calls; output equality between different policies is not
expected. Runtime benchmarks use supplied camera calibration and include module
projection/ROI preparation; quality replay uses direct pixel priors. Neither
includes camera estimation or production GPU ad composition. Run timing jobs
serially, after tests; no source edits/builds or other performance runs in parallel.

## Quality-informed revision, before any dedicated latency job

The first quality replay (`comparison/`, source checkpoint `35d0c8b`) retained
the initial 2px/one-width tanh shrinkage. It exposed calibration under-correction:
even accurate high-confidence observations were biased back towards a jittery
prior. All its 607 inputs and four-method results remain unchanged.

The revised default is 4px/two visible target widths. Corrections below 75% of
that limit are not geometrically shrunk; the last 25% uses a continuous tanh
tail asymptoting to the same strict limit. Confidence weighting is unchanged.
The same 607 quality inputs are repeated in `comparison_v2/`, keeping hard
geometry, inward-AA and old-unbounded ablations. The fixed primary/reverse
runtime order and frame counts above remain unchanged; no dedicated runtime
results have been inspected or collected before this revision.
