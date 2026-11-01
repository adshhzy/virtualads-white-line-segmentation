# Prospective observer-worker comparison

Declared before either three-worker common-view run is available.

- No runtime, benchmark driver, generator, DLL or global runtime setting changes during measurements.
- Primary: 1080p zoom_cut_occlusion, seed 20261030, 18 width warmup frames, 600 live frames per view, original input ids/timestamps retained. Two workers run one/two; then three workers run two/one. Both serial and four-caller synchronous latency are collected per four-input batch. Three workers reference the complete two-worker records.
- Fixed reverse-order verification: same configuration and generator settings but 240 live frames per view. Three workers run one/two first; then two workers run two/one referencing those 240-frame records. This is a separate paired short run covering the full normalized trajectory including zoom, cut and occlusion. Do not pool its timings or replace the primary 600-frame records. The shorter trajectory is not the same per-frame input set as the 600-frame primary.
- Every frame is retained; no slow-frame exclusion or adaptive repeated testing. Publish both paired runs regardless of their outcome. No parallel tests, compilation or other benchmark during timing.
- Compare mean/P95/P99/max, >=10ms count, source-order slow runs, serial vs simultaneous callers, actual per-parent work, effective route and worker assignment, source and binary hashes, and complete output identity.
- Recommendation must account for common one/two views, earlier three-parent data, tail behavior, and additional resident/startup resources. Do not infer a precise overall mixture without deployment view frequencies. A small mixed latency change will be described as variable rather than as proved speedup or regression. No hard <10ms guarantee from P95 alone.
