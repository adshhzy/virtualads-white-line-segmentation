"""Verify performance-only changes preserve saved visibility results exactly.

All per-frame semantic JSON fields are compared; timing fields and artifact path
strings are excluded. Explicitly permitted diagnostic sampling-domain changes
are separately reported. Every saved pixel array is compared without tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


PERMITTED_DIAGNOSTIC_CHANGES = {
    "weak_contrast_threshold_p50", "weak_contrast_threshold_p95", "effective_threshold_p50",
    "threshold_statistics_domain", "structure_sampled_pixels",
}
DOMAIN_DEPENDENT_STATISTICS = {
    "weak_contrast_threshold_p50", "weak_contrast_threshold_p95", "effective_threshold_p50",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _semantic(row):
    return {key: value for key, value in row.items()
            if key not in ("latency_ms", "timings_ms", "paths") and not key.startswith("stage_")}


def _pixels(path):
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    array = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ValueError(f"Undecodable image {path}")
    return array


def compare_runs(before, after):
    before, after = Path(before).resolve(), Path(after).resolve()
    left_report, right_report = _read(before / "report.json"), _read(after / "report.json")
    if left_report["settings"] != right_report["settings"]:
        raise ValueError("Settings differ; use the same frame counts, suites, seed and confidence options")
    if set(left_report["runs"]) != set(right_report["runs"]):
        raise ValueError("Run sets differ")
    differences, diagnostics_changes, checked_records, checked_arrays = [], [], 0, 0
    arrays_exact, required_semantics_exact = True, True
    fields, array_keys = set(), set()
    for run_name, run in left_report["runs"].items():
        right_run = right_report["runs"][run_name]
        if set(run["methods"]) != set(right_run["methods"]):
            raise ValueError("Method sets differ")
        for method, metadata in run["methods"].items():
            left = _rows(before / metadata["frames_jsonl"])
            right = _rows(after / right_run["methods"][method]["frames_jsonl"])
            if len(left) != len(right):
                raise ValueError(f"Frame counts differ for {run_name}/{method}")
            for old, new in zip(left, right):
                checked_records += 1
                label = f"{run_name}/{method}/{old['frame_id']}"
                a, b = _semantic(old), _semantic(new)
                fields.update(a)
                if a.keys() != b.keys():
                    required_semantics_exact = False
                    differences.append({"frame": label, "field": "semantic_field_names",
                                        "before": sorted(a), "after": sorted(b)})
                for key in a.keys() | b.keys():
                    if key == "visibility_diagnostics":
                        old_diag, new_diag = a.get(key, {}), b.get(key, {})
                        for diagnostic in old_diag.keys() | new_diag.keys():
                            if old_diag.get(diagnostic) == new_diag.get(diagnostic) and (diagnostic in old_diag) == (diagnostic in new_diag):
                                continue
                            change = {"frame": label, "field": diagnostic,
                                      "before": old_diag.get(diagnostic), "after": new_diag.get(diagnostic)}
                            permitted = diagnostic in PERMITTED_DIAGNOSTIC_CHANGES
                            if diagnostic in DOMAIN_DEPENDENT_STATISTICS and not new_diag.get("threshold_statistics_domain"):
                                permitted = False
                                change["reason"] = "Changed statistics require an explicit threshold_statistics_domain"
                            change["permitted"] = permitted
                            diagnostics_changes.append(change)
                            if not permitted:
                                required_semantics_exact = False
                                differences.append({**change, "field": "visibility_diagnostics." + diagnostic})
                        continue
                    if a.get(key) != b.get(key):
                        required_semantics_exact = False
                        differences.append({"frame": label, "field": key, "before": a.get(key), "after": b.get(key)})
                if set(old["paths"]) != set(new["paths"]):
                    arrays_exact = False
                    differences.append({"frame": label, "field": "artifact_keys"})
                    continue
                for key in old["paths"]:
                    array_keys.add(key)
                    aa, bb = _pixels(before / old["paths"][key]), _pixels(after / new["paths"][key])
                    checked_arrays += 1
                    if aa.shape != bb.shape or aa.dtype != bb.dtype:
                        arrays_exact = False
                        differences.append({"frame": label, "field": key, "error": "shape/dtype mismatch"})
                    elif not np.array_equal(aa, bb):
                        arrays_exact = False
                        delta = np.abs(aa.astype(np.float64) - bb.astype(np.float64))
                        differences.append({"frame": label, "field": key,
                                            "changed_values": int(np.count_nonzero(aa != bb)),
                                            "max_absolute_delta": float(np.max(delta))})
    return {"before": str(before), "after": str(after),
            "comparison_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "before_report_sha256": hashlib.sha256((before / "report.json").read_bytes()).hexdigest(),
            "after_report_sha256": hashlib.sha256((after / "report.json").read_bytes()).hexdigest(),
            "semantic_fields": sorted(fields), "array_fields": sorted(array_keys),
            "excluded_fields": ["latency_ms", "timings_ms", "stage_*", "paths (arrays compared separately)"],
            "records_compared": checked_records, "arrays_compared": checked_arrays,
            "permitted_diagnostic_change_fields": sorted(PERMITTED_DIAGNOSTIC_CHANGES),
            "arrays_exact": arrays_exact, "required_semantics_exact": required_semantics_exact,
            "output_equivalent": arrays_exact and required_semantics_exact,
            "all_exactly_equal": not differences and not diagnostics_changes,
            "diagnostics_changes": diagnostics_changes, "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare_runs(args.before, args.after)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("differences", "diagnostics_changes")}, ensure_ascii=False))
    return 0 if result["output_equivalent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
