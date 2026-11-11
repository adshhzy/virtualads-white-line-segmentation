"""Correct motion-reference wording without rerunning or altering measurements.

Requires pre-edit execution reports/audits and the exact evaluator source
snapshot. This script deliberately refuses to reconstruct those originals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.evaluate_protection import motion_provenance
from scripts.audits.audit_protection_artifacts import _numeric_hash


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def correct(root):
    root = Path(root).resolve()
    captured = root / "execution_sources/white_line/evaluate_protection.py"
    captured_digest = _sha(captured)
    reporting_sources = {relative: _sha(PROJECT_ROOT / relative) for relative in (
        "experiments/evaluation/evaluate_protection.py", "scripts/audits/audit_protection_artifacts.py",
        "scripts/release/correct_protection_report_provenance.py")}
    provenance_by_dataset = {}
    corrected = []
    for original_path in sorted(root.glob("*/report.execution.json")):
        output = original_path.parent
        original = json.loads(original_path.read_text(encoding="utf-8"))
        if original["source_sha256"]["white_line/evaluate_protection.py"] != captured_digest:
            raise ValueError("Snapshot is not the evaluator that produced this report")
        original_audit = output / "artifact_checks.execution.json"
        audit = json.loads(original_audit.read_text(encoding="utf-8"))
        if audit["status"] != "passed" or audit["report_sha256"] != _sha(original_path):
            raise ValueError("Original execution report lacks a matching passed full audit")
        report = dict(original)
        report["notes"] = [
            "Temporal values use the supplied motion reference and common ad support; see motion_provenance for whether it is independent of projected priors. Source changes, occlusion, calibration errors and resampling contribute to composite changes."
            if "Temporal values use supplied independent motion" in text else text
            for text in original["notes"]]
        report["motion_provenance"] = motion_provenance(original["frames"])
        report["reporting_source_hash"] = reporting_sources
        report["execution_source_snapshots"] = {
            "white_line/evaluate_protection.py": {"path": "../execution_sources/white_line/evaluate_protection.py", "sha256": captured_digest}}
        report["reporting_correction"] = {
            "kind": "motion_provenance_metadata_only", "measurements_rerun": False,
            "description": "The original generic note incorrectly called every alignment motion independent. TS uses adjacent transforms from the same supplied calibration H; generated sequences use known independent scene transforms. Only explanatory metadata changed.",
            "execution_report_path": original_path.name, "execution_report_sha256": _sha(original_path),
            "execution_audit_path": original_audit.name, "execution_audit_sha256": _sha(original_audit),
            "numeric_payload_sha256": _numeric_hash(original)}
        if _numeric_hash(report) != _numeric_hash(original):
            raise ValueError("Reporting correction must not change measurements")
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8", newline="\n")
        provenance_by_dataset[output.name] = report["motion_provenance"]
        corrected.append({"dataset": output.name, "motion_provenance": report["motion_provenance"],
                          "execution_report_sha256": _sha(original_path), "numeric_payload_sha256": _numeric_hash(original)})
    analysis_path = root / "analysis_summary.json"
    if analysis_path.is_file():
        captured_analysis = root / "analysis_summary.execution.json"
        if not captured_analysis.exists():
            captured_analysis.write_bytes(analysis_path.read_bytes())
        analysis = json.loads(captured_analysis.read_text(encoding="utf-8"))
        for row in analysis:
            row["motion_provenance"] = provenance_by_dataset[row["dataset"]]
            row["reporting_correction"] = {"kind": "motion_provenance_metadata_only", "numerical_values_changed": False}
        analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    result = {"kind": "motion_provenance_metadata_only", "measurements_rerun": False,
              "execution_evaluator_sha256": captured_digest, "reporting_source_hash": reporting_sources,
              "datasets": corrected}
    (root / "reporting_correction.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = correct(args.output)
    print(json.dumps({"datasets": len(result["datasets"]), "measurements_rerun": False,
                      "execution_evaluator_sha256": result["execution_evaluator_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
