#!/usr/bin/env python3
"""Package only complete, scientifically reviewed and visually checked results.

This generator does not run inference, alter prior evidence, publish externally,
or manufacture review receipts. The default output is a new delivery directory.
Use --validate-only for the same completion checks without writing any files.

Receipt path conventions:
* analysis/figure/manuscript/build input hashes: relative to the bundle root;
* scientific_review.reviewed_files: relative to this study directory;
* visual_qa.files[].path: relative to the bundle root;
* package_portability_review.current_source_sha256: relative to the bundle root.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
MANUSCRIPT = HERE / "manuscript"
ARCHIVE_ROOT = "onn_precision_revision_2026-11-29"
ARCHIVE_NAME = "onn_precision_complete_revision_2026-11-29.zip"
PRIOR = Path("measured_noise_prior/extracted/torchonn_analog_noise_revision_20261129")
EXCLUDED_DIRS = {
    "__pycache__", "pilot", "pilot_native", "report_preview", "report_qa",
    "manuscript_qa", "runner_fixture", "validation_cache", "validation_cli",
    "texmf-var", "qa", "rendered", "build", "rerun_results", "rerun_analysis",
    "regenerated_manuscript",
    "performance_probe",
}
BUILD_SUFFIXES = {
    ".so", ".pyc", ".o", ".aux", ".blg", ".out", ".fmt", ".base",
    ".fdb_latexmk", ".fls", ".synctex",
}
ANALYSIS_COUNTS = {
    "total_resnet_conditions": 128, "newly_executed_conditions": 112,
    "reused_clean_conditions": 16, "new_mit_ntt_conditions": 96,
    "new_clean_conditions": 16, "resnet_summary_rows": 64,
    "resnet_paired_gain_rows": 48, "combined_primary_summary_rows": 224,
    "combined_primary_paired_gain_rows": 168, "test_images_per_condition": 10000,
}
ANALYSIS_FLAGS = (
    "all_conditions_complete", "all_full_test_predictions_verified",
    "all_fixed_gain_draws_reconstructed", "original_calibration_reused",
    "negative_outcomes_retained", "gain_shapes_checked_against_archived_model_geometry",
    "official_test_batch_identity_verified", "compiled_manifest_and_cache_hashes_verified",
    "all_result_model_path_phase_weight_identities_verified",
)
FIGURE_OUTPUTS = {
    "fig/sensitivity/fixed_adc_direct_sensitivity.pdf",
    "fig/sensitivity/fixed_adc_direct_sensitivity.png",
    "fig/sensitivity/fig2_direct_accuracy_points.csv",
    "fig/recovery/fixed_adc_five_app_recovery.pdf",
    "fig/recovery/fixed_adc_five_app_recovery.png",
    "fig/recovery/fig3_recovery_points.csv",
    "fig/recovery/fixed_adc_q3_stress_recovery.pdf",
    "fig/recovery/fixed_adc_q3_stress_recovery.png",
    "fig/recovery/appendix_q3_recovery_points.csv",
    "tables/fixed_adc_noise_table.tex", "tables/fixed_adc_noise_table.csv",
    "combined_figure_fragments.tex", "figure_numeric_summary.json",
}
PRODUCTS = {
    "main_revised.pdf": "manuscript/main.pdf",
    "main_revised.tex": "manuscript/main.tex",
    "reviewer_response.txt": "manuscript/reviewer_response.txt",
    "summary_ja.txt": "manuscript/summary_ja.txt",
    "combined_empirical_results.csv": "analysis/combined_primary_summary.csv",
    "combined_primary_paired_gains.csv": "analysis/combined_primary_paired_gains.csv",
    "resnet_results.csv": "analysis/resnet_raw_results.csv",
    "Fig2_empirical_sensitivity.pdf": "manuscript/fig/sensitivity/fixed_adc_direct_sensitivity.pdf",
    "Fig2_direct_accuracy_points.csv": "manuscript/fig/sensitivity/fig2_direct_accuracy_points.csv",
    "Fig3_empirical_recovery.pdf": "manuscript/fig/recovery/fixed_adc_five_app_recovery.pdf",
    "Fig3_recovery_points.csv": "manuscript/fig/recovery/fig3_recovery_points.csv",
    "Appendix_q3_recovery.pdf": "manuscript/fig/recovery/fixed_adc_q3_stress_recovery.pdf",
    "Appendix_q3_recovery_points.csv": "manuscript/fig/recovery/appendix_q3_recovery_points.csv",
    "TableII_accuracy.pdf": "exports/TableII_accuracy.pdf",
    "TableII_accuracy.csv": "manuscript/tables/fixed_adc_noise_table.csv",
}
CRITICAL_SCIENTIFIC_FILES = {
    "protocol.json", "analyze_results.py", "build_figures.py", "update_manuscript.py",
    "analysis/analysis_manifest.json", "analysis/resnet_raw_results.csv",
    "analysis/combined_primary_summary.csv", "analysis/combined_primary_paired_gains.csv",
    "manuscript/main.tex", "manuscript/generation_provenance.json",
    "manuscript/combined_figure_manifest.json", "manuscript/figure_numeric_summary.json",
    "manuscript/tables/fixed_adc_noise_table.csv", "exports/TableII_accuracy.pdf",
    "independent_source_review.json", "analyzer_hardening_review.json",
}
PORTABLE_SOURCES = {
    "resnet_mit_ntt_revision/package_revision.py",
    "resnet_mit_ntt_revision/compile_manuscript.py",
    "resnet_mit_ntt_revision/build_figures.py",
    "resnet_mit_ntt_revision/update_manuscript.py",
    "resnet_mit_ntt_revision/analyze_results.py",
    "resnet_mit_ntt_revision/run_sweep.py",
    "resnet_mit_ntt_revision/watch_completion.py",
    "resnet_mit_ntt_revision/export_table.py",
    "resnet_mit_ntt_revision/build_review_versions.py",
    "resnet_mit_ntt_revision/scheduling/stage_condition.py",
    "compile_integrated_revision.py",
    "inhouse_resnet_revision/prepare_data.py",
}


class IncompleteError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise IncompleteError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def relative_file(base, name):
    require(isinstance(name, str) and name and "\\" not in name,
            f"Expected a portable relative POSIX path: {name!r}")
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts,
            f"Path must remain within its evidence root: {name}")
    path = base / relative
    require(path.resolve().is_relative_to(base.resolve()) and not path.is_symlink(),
            f"Evidence path escapes its root: {name}")
    require(path.is_file(), f"Required evidence file is missing: {path}")
    return path


def verify_hash(path, expected, required):
    require(isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
            f"Missing SHA256 for {path}")
    require(digest(path) == expected, f"Stale or changed evidence: {path}")
    resolved = path.resolve()
    require(resolved.is_relative_to(BUNDLE.resolve()), f"Evidence outside bundle: {path}")
    name = resolved.relative_to(BUNDLE.resolve()).as_posix()
    require(name not in required or required[name] == expected, f"Conflicting input identity: {name}")
    required[name] = expected
    return expected


def pin_json(path, required):
    verify_hash(path, digest(path), required)
    return read_json(path)


def verify_map(mapping, base, required, label, minimum=1):
    require(isinstance(mapping, dict) and len(mapping) >= minimum, f"Missing {label} hash map")
    for name, expected in mapping.items():
        verify_hash(relative_file(base, name), expected, required)


def verify_outputs(receipt, base, required, expected_names, label):
    items = receipt.get("outputs")
    require(isinstance(items, list) and items, f"Missing {label} output list")
    names = [item.get("path") for item in items]
    require(all(isinstance(name, str) for name in names) and len(names) == len(set(names)),
            f"Invalid or duplicated {label} output paths")
    require(set(expected_names).issubset(names), f"Incomplete {label} output list")
    for item in items:
        path = relative_file(base, item["path"])
        verify_hash(path, item.get("sha256"), required)
        require(item.get("bytes") == path.stat().st_size, f"Stale output byte count: {path}")


def count_rows(path, expected):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames, f"Empty CSV: {path}")
        actual = sum(1 for _ in reader)
    require(actual == expected, f"Expected {expected} CSV rows, found {actual}: {path}")


def review_versions_present():
    folder = HERE / "review_versions"
    return folder.is_dir() and any((folder / name).exists() for name in (
        "provenance.json", "main_clean.tex", "main_clean.pdf", "main_marked.tex",
        "main_marked.pdf", "manuscript_changes.tex"))


def delivery_products():
    products = dict(PRODUCTS)
    if review_versions_present():
        products.update({
            "main_revised.pdf": "review_versions/main_clean.pdf",
            "main_revised.tex": "review_versions/main_clean.tex",
            "main_marked.pdf": "review_versions/main_marked.pdf",
            "main_marked.tex": "review_versions/main_marked.tex",
            "manuscript_changes.tex": "review_versions/manuscript_changes.tex",
            "reviewer_response_draft.pdf": "review_versions/reviewer_response_draft.pdf",
            "reviewer_response_draft.tex": "review_versions/reviewer_response_draft.tex",
        })
    return products


def verify_review_versions(required):
    if not review_versions_present():
        return set()
    folder = HERE / "review_versions"
    receipt = pin_json(folder / "provenance.json", required)
    require(receipt.get("status") == "complete" and receipt.get("accepted_content_equivalence_passed") is True,
            "Clean/marked manuscript derivation is incomplete or has not passed accepted-content equivalence")
    verify_hash(MANUSCRIPT / "main.tex", receipt.get("canonical_source_sha256"), required)
    verify_hash(HERE / "build_review_versions.py", receipt.get("generator_sha256"), required)
    verify_hash(MANUSCRIPT / "generation_provenance.json",
                receipt.get("canonical_generation_provenance_sha256"), required)
    verify_hash(HERE / "build_receipt.json", receipt.get("canonical_build_receipt_sha256"), required)
    verify_hash(MANUSCRIPT / "reviewer_response.txt", receipt.get("reviewer_response_source_sha256"), required)
    verify_hash(relative_file(BUNDLE, receipt.get("baseline")), receipt.get("baseline_sha256"), required)
    verify_outputs(receipt, folder, required,
                   {"main_clean.tex", "main_clean.pdf", "main_marked.tex", "main_marked.pdf",
                    "manuscript_changes.tex", "reviewer_response_draft.tex", "reviewer_response_draft.pdf"},
                   "clean/marked manuscript and reviewer-response derivation")
    verify_map(receipt.get("dependencies"), folder, required, "clean/marked portable TeX dependency")
    for name, expected in receipt["dependencies"].items():
        verify_hash(relative_file(MANUSCRIPT, name), expected, required)
    builds = receipt.get("builds", [])
    require({build.get("name") for build in builds} == {"main_clean", "main_marked", "reviewer_response_draft"}
            and len(builds) == 3, "Clean/marked manuscript and reviewer-response builds are required")
    for build in builds:
        commands = build.get("commands", [])
        expected_stages = (["pass1", "pass2", "pass3"] if build["name"] == "reviewer_response_draft"
                           else ["pass1", "bibtex", "pass2", "pass3"])
        require([c.get("stage") for c in commands] == expected_stages
                and all(c.get("exit_code") == 0 for c in commands),
                "A clean/marked manuscript or reviewer-response build is incomplete")
    if receipt.get("input_sha256"):
        verify_map(receipt["input_sha256"], BUNDLE, required, "clean/marked manuscript input")
    return {"review_versions/provenance.json", "review_versions/main_clean.tex",
            "review_versions/main_marked.tex", "review_versions/manuscript_changes.tex",
            "review_versions/reviewer_response_draft.tex", "manuscript/reviewer_response.txt"}


def validate_completion():
    """Return the complete immutable dependency set, or fail before any write."""
    required = {}
    analysis_path = HERE / "analysis/analysis_manifest.json"
    analysis = pin_json(analysis_path, required)
    require(analysis.get("status") == "passed", "The final full-test analysis has not passed")
    for key, value in ANALYSIS_COUNTS.items():
        require(analysis.get(key) == value, f"Wrong or incomplete analysis count: {key}")
    for key in ANALYSIS_FLAGS:
        require(analysis.get(key) is True, f"Required analysis gate did not pass: {key}")
    verify_hash(HERE / "protocol.json", analysis.get("protocol_sha256"), required)
    verify_hash(HERE / "analyze_results.py", analysis.get("analyzer_sha256"), required)
    verify_map(analysis.get("input_sha256"), BUNDLE, required, "analysis input")
    verify_map(analysis.get("output_sha256"), HERE / "analysis", required, "analysis output")
    for name, count in {
        "resnet_raw_results.csv": 128, "resnet_summary.csv": 64,
        "resnet_paired_gains.csv": 48, "combined_primary_summary.csv": 224,
        "combined_primary_paired_gains.csv": 168,
    }.items():
        require(name in analysis["output_sha256"], f"Unaudited analysis output: {name}")
        count_rows(HERE / "analysis" / name, count)

    source_review = pin_json(HERE / "independent_source_review.json", required)
    require(source_review.get("status") == "passed_source_and_prefix_review"
            and source_review.get("runtime_gate_remaining") == []
            and source_review.get("unresolved_source_level_findings") == [],
            "The independent engine and prefix review is incomplete")
    verify_hash(HERE / "protocol.json", source_review.get("protocol_sha256"), required)
    verify_map(source_review.get("reviewed_source_sha256"), HERE, required,
               "independent source review", minimum=11)
    verify_map(source_review.get("validation_receipts"), HERE, required,
               "independent validation receipts", minimum=8)
    prefix = source_review.get("actual_cifar_prefix_validation", {})
    require(prefix.get("status") == "passed" and len(prefix.get("records", [])) == 12,
            "Both models and both paths need the archived clean-prefix comparison")
    for record in prefix["records"]:
        require(record.get("images") == 64 and record.get("prediction_disagreements") == 0
                and record.get("max_logit_abs_error") == 0.0,
                "A pre-execution clean-prefix comparison did not match")
    hardening = pin_json(HERE / "analyzer_hardening_review.json", required)
    require(hardening.get("status") == "hardening_review_passed_before_full_results",
            "The independent analyzer hardening review is missing")
    verify_hash(HERE / "analyze_results.py", hardening.get("analyzer_sha256"), required)

    # Current legacy evidence remains included, but Stanford is supplementary.
    legacy_path = BUNDLE / "inhouse_empirical_revision/results/combined_analysis_manifest.json"
    legacy = pin_json(legacy_path, required)
    require(legacy.get("status") == "passed" and legacy.get("all_conditions_complete") is True
            and legacy.get("native_conditions") == 504 and legacy.get("prior_conditions") == 504
            and legacy.get("total_conditions") == 1008, "The archived five-workload study is incomplete")
    verify_map(legacy.get("output_sha256"), legacy_path.parent, required, "archived aggregate output")

    figure_path = MANUSCRIPT / "combined_figure_manifest.json"
    figure = pin_json(figure_path, required)
    for key, value in {
        "status": "complete", "all_conditions_complete": True, "source_conditions": 704,
        "legacy_primary_conditions": 576, "resnet_source_conditions": 128,
        "newly_executed_resnet_conditions": 112, "reused_clean_resnet_conditions": 16,
        "summary_rows": 224, "paired_gain_rows": 168, "table_rows": 28,
        "fig2_points_rows": 112, "fig3_points_rows": 84, "appendix_q3_points_rows": 84,
        "negative_outcomes_retained": True,
    }.items():
        require(figure.get(key) == value, f"Incomplete figure/table generation: {key}")
    verify_hash(HERE / "build_figures.py", figure.get("generator_sha256"), required)
    verify_map(figure.get("inputs"), BUNDLE, required, "figure input")
    require(figure["inputs"].get(analysis_path.relative_to(BUNDLE).as_posix()) == digest(analysis_path),
            "The figure receipt does not bind the final analysis")
    verify_outputs(figure, MANUSCRIPT, required, FIGURE_OUTPUTS, "figure/table")
    for name, count in {
        "fig/sensitivity/fig2_direct_accuracy_points.csv": 112,
        "fig/recovery/fig3_recovery_points.csv": 84,
        "fig/recovery/appendix_q3_recovery_points.csv": 84,
        "tables/fixed_adc_noise_table.csv": 28,
    }.items():
        count_rows(MANUSCRIPT / name, count)

    provenance_path = MANUSCRIPT / "generation_provenance.json"
    provenance = pin_json(provenance_path, required)
    for key, value in {
        "status": "complete", "all_conditions_complete": True,
        "primary_conditions": 704, "legacy_primary_conditions": 576, "resnet_conditions": 128,
        "newly_executed_resnet_conditions": 112, "reused_clean_resnet_conditions": 16,
        "new_mit_ntt_conditions": 96, "new_clean_conditions": 16,
        "summary_rows": 224, "paired_gain_rows": 168, "table_rows": 28,
        "supplementary_stanford_conditions": 432, "new_model_training": False,
        "adc_recalibration": False, "original_sources_unchanged": True,
    }.items():
        require(provenance.get(key) == value, f"Incomplete manuscript integration: {key}")
    verify_hash(HERE / "update_manuscript.py", provenance.get("generator_sha256"), required)
    verify_map(provenance.get("inputs"), BUNDLE, required, "manuscript input")
    require(provenance["inputs"].get(figure_path.relative_to(BUNDLE).as_posix()) == digest(figure_path),
            "The manuscript receipt does not bind the current figures")
    verify_outputs(provenance, MANUSCRIPT, required,
                   {"main.tex", "reviewer_response.txt", "summary_ja.txt", "main_resnet_mit_ntt.patch",
                    "build_manuscript.sh"}, "manuscript")

    build = pin_json(HERE / "build_receipt.json", required)
    require(build.get("status") == "compiled", "The final manuscript has not compiled")
    verify_hash(MANUSCRIPT / "main.tex", build.get("source_sha256"), required)
    verify_hash(MANUSCRIPT / "main.pdf", build.get("pdf_sha256"), required)
    verify_hash(HERE / "compile_manuscript.py", build.get("compiler_sha256"), required)
    verify_hash(BUNDLE / "compile_integrated_revision.py", build.get("shared_compiler_sha256"), required)
    for name, key in ((provenance_path, "generation_provenance_sha256"),
                      (analysis_path, "analysis_manifest_sha256"),
                      (figure_path, "figure_manifest_sha256")):
        verify_hash(name, build.get(key), required)
    verify_map(build.get("input_sha256"), BUNDLE, required, "TeX build input")
    commands = build.get("commands", [])
    require([c.get("stage") for c in commands] == ["pass1", "bibtex", "pass2", "pass3"]
            and all(c.get("exit_code") == 0 for c in commands), "The complete TeX build did not pass")

    table_export = pin_json(HERE / "exports/table_export_receipt.json", required)
    require(table_export.get("status") == "complete" and table_export.get("table_rows") == 28
            and table_export.get("pdf_pages") == 2 and table_export.get("complete_study_verified") is True,
            "The standalone Table II export is incomplete")
    verify_hash(HERE / "export_table.py", table_export.get("generator_sha256"), required)
    verify_hash(HERE / "build_figures.py", table_export.get("shared_helper_sha256"), required)
    verify_map(table_export.get("input_sha256"), BUNDLE, required, "standalone Table II input")
    verify_outputs(table_export, HERE / "exports", required, {"TableII_accuracy.pdf"}, "standalone Table II")
    derivative_scientific = verify_review_versions(required)

    scientific = pin_json(HERE / "scientific_review.json", required)
    require(scientific.get("status") == "passed" and scientific.get("all_scientific_checks_passed") is True,
            "The final scientific review is incomplete")
    for name, key in ((MANUSCRIPT / "main.tex", "source_sha256"),
                      (analysis_path, "analysis_manifest_sha256"),
                      (figure_path, "figure_manifest_sha256")):
        verify_hash(name, scientific.get(key), required)
    reviewed = scientific.get("reviewed_files", {})
    require((CRITICAL_SCIENTIFIC_FILES | derivative_scientific | {"exports/table_export_receipt.json"}).issubset(reviewed),
            "The final scientific review does not bind every required analysis/table/source product")
    verify_map(reviewed, HERE, required, "final scientific review")
    require(not scientific.get("remaining_blocking_findings", []), "Scientific review has unresolved findings")

    qa = pin_json(HERE / "visual_qa.json", required)
    require(qa.get("status") == "passed", "Visual review of the final products is incomplete")
    items = qa.get("files", [])
    require(isinstance(items, list) and items, "Visual review has no inspected products")
    paths = [item.get("path") for item in items]
    require(all(isinstance(name, str) for name in paths) and len(paths) == len(set(paths)),
            "Visual review lists invalid or duplicated paths")
    pdfs = {(HERE / value).relative_to(BUNDLE).as_posix()
            for value in delivery_products().values() if value.endswith(".pdf")}
    pdfs.add("resnet_mit_ntt_revision/manuscript/main.pdf")
    require(pdfs.issubset(paths),
            "Visual review must cover canonical/clean/marked manuscripts and response draft when present, Figure 2, Figure 3, q3 appendix and Table II PDFs")
    for item in items:
        verify_hash(relative_file(BUNDLE, item["path"]), item.get("sha256"), required)
    require(not qa.get("remaining_blocking_findings", []), "Visual review has unresolved findings")

    portability = pin_json(HERE / "package_portability_review.json", required)
    require(portability.get("status") == "passed"
            and portability.get("remaining_blocking_findings") == [],
            "The final package portability review is incomplete")
    source_hashes = portability.get("current_source_sha256", {})
    require(PORTABLE_SOURCES.issubset(source_hashes),
            "The package portability review does not cover the current generator sources")
    verify_map(source_hashes, BUNDLE, required, "portability source review")
    verify_map(portability.get("supporting_evidence_sha256"), BUNDLE, required,
               "portability and helper-provenance evidence")
    publication_count = portability.get("helper_publication_count")
    require(isinstance(publication_count, int) and publication_count >= 0
            and portability.get("helper_provenance_complete") is True,
            "The package review does not identify the final helper-execution provenance")
    if publication_count:
        require(portability.get("helper_owner_skip_verified") is True,
                "Published helper conditions need the canonical owner's verified SKIP evidence")

    for name in delivery_products().values():
        path = relative_file(HERE, name)
        verify_hash(path, digest(path), required)
    return required


def included(path, base, output):
    relative = path.relative_to(base)
    if not path.is_file() or path.is_symlink() or path.resolve().is_relative_to(output.resolve()):
        return False
    if base.name in {"resnet_revision", "inhouse_resnet_revision"} and relative.parts[0] == "data":
        return False
    if path.name == "cifar-10-python.tar.gz" or "cifar-10-batches-py" in relative.parts:
        return False
    if base.name == "resnet_mit_ntt_revision" and relative.parts[:2] == ("interim_main", "exports") and path.suffix == ".zip":
        return False
    if any(part.startswith(".") or part.startswith("qa_") or part.startswith("deliverables")
           or part in EXCLUDED_DIRS or part.endswith("_qa") for part in relative.parts):
        return False
    if path.suffix in BUILD_SUFFIXES or path.suffix == ".lock" or path.name.endswith(".synctex.gz") or path.name.startswith("pilot"):
        return False
    if "candidate" in path.name and path.suffix in {".c", ".cpp", ".so", ".o"}:
        return False
    if path.suffix == ".log" and not any(
            part in {"results", "native", "validation_native", "execution", "scheduling"} for part in relative.parts):
        return False
    if path.name in {"bundle_manifest.json", "SHA256SUMS.txt"} and "measured_noise_prior" not in path.parts:
        return False
    return True


def collect_files(output):
    files = {}
    roots = ["resnet_mit_ntt_revision", "integrated_revision", "inhouse_resnet_revision",
             "inhouse_empirical_revision", "resnet_revision", str(PRIOR), "upstream-artifact"]
    for name in roots:
        base = BUNDLE / name
        require(base.is_dir(), f"Missing evidence/source directory: {name}")
        for path in base.rglob("*"):
            if included(path, base, output):
                files[path.relative_to(BUNDLE).as_posix()] = path
    for path in (BUNDLE / "source").rglob("*"):
        if included(path, BUNDLE / "source", output) and (
                path.suffix in {".tex", ".bib", ".cls", ".sty", ".rtx", ".bst", ".png", ".pdf"}
                or path.name.endswith(".sh")):
            if not path.name.startswith(("main_formatcheck", "main_with_resnet")):
                files[path.relative_to(BUNDLE).as_posix()] = path
    for name in ("compile_integrated_revision.py", "package_integrated_revision.py"):
        files[name] = relative_file(BUNDLE, name)
    return files


README = r"""COMPLETE REVIEW COPY: SEVEN WORKLOADS WITH THE RESNET MIT/NTT EXTENSION
2026-11-29

OPEN THIS VERSION FIRST
-----------------------
resnet_mit_ntt_revision/manuscript/main.pdf is the current review manuscript.
The matching main.tex, embedded figure dependencies, bibliography, change patch,
reviewer_response.txt and summary_ja.txt are in the same manuscript directory.
integrated_revision/ is the PREVIOUS review version and is preserved as history.
Its statements about untested ResNet noise/q3 conditions describe that prior
version, not the present completed study. Original source files were not replaced.
No files in this package have been submitted to the journal or published by this
packaging program.

COMPLETED PRIMARY EVIDENCE
--------------------------
The current Figure 2, Figure 3 and Table II cover seven workloads, both simulator
paths and two environments (clean and MIT/NTT):
  MNIST, Fashion-MNIST, RadChar-small, HAR, ISOLET, CIFAR-10/ResNet-20 and ResNet-56.
Each cell includes Direct q=3,4,5,6, plus two and three passes at q=3 and q=4.
In final Figure 2, Figure 3 and the q3 appendix, panels (a,b) are the
TorchONN-compatible path and panels (c,d) are the in-house MZI path. Table II
retains its tabular order: in-house first, then TorchONN-compatible.

704 raw primary conditions = 576 existing clean/MIT-NTT five-workload conditions
plus 128 ResNet conditions. The 128 ResNet conditions comprise 112 newly executed
conditions (96 MIT/NTT and 16 previously missing clean) and 16 reused, hash-checked
clean conditions. Every ResNet condition uses all 10,000 official test images.
No pilot or prefix-validation accuracy is used as a full-test result.

The primary aggregate CSV has 224 rows, the paired-gain CSV 168 rows, and Table II
28 rows. Figure 2 exports 112 Direct points. Figure 3 and its q3 appendix each
export 84 paired-gain points. Negative and zero gains are retained.

The full archived five-workload study also contains 432 Stanford conditions.
These remain supplementary historical evidence; no Stanford ResNet experiment
is claimed. Older clean phase12/ideal-interface ResNet references remain archived
but are not counted as new MIT/NTT experiments.

METHOD AND LIMITS
-----------------
The native in-house path retains the original phase6, 32x32 complex USV tile
caches and native C MZI primitive. It applies one static real gain per layer,
input tile, output tile and physical output port, shared by I/Q and multiplied
before the per-pass ADC. The singular attenuation and subsequent digital tile
gain restoration retain the original assumptions.

The independent real effective-matrix path retains the original qw6 mapping and
applies one static gain per layer/logical output channel before the per-pass ADC.
Its label is TorchONN-compatible. These ResNet runs are not new executions of the
TorchONN framework and do not simulate a native MZI phase mesh in that path.
All convolutions, learned shortcut projections and the classifier are covered.
Compare modes within each path. Equal nominal q does not imply identical device
error strength or identical ADC placement between the two implementations.

MIT/NTT is a measurement-informed static amplitude-retention proxy:
g=sqrt(P_jj) from normalized corrected measured intensities associated with
Bandyopadhyay et al., Nature Photonics 18,1335-1343(2024),
https://doi.org/10.1038/s41566-024-01567-z
https://doi.org/10.6084/m9.figshare.27174468.v1
The unchanged 15,000-element float64 pool has SHA256:
954dbec74b8ec1ef47a036c0c7682d16b003dc5aac7691e231a3a11657576bf0
It is sampled without fitting or mean renormalization; selected values are cast
once to float32. The three ResNet realization seeds are 2026112901, 2026112902 and
2026112903. A deterministic model/path/layer identity sets each draw. Input q,
pass count, image and batch are absent from that identity. Gains stay fixed
across modes, images, spatial patches and residual passes.

The proxy does not separately identify shot/detector noise, thermal or phase
drift, laser fluctuation, coherent off-diagonal crosstalk, phase/sign error or
absolute insertion loss. Transferring its marginal distribution to larger
networks is a stated sensitivity assumption; measured cross-port correlations
are not preserved. These are simulated results, not a ResNet hardware
demonstration or a measurement of photonic energy, latency or throughput.
CPU wall times only describe this software execution.

The existing Stanford supplement is a separate empirical complex-residual
sensitivity model from Pai et al., Science 380,398-404(2023),
https://doi.org/10.1126/science.ade8450
Its native I/Q and effective-matrix real-projection conventions remain documented
in the retained five-workload study. It is not pooled with MIT/NTT in main panels.

The ResNet checkpoint and each path's original training-only frozen ADC ranges
are reused byte-identically. Calibration used the first 2,048 official training
images and the recorded 99.9-percentile rule; it is not refitted to test inputs,
noise realizations, q or pass count. No training or fine-tuning was added.

ResNet summaries use one checkpoint per architecture: clean n=1 has no SD;
MIT/NTT n=3 reports sample SD across fixed-gain realizations conditional on that
checkpoint and calibration. Legacy HAR/ISOLET use three checkpoints and have
clean n=3/noisy n=9. Other legacy cases have clean n=1/noisy n=3. The paired gains
and their SDs use matched checkpoint/error realizations. These SDs are descriptive,
not confidence intervals or evidence for multiple independent ResNet trainings.

The extension protocol was frozen before the new full-test ResNet runs, after
the earlier clean ResNet/five-workload results. It is not claimed to have been
preregistered before those earlier outcomes or before choosing MIT/NTT as the
main requested extension.

WHERE TO FIND THE EVIDENCE
--------------------------
resnet_mit_ntt_revision/protocol.json
  Scope, checkpoints, reuse hashes, gains, calibration, modes and limitations.
resnet_mit_ntt_revision/results/{inhouse,torchonn_compatible}/...
  New full-test receipts; ordered predictions/logits/indices/labels; fixed gains;
  ADC clipping counts; source/model/data/calibration hashes; completion status.
resnet_mit_ntt_revision/analysis/
  Complete raw/aggregate/paired CSVs and analysis_manifest.json.
resnet_mit_ntt_revision/source_review_evidence/
  Immutable pre-execution validation receipts reviewed independently.
resnet_mit_ntt_revision/independent_source_review.json
resnet_mit_ntt_revision/analyzer_hardening_review.json
resnet_mit_ntt_revision/scientific_review.json
resnet_mit_ntt_revision/build_receipt.json
resnet_mit_ntt_revision/visual_qa.json
resnet_mit_ntt_revision/package_portability_review.json
  Separate source, full-result scientific, compilation, visual and packaging gates.

inhouse_empirical_revision/ and
measured_noise_prior/extracted/torchonn_analog_noise_revision_20261129/
  Retained native and prior effective-weight five-workload evidence.
inhouse_resnet_revision/ and resnet_revision/
  Original models, phase caches, frozen calibrations and reused clean results.
upstream-artifact/ and source/
  Required original sources and model dependencies.

RE-AUDIT WITHOUT INFERENCE OR OVERWRITING EVIDENCE
------------------------------------------------
From the extracted archive root, with the required Python dependencies:

python3 resnet_mit_ntt_revision/analyze_results.py --validate-only
python3 resnet_mit_ntt_revision/build_figures.py --validate-only
python3 resnet_mit_ntt_revision/update_manuscript.py --validate-only
python3 resnet_mit_ntt_revision/package_revision.py --validate-only

The analyzer validates all full-test prediction records, fixed gains, model/cache
geometry and identities, and recomputes accuracies/paired statistics. The figure
generator independently reconstructs aggregate moments from 704 raw records.
The final packager requires current review hashes and all five core PDFs, plus
the clean/marked manuscript and reviewer-response PDFs when those derivatives are present.
No numerical figure or final package is generated if any required record is
missing or stale. Some historical execution metadata retains the original
machine's absolute paths; current analysis/generation dependency maps use
bundle-relative paths.

Earlier completion-watch receipts whose failure reads "Frozen source changed"
record deliberate editorial source invalidations after manuscript wording or
figure-order changes. The watcher stopped when its pinned generator hash changed,
while the independent inference sweep continued. Those historical source-guard
stops are not inference failures. The final full-test analysis and the current
packager's completion/review gates determine delivery readiness; earlier
watcher receipts remain as an audit trail. Final layout corrections after the
automatic build are identified by the current generation_provenance.json,
build_receipt.json and review_versions/provenance.json. The automatic watcher's
earlier build records are retained as history and are not rewritten to describe
those later editorial builds.
The watcher's terminal label is postprocessing_complete_review_pending because
it does not perform final scientific or visual review. The separate final review
receipts must pass before this delivered package can be created.

All source accuracy/gain CSV values are fractions unless a column explicitly
names percent or pp. The plotted-points CSVs include both source units and
display units. Numeric SD=0 in an n=1 aggregate source row is a storage convention;
the delivered table/point CSVs and figures omit SD/error bars for n=1.

REBUILD FIGURES AND THE MANUSCRIPT
---------------------------------
Use a separate extracted WORKING COPY if you want to regenerate canonical
outputs while retaining the delivered review copy and its receipts.

python3 resnet_mit_ntt_revision/analyze_results.py
python3 resnet_mit_ntt_revision/build_figures.py
python3 resnet_mit_ntt_revision/update_manuscript.py
python3 resnet_mit_ntt_revision/export_table.py
bash resnet_mit_ntt_revision/manuscript/build_manuscript.sh

The portable build script uses a normal TeX Live/MiKTeX installation and local
styles. Equivalent commands in the manuscript directory are pdflatex main.tex,
bibtex main, then pdflatex main.tex twice. The compile_manuscript.py helper also
records this workspace's special unindexed TeX setup; those OS-specific formats
and font caches are omitted. Regeneration does not automatically constitute a
new scientific or visual review; changed outputs require fresh review receipts
before package_revision.py can package them.

FULL INFERENCE REPRODUCTION
---------------------------
The recorded runtime used Python 3.12.14, torch 2.15.0+cpu,
torchvision 0.29.2+cpu and NumPy 2.3.5. NumPy/Matplotlib are needed for analysis
and figures; ReportLab and pypdf are needed for the standalone Table II export.
The native path also needs GCC/OpenMP. Native shared libraries are
excluded and rebuilt from included C/Python source. Refer to the retained build
receipts for compiler flags. Cross-platform floating-point differences must be
checked with the included validators before treating new runs as equivalent.

The public raw CIFAR-10 archive is not duplicated in this ZIP. Download and verify
it to a chosen data directory using the supplied helper:

python3 inhouse_resnet_revision/prepare_data.py --data /path/to/cifar_data

The official archive SHA256 is:
6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce
The official test_batch SHA256 is:
f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831

Run the following Bash example from a working copy of the extracted root.
Use an empty NEW rerun directory; --resume rejects changed scientific inputs.
It executes 96 MIT/NTT and 16 missing clean conditions, retaining the 16 original
clean conditions for exact reuse by the analyzer. It performs no recalibration.

RUN_PYTHON=python3
CIFAR_DIR=/path/to/cifar_data
RERUN_DIR=resnet_mit_ntt_revision/rerun_results
for simulator in inhouse torchonn_compatible; do
  if [ "$simulator" = inhouse ]; then
    runner=resnet_mit_ntt_revision/native/evaluate_native_noise.py
    batch_size=8
  else
    runner=resnet_mit_ntt_revision/materialized/evaluate.py
    batch_size=64
  fi
  for model in resnet20 resnet56; do
    for seed in 2026112901 2026112902 2026112903; do
      "$RUN_PYTHON" "$runner" --model "$model" --data "$CIFAR_DIR" \
        --out "$RERUN_DIR/$simulator/$model/mit_ntt/seed_$seed" \
        --environment mit_ntt --seed "$seed" --batch-size "$batch_size" \
        --threads 1 --test-n 10000 --resume \
        --conditions direct_q4 proposed_q4_s2 direct_q5 direct_q6 \
          proposed_q4_s3 direct_q3 proposed_q3_s2 proposed_q3_s3
    done
    "$RUN_PYTHON" "$runner" --model "$model" --data "$CIFAR_DIR" \
      --out "$RERUN_DIR/$simulator/$model/clean/seed_0" \
      --environment clean --seed 0 --batch-size "$batch_size" \
      --threads 1 --test-n 10000 --resume \
      --conditions proposed_q4_s3 direct_q3 proposed_q3_s2 proposed_q3_s3
  done
done
python3 resnet_mit_ntt_revision/analyze_results.py \
  --results resnet_mit_ntt_revision/rerun_results \
  --out resnet_mit_ntt_revision/rerun_analysis
python3 resnet_mit_ntt_revision/build_figures.py \
  --analysis resnet_mit_ntt_revision/rerun_analysis \
  --out-root resnet_mit_ntt_revision/regenerated_manuscript

The supplied run_sweep.py records the original bounded parallel schedule, but
its output path is fixed at the evidence results/ directory. The explicit runner
commands above are preferable for a new reproduction output. CPU worker count
affects host scheduling only; it is not a photonic throughput metric.

The scheduling/ directory preserves any helper execution used after an original
CPU slot became free. The helper runs one future complete condition with the
unchanged owner runner, interpreter, batch size, inputs, gains and calibration in
a separate staging directory. A completed result can be atomically added to its
owner only within the documented predecessor barrier. Preparation and launch
records are not completed results. Publication receipts and the original owner's
later SKIP log identify results actually reused by the owner; the final analyzer
checks their canonical payloads. Staging and canonical copies are the same
condition and must not be counted as independent trials or extra realizations.
Read scheduling/README.txt together with the final execution/publication receipts;
its "Status at preparation" paragraph describes preparation time only.

Legacy five-workload inputs/checkpoints and prepared held-out NPZs are included.
Their full inference and audits use those supplied arrays. Rebuilding the
prepared RadChar arrays directly from raw CSV additionally needs the public
original CSV, which is not duplicated; its source/hash remain documented.
The supported entry point for re-auditing the recovered prior study is
inhouse_empirical_revision/analyze_empirical_results.py --require-complete.
Its independent audit receipts avoid requiring the redundant original ZIP.

PACKAGE CONTENT AND INTEGRITY
-----------------------------
README.txt, bundle_manifest.json and SHA256SUMS.txt describe this archive.
Every included file has a SHA256 entry. ZIP CRC and file content hashes were
checked before delivery. The separate delivery_manifest.json covers the ZIP and
standalone products. Final TableII_accuracy.pdf is required and independently
visually checked alongside the manuscript and three main/appendix figure PDFs.

OS-specific shared libraries/build products, local format caches, temporary
renders, small pilot/validation fixtures, raw CIFAR downloads, unused optimization
candidates and previous delivery ZIPs are excluded. Frozen compiled MZI transfer
caches, gain arrays, full predictions, sources and validation receipts are kept.
"""


def package_readme():
    text = README
    if review_versions_present():
        text = text.replace(
            "resnet_mit_ntt_revision/manuscript/main.pdf is the current review manuscript.",
            "Open resnet_mit_ntt_revision/review_versions/main_clean.pdf first for the\n"
            "accepted clean reading copy. main_marked.pdf in the same directory shows\n"
            "the proposed changes with bold additions and struck-through deletions.\n"
            "The canonical generated manuscript remains at\n"
            "resnet_mit_ntt_revision/manuscript/main.pdf.")
        text += r"""

CLEAN AND MARKED REVIEW VERSIONS
--------------------------------
resnet_mit_ntt_revision/review_versions/ contains main_clean.tex/pdf,
main_marked.tex/pdf, manuscript_changes.tex, reviewer_response_draft.tex/pdf and
provenance.json. The TeX fragment
contains ready-to-paste proposed wording; it is not a standalone document.
The marked version uses \textbf additions and \sout deletions, retaining the
author's earlier revision markup where applicable. The clean version accepts
those edits. The derivation gate verifies that accepting the marked text gives
the same accepted content as the canonical manuscript; no experimental values
are substituted. The provenance binds the canonical source and every output.
Both derived PDFs have separate final visual checks.
The reviewer-response draft preserves the canonical seven-comment response text;
its source hash, standalone TeX/PDF hashes and separate visual check are recorded.
The comparison baseline is the preceding author-review version, rather than
the initial journal submission. That baseline is identified and hashed in the
derivation provenance.

The standalone main_revised.pdf/tex products are copies of main_clean.pdf/tex.
The canonical generated manuscript and its original analysis/build provenance
remain in the archive. In a separate working copy, use build_review_versions.py
after complete manuscript generation and compilation to regenerate the review
derivatives; inspect its source and retained receipt for build details. Changed
derivatives require renewed review before packaging.

For editing without downloading the experimental data, use the separate
manuscript_editing_package.zip. Its root contains only the complete
review_versions/ contents: clean/marked manuscripts, reviewer-response draft,
paste-ready changes, bibliography/styles, figures/tables, README and provenance.
Build and QA intermediates are omitted. It is an editing package, while the
larger onn_precision_complete_revision_2026-11-29.zip contains the reproducibility
evidence. Both ZIP files are checked by CRC and every included file's SHA256.
With a normal TeX installation, compile main_clean.tex (or main_marked.tex),
run BibTeX for the corresponding basename, and compile twice more. The
reviewer_response_draft.tex document needs LaTeX passes without BibTeX.
"""
    return text


def write_editing_archive(stage, files, entries):
    """Create the small root-level author-editing archive from reviewed files."""
    if not review_versions_present():
        return None
    folder = HERE / "review_versions"
    selected = {path.relative_to(folder).as_posix(): path for path in files.values()
                if path.is_relative_to(folder)}
    required_names = {"main_clean.tex", "main_clean.pdf", "main_marked.tex", "main_marked.pdf",
                      "reviewer_response_draft.tex", "reviewer_response_draft.pdf",
                      "manuscript_changes.tex", "README_review.txt", "provenance.json"}
    require(required_names.issubset(selected), "The manuscript editing archive would be incomplete")
    all_entries = {item["path"]: item for item in entries}
    selected_entries = []
    for name, path in sorted(selected.items()):
        entry = all_entries[path.relative_to(BUNDLE).as_posix()]
        require(digest(path) == entry["sha256"], f"Editing source changed during packaging: {name}")
        selected_entries.append(dict(path=name, bytes=entry["bytes"], sha256=entry["sha256"]))
    archive = stage / "manuscript_editing_package.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, path in sorted(selected.items()):
            z.write(path, name)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, "Editing ZIP CRC verification failed")
        require(set(z.namelist()) == set(selected) and len(z.infolist()) == len(selected),
                "Unexpected or duplicated editing ZIP entries")
        for entry in selected_entries:
            h = hashlib.sha256()
            with z.open(entry["path"]) as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
            require(h.hexdigest() == entry["sha256"], f"Editing ZIP content differs: {entry['path']}")
    return dict(path=archive.name, bytes=archive.stat().st_size, sha256=digest(archive),
                source_directory="resnet_mit_ntt_revision/review_versions",
                archive_root="direct contents; no enclosing folder",
                file_count=len(selected_entries), crc_verified=True,
                all_file_sha256_verified=True, files=selected_entries)


def write_package(output, required, replace):
    product_sources = delivery_products()
    files = collect_files(output)
    require(set(required).issubset(files),
            "Package filter excludes a required dependency: " + ", ".join(sorted(set(required)-set(files))[:12]))
    require(not output.exists() or replace, f"Output already exists; choose --out NEW_PATH or use --replace: {output}")
    if output.exists():
        previous = read_json(output / "delivery_manifest.json")
        require(previous.get("status") == "complete" and previous.get("study") == HERE.name,
                "Refusing to replace an output directory not produced by this generator")
    entries = []
    for name, path in sorted(files.items()):
        actual = digest(path)
        require(name not in required or actual == required[name], f"Evidence changed before packaging: {name}")
        entries.append(dict(path=name, bytes=path.stat().st_size, sha256=actual))
    counts = dict(primary_conditions=704, legacy_primary_conditions=576, resnet_conditions=128,
                  newly_executed_resnet_conditions=112, new_mit_ntt_conditions=96,
                  new_clean_conditions=16, reused_clean_conditions=16,
                  summary_rows=224, paired_gain_rows=168, table_rows=28,
                  supplementary_stanford_conditions=432)
    manifest = dict(schema_version=1, status="complete", study=HERE.name,
                    canonical_manuscript="resnet_mit_ntt_revision/manuscript/main.pdf",
                    primary_reading_copy="resnet_mit_ntt_revision/" + product_sources["main_revised.pdf"],
                    previous_review_copy="integrated_revision/manuscript/main.pdf",
                    evidence_counts=counts, package_generator_sha256=digest(__file__),
                    original_sources_overwritten=False, externally_published=False,
                    required_evidence_sha256=required, files=entries)
    extra = {
        "README.txt": package_readme().encode("utf-8"),
        "bundle_manifest.json": (json.dumps(manifest, indent=2)+"\n").encode("utf-8"),
    }
    sums = "".join(f"{item['sha256']}  {item['path']}\n" for item in entries)
    sums += "".join(f"{hashlib.sha256(body).hexdigest()}  {name}\n" for name, body in sorted(extra.items()))
    extra["SHA256SUMS.txt"] = sums.encode("utf-8")

    # All gates passed before even the staging directory is created.
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        archive = stage / ARCHIVE_NAME
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for name, path in sorted(files.items()):
                z.write(path, f"{ARCHIVE_ROOT}/{name}")
            for name, body in sorted(extra.items()):
                z.writestr(f"{ARCHIVE_ROOT}/{name}", body)
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None, "ZIP CRC verification failed")
            expected_hashes = {item["path"]: item["sha256"] for item in entries}
            expected_hashes.update({name: hashlib.sha256(body).hexdigest() for name, body in extra.items()})
            require(len(z.infolist()) == len(expected_hashes), "Unexpected or duplicate ZIP entries")
            for name, expected in expected_hashes.items():
                h = hashlib.sha256()
                with z.open(f"{ARCHIVE_ROOT}/{name}") as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        h.update(block)
                require(h.hexdigest() == expected, f"Packaged content differs: {name}")
        editing_package = write_editing_archive(stage, files, entries)
        for name, relative in product_sources.items():
            source = HERE / relative
            shutil.copy2(source, stage / name)
            require(digest(stage / name) == required[source.relative_to(BUNDLE).as_posix()],
                    f"Delivery product changed during copying: {name}")
        (stage / "README.txt").write_bytes(extra["README.txt"])
        # Recheck every completion/review receipt after the archive was assembled.
        require(validate_completion() == required, "Evidence or review changed during packaging")
        products = [stage / name for name in product_sources] + [archive, stage / "README.txt"]
        if editing_package is not None:
            products.append(stage / editing_package["path"])
        receipt = dict(schema_version=1, status="complete", study=HERE.name,
                       generated_utc=datetime.now(timezone.utc).isoformat(),
                       evidence_counts=counts, all_completion_and_review_gates_passed=True,
                       package_generator_sha256=digest(__file__),
                       packaged_files=len(files)+len(extra), archive_bytes=archive.stat().st_size,
                       editing_package=editing_package,
                       products=[dict(path=p.name, bytes=p.stat().st_size, sha256=digest(p)) for p in products])
        (stage / "delivery_manifest.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
        backup = None
        if output.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = output.with_name(f"{output.name}_previous_{stamp}")
            output.rename(backup)
        try:
            os.replace(stage, output)
        except BaseException:
            if backup is not None and not output.exists():
                backup.rename(output)
            raise
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "deliverables")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--replace", action="store_true",
                        help="Preserve an existing generated delivery directory as a timestamped backup")
    args = parser.parse_args(argv)
    try:
        output = args.out.resolve()
        require(not BUNDLE.resolve().is_relative_to(output), "Delivery output cannot contain the source bundle")
        require(not output.is_relative_to(HERE / "results") and not output.is_relative_to(HERE / "manuscript")
                and not output.is_relative_to(HERE / "analysis"), "Delivery output overlaps scientific evidence")
        required = validate_completion()
        files = collect_files(output)
        require(set(required).issubset(files),
                "Package filter excludes a required reviewed input: " + ", ".join(sorted(set(required)-set(files))[:12]))
        if args.validate_only:
            print(json.dumps(dict(status="passed", required_evidence_files=len(required),
                                  candidate_files=len(files), primary_conditions=704,
                                  resnet_conditions=128, outputs_written=False), indent=2))
            return 0
        receipt = write_package(output, required, args.replace)
        print(json.dumps(dict(status=receipt["status"], output=str(output),
                              archive=ARCHIVE_NAME, packaged_files=receipt["packaged_files"],
                              primary_conditions=704, resnet_conditions=128), indent=2))
        return 0
    except (IncompleteError, OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
