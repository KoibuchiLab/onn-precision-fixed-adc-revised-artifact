#!/usr/bin/env python3
"""Compile only the complete, verified seven-workload manuscript."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
MANUSCRIPT = HERE / "manuscript"
BUILD = HERE / "build"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    # The existing compiler's environment/format setup is reused without
    # modifying its source or any previous manuscript.
    spec = importlib.util.spec_from_file_location(
        "previous_revision_compiler", BUNDLE / "compile_integrated_revision.py")
    compiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compiler)
    compiler.BUILD = BUILD

    import build_figures
    data = build_figures.load_data(HERE / "analysis")
    provenance_path = MANUSCRIPT / "generation_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    expected_counts = {
        "primary_conditions": 704, "resnet_conditions": 128,
        "newly_executed_resnet_conditions": 112,
        "reused_clean_resnet_conditions": 16, "table_rows": 28,
        "summary_rows": 224, "paired_gain_rows": 168,
    }
    if provenance.get("status") != "complete" or provenance.get("all_conditions_complete") is not True:
        raise RuntimeError("The complete manuscript has not been generated")
    for key, value in expected_counts.items():
        if provenance.get(key) != value:
            raise RuntimeError(f"Incorrect manuscript evidence count: {key}")
    if provenance.get("generator_sha256") != digest(HERE / "update_manuscript.py"):
        raise RuntimeError("The manuscript generator changed; regenerate the manuscript")
    required_inputs = dict(data.input_hashes)
    required_inputs[(MANUSCRIPT / "combined_figure_manifest.json").relative_to(BUNDLE).as_posix()] = digest(
        MANUSCRIPT / "combined_figure_manifest.json")
    if any(provenance.get("inputs", {}).get(name) != expected
           for name, expected in required_inputs.items()):
        raise RuntimeError("The manuscript does not identify every current scientific and figure input")
    for name, expected in provenance.get("inputs", {}).items():
        path = Path(name)
        if not path.is_absolute():
            path = BUNDLE / path
        if digest(path) != expected:
            raise RuntimeError(f"Stale manuscript input: {path}")
    recorded_outputs = {item["path"]: item["sha256"] for item in provenance.get("outputs", [])}
    if "main.tex" not in recorded_outputs:
        raise RuntimeError("Manuscript generation receipt does not identify main.tex")
    for name, expected in recorded_outputs.items():
        if digest(MANUSCRIPT / name) != expected:
            raise RuntimeError(f"Stale manuscript output: {name}")
    source_sha256 = digest(MANUSCRIPT / "main.tex")
    BUILD.mkdir(exist_ok=True)
    ignored_suffixes = {".aux", ".log", ".blg", ".out", ".fmt", ".pyc"}
    inputs = {}
    for source in MANUSCRIPT.rglob("*"):
        if (not source.is_file() or source.suffix.lower() in ignored_suffixes
                or source.name == "main.pdf" or "source_snapshot" in source.parts):
            continue
        target = BUILD / source.relative_to(MANUSCRIPT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if source.suffix.lower() in {".tex", ".bib", ".pdf", ".png", ".cls", ".sty", ".rtx", ".bst"}:
            inputs[source.relative_to(BUNDLE).as_posix()] = digest(source)
    env = compiler.runtime_environment()
    runtime_support = compiler.prepare_runtime(env)
    latex = ["pdflatex", "-fmt=./pdflatex.fmt", "-interaction=nonstopmode",
             "-halt-on-error", "main.tex"]
    stages = [("pass1", latex), ("bibtex", ["bibtex", "main"]),
              ("pass2", latex), ("pass3", latex)]
    commands = []
    for stage, command in stages:
        log = BUILD / f"build_{stage}.log"
        with log.open("wb") as stream:
            result = subprocess.run(command, cwd=BUILD, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT, check=False)
        commands.append(dict(stage=stage, command=command, exit_code=result.returncode))
        if result.returncode:
            print(log.read_text(errors="replace")[-10000:])
            raise RuntimeError(f"Manuscript build failed at {stage}")
    final_log = (BUILD / "main.log").read_text(errors="replace")
    forbidden = [r"LaTeX Warning: Citation .* undefined", r"LaTeX Warning: Reference .* undefined",
                 r"There were undefined references", r"There were undefined citations"]
    failures = [match.group(0) for expression in forbidden for match in re.finditer(expression, final_log)]
    if failures:
        raise RuntimeError("Unresolved manuscript citations/references: " + "; ".join(failures))
    if digest(MANUSCRIPT / "main.tex") != source_sha256 or digest(BUILD / "main.tex") != source_sha256:
        raise RuntimeError("The manuscript changed during compilation")
    for name in ("main.pdf", "main.bbl"):
        shutil.copy2(BUILD / name, MANUSCRIPT / name)
    receipt = dict(
        status="compiled", source_sha256=source_sha256,
        pdf_sha256=digest(MANUSCRIPT / "main.pdf"), commands=commands,
        compiler_sha256=digest(__file__),
        shared_compiler_sha256=digest(BUNDLE / "compile_integrated_revision.py"),
        generation_provenance_sha256=digest(provenance_path),
        analysis_manifest_sha256=digest(HERE / "analysis/analysis_manifest.json"),
        figure_manifest_sha256=digest(MANUSCRIPT / "combined_figure_manifest.json"),
        input_sha256=inputs, runtime_support=runtime_support,
        warnings=[line for line in final_log.splitlines()
                  if "Warning" in line or "Overfull" in line or "Underfull" in line],
        visual_inspection="pending",
    )
    (HERE / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
