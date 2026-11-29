#!/usr/bin/env python3
"""Observe the existing sweep; optionally postprocess after complete full results.

Default: monitor only. --run-after-completion explicitly enables, in order,
analyze_results.py, build_figures.py, update_manuscript.py, compile_manuscript.py.
No inference is launched, stopped or changed. No final scientific/visual review,
package approval, Library write or publication is performed.

Progress is printed only when its state changes. Polling sleeps are 5--30 seconds.
Each invocation keeps its own logs/receipt below execution/completion_watch/.
The latest.json pointer identifies the most recent invocation's receipt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
SWEEP = HERE / "execution/sweep_status.json"
STAGES = (
    ("analyze", "analyze_results.py", "analysis/analysis_manifest.json", "passed"),
    ("figures", "build_figures.py", "manuscript/combined_figure_manifest.json", "complete"),
    ("manuscript", "update_manuscript.py", "manuscript/generation_provenance.json", "complete"),
    ("compile", "compile_manuscript.py", "build_receipt.json", "compiled"),
)


class GateError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise GateError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_record(path):
    body = Path(path).read_bytes()
    value = json.loads(body)
    require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value, hashlib.sha256(body).hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def relative(path):
    return Path(path).resolve().relative_to(BUNDLE).as_posix()


def job_key(job):
    return tuple(job.get(k) for k in ("simulator", "model", "environment", "seed"))


def result_folder(key):
    simulator, model, environment, seed = key
    return HERE / "results" / simulator / model / environment / f"seed_{seed}"


def expected_jobs(protocol):
    require(protocol.get("models") == ["resnet20", "resnet56"], "Unexpected model scope")
    require(set(protocol.get("simulators", [])) == {"inhouse", "torchonn_compatible"},
            "Unexpected simulator scope")
    seeds = protocol["error_model"]["realization_seeds"]
    require(seeds == [2026112901, 2026112902, 2026112903], "Unexpected realization seeds")
    modes = {spec["id"]: spec for spec in protocol["conditions"]}
    require(len(modes) == 8, "The frozen protocol must contain eight conditions")
    clean = set(protocol["execution"]["new_clean_condition_ids"])
    require(clean == {"direct_q3", "proposed_q3_s2", "proposed_q3_s3", "proposed_q4_s3"},
            "Unexpected newly executed clean scope")
    expected = {}
    for simulator in protocol["simulators"]:
        for model in protocol["models"]:
            expected[simulator, model, "clean", 0] = clean
            for seed in seeds:
                expected[simulator, model, "mit_ntt", seed] = set(modes)
    require(len(expected) == 16 and sum(map(len, expected.values())) == 112, "Wrong expected sweep size")
    return expected, modes


def frozen_sources():
    review, review_hash = read_record(HERE / "independent_source_review.json")
    require(review.get("status") == "passed_source_and_prefix_review"
            and review.get("runtime_gate_remaining") == []
            and review.get("unresolved_source_level_findings") == [],
            "The existing independent source/prefix gate is incomplete")
    sources = {relative(HERE / name): value
               for name, value in review["reviewed_source_sha256"].items()}
    sources[relative(HERE / "independent_source_review.json")] = review_hash
    for name in ["watch_completion.py", "run_sweep.py", "protocol.json"] + [s[1] for s in STAGES]:
        sources[relative(HERE / name)] = digest(HERE / name)
    sources["compile_integrated_revision.py"] = digest(BUNDLE / "compile_integrated_revision.py")
    verify_sources(sources)
    require(review["protocol_sha256"] == sources[relative(HERE / "protocol.json")],
            "The protocol differs from the independent source review")
    return sources


def verify_sources(sources):
    for name, expected in sources.items():
        require(digest(BUNDLE / name) == expected, f"Frozen source changed: {name}")


def read_schedule(expected, protocol_hash):
    schedule, schedule_hash = read_record(SWEEP)
    require(schedule.get("protocol_sha256") == protocol_hash, "Sweep protocol hash changed")
    require(schedule.get("total_job_count") == 16 and schedule.get("declared_new_conditions") == 112,
            "The running sweep is not the declared 16-job/112-condition schedule")
    jobs = schedule.get("jobs", [])
    require(len(jobs) == 16 and len({job_key(j) for j in jobs}) == 16
            and {job_key(j) for j in jobs} == set(expected), "Sweep job identities are incomplete or changed")
    for job in jobs:
        conditions = job.get("conditions", [])
        require(len(conditions) == len(set(conditions)) and set(conditions) == expected[job_key(job)],
                f"Changed conditions for {job_key(job)}")
        require(job.get("status") in (None, "pending", "running", "complete", "failed"),
                f"Unknown job status: {job_key(job)}")
        if job.get("status") == "complete":
            require(job.get("exit_code") == 0, f"Completed job has no successful exit: {job_key(job)}")
    complete = sum(j.get("status") == "complete" for j in jobs)
    require(schedule.get("complete_job_count") == complete, "Sweep counter disagrees with job records")
    require(schedule.get("status") in ("running", "complete", "failed"), "Unknown sweep state")
    if schedule["status"] == "complete":
        require(complete == 16, "Sweep marked complete before all jobs completed")
    return schedule, schedule_hash


def progress_snapshot(schedule, expected):
    observed = 0
    per_job = []
    for job in schedule["jobs"]:
        key = job_key(job)
        count = 0
        for condition in expected[key]:
            path = result_folder(key) / f"result_{condition}.json"
            try:
                row, _ = read_record(path)
            except (FileNotFoundError, json.JSONDecodeError):
                # A writer may be between file creation and completion; the
                # strict final gate will reject any unfinished record.
                continue
            if row.get("full_test") is True and row.get("test_n") == 10000 and row.get("condition") == condition:
                count += 1
        observed += count
        per_job.append(dict(simulator=key[0], model=key[1], environment=key[2], seed=key[3],
                            status=job.get("status", "pending"), full_condition_receipts=count,
                            expected_conditions=len(expected[key])))
    return dict(sweep_status=schedule["status"], complete_jobs=schedule["complete_job_count"],
                total_jobs=16, running_jobs=sum(j.get("status") == "running" for j in schedule["jobs"]),
                failed_jobs=sum(j.get("status") == "failed" for j in schedule["jobs"]),
                observed_full_condition_receipts=observed, expected_new_conditions=112, jobs=per_job)


def full_result_gate(schedule, expected, modes):
    """Check completion metadata and file bindings; the analyzer audits arrays."""
    require(schedule["status"] == "complete" and schedule["complete_job_count"] == 16,
            "Full-result gate requires all 16 successful jobs")
    evidence = {}
    for job in schedule["jobs"]:
        key = job_key(job)
        folder = result_folder(key)
        require(job.get("status") == "complete" and job.get("exit_code") == 0,
                f"Unsuccessful job: {key}")
        run, run_hash = read_record(folder / "run_status.json")
        evidence[relative(folder / "run_status.json")] = run_hash
        require(run.get("full_test") is True and run.get("model") == key[1]
                and run.get("environment") == key[2] and run.get("seed") == key[3],
                f"Wrong or partial run identity: {key}")
        require(set(run.get("completed", [])) == expected[key], f"Incomplete run conditions: {key}")
        gate = "requested_conditions_complete" if key[0] == "inhouse" else "all_selected_conditions_complete"
        require(run.get(gate) is True, f"Runner completion gate not set: {key}")
        if key[2] == "mit_ntt":
            require(run.get("all_eight_conditions_complete") is True, f"Missing MIT/NTT conditions: {key}")
        actual = {p.name for p in folder.glob("result_*.json")}
        require(actual == {f"result_{condition}.json" for condition in expected[key]},
                f"Unexpected or missing full-result files: {key}")
        config, config_hash = read_record(folder / "configuration.json")
        evidence[relative(folder / "configuration.json")] = config_hash
        require((config.get("simulator"), config.get("model"), config.get("environment"),
                 config.get("seed"), config.get("test_n")) == (*key, 10000), f"Wrong full-run configuration: {key}")
        for condition in sorted(expected[key]):
            path = folder / f"result_{condition}.json"
            row, row_hash = read_record(path)
            evidence[relative(path)] = row_hash
            spec = modes[condition]
            require(row.get("condition") == condition and row.get("simulator") == key[0]
                    and row.get("environment") == key[2] and row.get("seed") == key[3]
                    and row.get("full_test") is True and row.get("test_n") == 10000
                    and row.get("configuration_sha256") == config_hash, f"Wrong full-result identity: {path}")
            require(all(row.get(k) == spec[k] for k in ("input_bits", "adc_bits", "passes")),
                    f"Wrong interface/pass setting: {path}")
            correct, accuracy = row.get("correct"), row.get("accuracy")
            require(isinstance(correct, int) and 0 <= correct <= 10000
                    and isinstance(accuracy, (int, float)) and math.isfinite(accuracy)
                    and abs(accuracy - correct / 10000) < 1e-12, f"Invalid full-result accuracy receipt: {path}")
            for filename, hash_key in ((f"predictions_{condition}.npz", "predictions_sha256"),
                                       (f"adc_stats_{condition}.json", "adc_stats_sha256")):
                target = folder / filename
                actual_hash = digest(target)
                require(row.get(hash_key) == actual_hash, f"Wrong or unfinished result artifact: {target}")
                evidence[relative(target)] = actual_hash
    require(sum(name.split("/")[-1].startswith("result_") for name in evidence) == 112,
            "The completed full-result evidence does not contain exactly 112 conditions")
    return evidence


def python_command(value):
    candidate = shutil.which(value) if os.sep not in value else value
    require(candidate is not None, f"Python executable not found: {value}")
    path = Path(candidate).absolute()
    require(path.is_file() and os.access(path, os.X_OK), f"Python is not executable: {path}")
    # Do not resolve a venv's symlink: that would lose its environment.
    return str(path)


def stage_output(stage):
    name, _, receipt_name, expected_status = stage
    path = HERE / receipt_name
    receipt, receipt_hash = read_record(path)
    require(receipt.get("status") == expected_status, f"{name} did not produce its completion manifest")
    if name == "analyze":
        require(receipt.get("all_conditions_complete") is True
                and receipt.get("total_resnet_conditions") == 128
                and receipt.get("newly_executed_conditions") == 112, "Analyzer did not validate the full scope")
    elif name == "figures":
        require(receipt.get("all_conditions_complete") is True and receipt.get("source_conditions") == 704
                and receipt.get("table_rows") == 28, "Figure generator produced an incomplete scope")
    elif name == "manuscript":
        require(receipt.get("all_conditions_complete") is True and receipt.get("primary_conditions") == 704
                and receipt.get("resnet_conditions") == 128, "Manuscript generator produced an incomplete scope")
    elif name == "compile":
        require(receipt.get("source_sha256") == digest(HERE / "manuscript/main.tex")
                and receipt.get("pdf_sha256") == digest(HERE / "manuscript/main.pdf"), "Compiled PDF is stale")
    return dict(path=relative(path), sha256=receipt_hash, status=receipt["status"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=15.0, help="Polling interval in seconds, between 5 and 30")
    parser.add_argument("--run-after-completion", action="store_true",
                        help="Explicitly enable analyzer, figures, manuscript and PDF after all full results")
    parser.add_argument("--python", default=sys.executable, help="Python for the four postprocessing stages")
    parser.add_argument("--out", type=Path, default=HERE / "execution/completion_watch",
                        help="Watcher-owned logs and receipts only")
    args = parser.parse_args(argv)
    if not math.isfinite(args.interval) or not 5 <= args.interval <= 30:
        parser.error("--interval must be between 5 and 30 seconds")
    receipt = None
    run_dir = None
    lock = None
    active_child = None
    stop = {"requested": False}

    def request_stop(signum, frame):
        stop["requested"] = True

    def emit(event, **fields):
        print(json.dumps(dict(event=event, utc=utc(), **fields)), flush=True)

    def save():
        receipt["updated_utc"] = utc()
        write_json(run_dir / "receipt.json", receipt)
        write_json(args.out / "latest.json",
                   dict(status=receipt["status"], receipt=relative(run_dir / "receipt.json"),
                        updated_utc=receipt["updated_utc"]))

    try:
        protocol, protocol_hash = read_record(HERE / "protocol.json")
        expected, modes = expected_jobs(protocol)
        sources = frozen_sources()
        schedule, _ = read_schedule(expected, protocol_hash)
        executable = python_command(args.python)
        args.out = args.out.resolve()
        require(args.out.is_relative_to(HERE / "execution") and args.out != HERE / "execution",
                "Watcher output must be a dedicated subdirectory of this study's execution directory")
        args.out.mkdir(parents=True, exist_ok=True)
        lock = (HERE / "execution/.completion_watch.lock").open("a")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GateError("Another watcher already owns this log/receipt directory") from exc
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = args.out / f"run_{stamp}_{os.getpid()}"
        run_dir.mkdir()
        receipt = dict(schema_version=1, status="monitoring", started_utc=utc(),
                       watcher_pid=os.getpid(), watcher_sha256=digest(__file__),
                       source_sha256=sources, protocol_sha256=protocol_hash,
                       sweep_status_path=relative(SWEEP), polling_seconds=args.interval,
                       run_after_completion=args.run_after_completion, postprocessing_python=executable,
                       stages=[], inference_launched_or_stopped=False, publication_performed=False,
                       library_write_performed=False, packaging_performed=False,
                       final_scientific_review_performed=False, visual_review_performed=False)
        save()
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        emit("watch_started", run_after_completion=args.run_after_completion,
             receipt=relative(run_dir / "receipt.json"), interval_seconds=args.interval)
        last_progress = None
        while True:
            if stop["requested"]:
                raise InterruptedError("Watcher was stopped; inference jobs were not touched")
            verify_sources(sources)
            schedule, schedule_hash = read_schedule(expected, protocol_hash)
            progress = progress_snapshot(schedule, expected)
            if progress != last_progress:
                receipt["progress"] = progress
                save()
                emit("progress", **{k: v for k, v in progress.items() if k != "jobs"})
                last_progress = progress
            failed = [job_key(j) for j in schedule["jobs"]
                      if j.get("status") == "failed" or j.get("exit_code", 0) != 0]
            require(schedule["status"] != "failed" and not failed,
                    f"Sweep failure observed; no postprocessing will run: {failed}")
            if schedule["status"] == "complete" and schedule["complete_job_count"] == 16:
                evidence = full_result_gate(schedule, expected, modes)
                receipt.update(status="full_inference_observed_complete", sweep_status_sha256=schedule_hash,
                               full_inference_observed_utc=utc(), successful_jobs=16,
                               completed_new_full_conditions=112, full_result_evidence_sha256=evidence,
                               completion_gate_scope="10000-image receipts and bound prediction/ADC/configuration files; detailed array audit is the analyzer stage")
                save()
                emit("full_inference_observed_complete", successful_jobs=16, completed_new_full_conditions=112)
                break
            time.sleep(args.interval)

        if not args.run_after_completion:
            receipt["finished_utc"] = utc()
            receipt["next_action"] = "Run the audited analyzer and generation stages when desired; final reviews remain separate"
            save()
            return 0

        receipt["status"] = "postprocessing"
        save()
        for index, stage in enumerate(STAGES, 1):
            if stop["requested"]:
                raise InterruptedError("Watcher stopped before the next postprocessing stage")
            verify_sources(sources)
            name, script, _, _ = stage
            command = [executable, str(HERE / script)]
            log = run_dir / f"{index:02d}_{name}.log"
            record = dict(stage=name, status="running", started_utc=utc(), command=command,
                          script_sha256=sources[relative(HERE / script)], log=relative(log))
            receipt["stages"].append(record)
            save()
            emit("stage_started", stage=name, log=relative(log))
            with log.open("wb") as stream:
                active_child = subprocess.Popen(command, cwd=BUNDLE, stdout=stream, stderr=subprocess.STDOUT)
                record["pid"] = active_child.pid
                save()
                while active_child.poll() is None:
                    if stop["requested"]:
                        raise InterruptedError(f"Watcher stopped during its {name} subprocess")
                    time.sleep(args.interval)
                code = active_child.returncode
                active_child = None
            record.update(exit_code=code, finished_utc=utc(), log_sha256=digest(log),
                          status="verifying_output" if code == 0 else "failed")
            save()
            require(code == 0, f"Postprocessing stage {name} failed with exit code {code}; see {relative(log)}")
            verify_sources(sources)
            record["output_manifest"] = stage_output(stage)
            record["status"] = "complete"
            save()
            emit("stage_complete", stage=name, output_manifest=record["output_manifest"]["path"])
        receipt.update(status="postprocessing_complete_review_pending", finished_utc=utc(),
                       numerical_analyzer_completed=True,
                       next_action="Independent final scientific review, standalone Table II export, visual review and package portability review; package gates remain mandatory")
        save()
        emit("postprocessing_complete_review_pending", receipt=relative(run_dir / "receipt.json"))
        return 0
    except (GateError, OSError, ValueError, KeyError, TypeError, InterruptedError) as exc:
        interrupted = isinstance(exc, InterruptedError)
        if active_child is not None and active_child.poll() is None:
            # Only this watcher's own postprocessing child is affected. The
            # independently running inference sweep is never signalled.
            active_child.terminate()
            deadline = time.monotonic() + 30
            while active_child.poll() is None and time.monotonic() < deadline:
                time.sleep(1)
            if active_child.poll() is None:
                active_child.kill()
                active_child.wait(timeout=30)
        if receipt is not None:
            receipt.update(status="interrupted" if interrupted else "failed",
                           failure=str(exc), finished_utc=utc())
            if receipt["stages"] and receipt["stages"][-1]["status"] in ("running", "verifying_output"):
                receipt["stages"][-1].update(status="interrupted" if interrupted else "failed", failure=str(exc))
            save()
        emit("watch_stopped" if interrupted else "watch_failed", reason=str(exc))
        return 130 if interrupted else 2
    finally:
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
