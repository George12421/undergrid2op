"""Evaluate paper's P1 next-line selection on held-out CFS sequences.

Progress is reported to stdout so long evaluations do not look frozen in PyCharm.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from .common import load_json, read_square_matrix, save_json
from .cpath import cpath_predict


def _format_duration(seconds: float) -> str:
    """Format elapsed time / ETA as a compact human-readable string."""
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def evaluate(outdir: Path, *, mask: float = 0.3, fraction: float = 0.25,
             hops: int = 3, edge_threshold: float = 1e-5, seed: int = 2025,
             progress_every: int = 500, progress_seconds: float = 2.0):
    """Evaluate C-Path and print progress periodically.

    Args:
        outdir: Project output directory.
        mask: Physical-topology mask setting used to select B matrices.
        fraction: Fraction of lines requested as prediction candidates (kappa).
        hops: Maximum causal-path length.
        edge_threshold: Minimum absolute edge coefficient to traverse.
        seed: Random baseline seed.
        progress_every: Print progress after this many transitions (0 disables
            count-based updates; time-based updates remain active).
        progress_seconds: Minimum seconds between progress messages.
    """
    if progress_every < 0:
        raise ValueError("progress_every must be >= 0")
    if progress_seconds <= 0:
        raise ValueError("progress_seconds must be > 0")

    meta = load_json(outdir / "grid_metadata.json")
    n = int(meta["n_line"])
    base = outdir / "causal_results_csv" / f"mask_{mask:g}"
    traces = outdir / "test_cascade_data" / "cascades.jsonl"
    if not traces.exists():
        raise FileNotFoundError(f"{traces} not found; run cascade first")

    file_size = max(1, traces.stat().st_size)
    print(
        f"[evaluate] Starting evaluation: {traces} "
        f"({file_size / (1024 * 1024):.1f} MiB)",
        flush=True,
    )
    print("[evaluate] Scanning cascade file to estimate total workload...", flush=True)

    # First pass: estimate the denominator so progress percentage and ETA are
    # meaningful. Stream the file instead of holding every JSON record in RAM.
    scan_started = time.monotonic()
    last_scan_report = scan_started
    last_scan_bytes = 0
    bytes_scanned = 0
    line_count = 0
    total_sequences = 0
    total_transitions = 0
    with traces.open("r", encoding="utf-8") as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            line_count += 1
            bytes_scanned += len(line.encode("utf-8"))
            if line.strip():
                item = json.loads(line)
                failures = item.get("failures", [])
                if len(failures) >= 2:
                    total_sequences += 1
                    total_transitions += len(failures) - 1

            now = time.monotonic()
            bytes_since_report = bytes_scanned - last_scan_bytes
            if (now - last_scan_report >= progress_seconds
                    or bytes_since_report >= max(1_048_576, file_size * 0.10)):
                percent = min(100.0, 100.0 * bytes_scanned / file_size)
                print(
                    f"[evaluate] Scan {percent:5.1f}% | "
                    f"lines={line_count:,} | "
                    f"sequences={total_sequences:,} | "
                    f"candidate transitions={total_transitions:,}",
                    flush=True,
                )
                last_scan_report = now
                last_scan_bytes = bytes_scanned

    print(
        f"[evaluate] Scan complete: {line_count:,} lines, "
        f"{total_sequences:,} sequences with >=2 failures, "
        f"{total_transitions:,} candidate transitions.",
        flush=True,
    )
    if total_transitions == 0:
        raise RuntimeError(
            "No evaluable consecutive failure pairs in cascades.jsonl. "
            "Run cascade with settings that generate at least one multi-stage cascade."
        )

    rng = np.random.default_rng(seed)
    matrix_cache = {}
    hit, random_hit, denom, missing, nseq = 0, 0, 0, 0, 0
    precision_per_sequence = []
    processed_transitions = 0
    started = time.monotonic()
    last_report_time = started
    last_report_done = 0

    def report_progress(*, force: bool = False, current: str | None = None):
        """Emit a durable, newline-terminated progress line for PyCharm logs."""
        nonlocal last_report_time, last_report_done
        now = time.monotonic()
        if not force:
            count_due = (progress_every > 0 and
                         processed_transitions - last_report_done >= progress_every)
            time_due = now - last_report_time >= progress_seconds
            if not (count_due or time_due or processed_transitions >= total_transitions):
                return

        elapsed = now - started
        rate = processed_transitions / elapsed if elapsed > 0 else 0.0
        remaining = total_transitions - processed_transitions
        eta = remaining / rate if rate > 0 else float("nan")
        percent = 100.0 * processed_transitions / total_transitions
        message = (
            f"[evaluate] Progress {percent:6.2f}% | "
            f"transitions {processed_transitions:,}/{total_transitions:,} | "
            f"sequences {nseq:,}/{total_sequences:,} | "
            f"evaluated={denom:,} | missing B={missing:,} | "
            f"speed={rate:.1f} trans/s | "
            f"elapsed={_format_duration(elapsed)} | ETA={_format_duration(eta)}"
        )
        if current:
            message += f" | current: {current}"
        print(message, flush=True)
        last_report_time = now
        last_report_done = processed_transitions

    report_progress(force=True, current="initializing")
    with traces.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            failure = [int(v) for v in item["failures"]]
            if len(failure) < 2:
                continue

            nseq += 1
            local_hits = 0
            local_checks = 0
            for idx in range(1, len(failure)):
                history = failure[:idx]
                next_actual = failure[idx]
                recent = history[-1]
                current = (f"sequence {nseq}/{total_sequences}, "
                           f"transition {idx}/{len(failure) - 1}, "
                           f"trace line {line_number}")
                # This update happens before the potentially expensive C-Path
                # calculation, so the last visible message identifies the work
                # currently in progress if one transition takes a long time.
                # Always show the first active transition immediately; this is
                # especially useful if the very first C-Path search is slow.
                report_progress(
                    force=(processed_transitions == 0 and nseq == 1 and idx == 1),
                    current=current,
                )

                if recent not in matrix_cache:
                    fp = base / f"causal_B_anomaly_F{recent:04d}.csv"
                    matrix_cache[recent] = (
                        read_square_matrix(fp, n) if fp.exists() else None
                    )
                B = matrix_cache[recent]
                if B is None:
                    missing += 1
                    processed_transitions += 1
                    report_progress(current=current)
                    continue

                predicted, scores = cpath_predict(
                    B, history, top_fraction=fraction,
                    max_hops=hops, edge_threshold=edge_threshold
                )
                pool = np.setdiff1d(np.arange(n), np.array(history, int))
                rand_count = min(len(pool), max(1, int(np.ceil(n * fraction))))
                random_pred = rng.choice(pool, size=rand_count, replace=False)
                hit += int(next_actual in predicted)
                random_hit += int(next_actual in random_pred)
                denom += 1
                local_hits += int(next_actual in predicted)
                local_checks += 1
                processed_transitions += 1
                report_progress(current=current)

            if local_checks:
                precision_per_sequence.append(local_hits / local_checks)

    if denom == 0:
        raise RuntimeError(
            "No evaluable consecutive failure pairs. Either no >=2-stage cascade "
            "occurred or B files are missing."
        )

    report = {
        "metric": "P1 next-stage hit@ceil(kappa*N) over evaluable transitions",
        "mask": mask, "kappa": fraction, "max_hops": hops,
        "n_sequences_with_len>=2": nseq,
        "evaluated_transitions": denom,
        "missing_B_transitions": missing,
        "micro_hit_rate": hit / denom,
        "mean_sequence_precision": float(np.mean(precision_per_sequence)),
        "random_hit_rate_single_seed": random_hit / denom,
        "random_seed": seed,
        "interpretation": "C-Path scores are influence proxies, not calibrated failure probabilities",
        "warning": "Full P2/CCI and exact Murty cyclic model candidate search NOT implemented"
    }
    save_json(outdir / f"evaluation_mask_{mask:g}.json", report)
    report_progress(force=True, current="finished")
    print(f"[evaluate] Completed: {denom:,} transitions, "
          f"C-Path hit={hit/denom:.4f}, "
          f"random hit={random_hit/denom:.4f}, missing B={missing}",
          flush=True)
    print(f"[evaluate] Report saved: {outdir / f'evaluation_mask_{mask:g}.json'}",
          flush=True)
    return report


def evaluate_kappa_sweep(outdir: Path, *, mask: float = 0.5,
                         fractions=(0.1, 0.2, 0.3, 0.4, 0.5),
                         hops: int = 3, edge_threshold: float = 1e-5,
                         seed: int = 2025, progress_every: int = 500,
                         progress_seconds: float = 2.0):
    """Evaluate several kappa values in one pass and save non-overwriting reports.

    C-Path scores are calculated once per transition. For each kappa, the
    requested top-k candidates are selected from the same ranked list. The
    random baseline is candidate-count-matched to the actual C-Path candidate
    set, so it does not receive more guesses when C-Path has fewer than the
    requested number of nonzero candidates.
    """
    fractions = sorted({float(x) for x in fractions})
    if not fractions or any(not 0.0 < x <= 1.0 for x in fractions):
        raise ValueError("all kappa values must be in (0, 1]")
    if progress_every < 0:
        raise ValueError("progress_every must be >= 0")
    if progress_seconds <= 0:
        raise ValueError("progress_seconds must be > 0")

    meta = load_json(outdir / "grid_metadata.json")
    n = int(meta["n_line"])
    base = outdir / "causal_results_csv" / f"mask_{mask:g}"
    traces = outdir / "test_cascade_data" / "cascades.jsonl"
    if not traces.exists():
        raise FileNotFoundError(f"{traces} not found; run cascade first")

    file_size = max(1, traces.stat().st_size)
    print(f"[sweep] mask={mask:g}; kappas={fractions}; input={traces} "
          f"({file_size / (1024 * 1024):.1f} MiB)", flush=True)
    print("[sweep] Scanning cascade file to estimate workload...", flush=True)

    scan_started = time.monotonic()
    last_scan_report = scan_started
    last_scan_bytes = 0
    bytes_scanned = 0
    line_count = total_sequences = total_transitions = 0
    with traces.open("r", encoding="utf-8") as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            line_count += 1
            bytes_scanned += len(line.encode("utf-8"))
            if line.strip():
                item = json.loads(line)
                failures = item.get("failures", [])
                if len(failures) >= 2:
                    total_sequences += 1
                    total_transitions += len(failures) - 1
            now = time.monotonic()
            if (now - last_scan_report >= progress_seconds or
                    bytes_scanned - last_scan_bytes >= max(1_048_576, file_size * 0.1)):
                pct = min(100.0, 100.0 * bytes_scanned / file_size)
                print(f"[sweep] Scan {pct:5.1f}% | lines={line_count:,} | "
                      f"sequences={total_sequences:,} | transitions={total_transitions:,}",
                      flush=True)
                last_scan_report, last_scan_bytes = now, bytes_scanned

    print(f"[sweep] Scan complete: {total_sequences:,} sequences, "
          f"{total_transitions:,} candidate transitions.", flush=True)
    if total_transitions == 0:
        raise RuntimeError("No multi-stage cascade transitions found in cascades.jsonl")

    stats = {
        k: {
            "hit": 0, "random_hit": 0, "denom": 0, "missing": 0,
            "sequence_precision": [], "predicted_candidates": 0,
            "requested_candidates": 0, "random_candidates": 0,
            "zero_candidate_transitions": 0,
        }
        for k in fractions
    }
    rng = np.random.default_rng(seed)
    matrix_cache = {}
    processed_transitions = 0
    nseq = 0
    started = time.monotonic()
    last_report_time = started
    last_report_done = 0

    def report_progress(*, force=False, current=None):
        nonlocal last_report_time, last_report_done
        now = time.monotonic()
        if not force:
            count_due = progress_every > 0 and processed_transitions - last_report_done >= progress_every
            time_due = now - last_report_time >= progress_seconds
            if not (count_due or time_due or processed_transitions >= total_transitions):
                return
        elapsed = now - started
        rate = processed_transitions / elapsed if elapsed > 0 else 0.0
        remaining = total_transitions - processed_transitions
        eta = remaining / rate if rate > 0 else float("nan")
        pct = 100.0 * processed_transitions / total_transitions
        msg = (f"[sweep] Progress {pct:6.2f}% | transitions "
               f"{processed_transitions:,}/{total_transitions:,} | "
               f"sequences {nseq:,}/{total_sequences:,} | "
               f"speed={rate:.1f} trans/s | elapsed={_format_duration(elapsed)} | "
               f"ETA={_format_duration(eta)}")
        if current:
            msg += f" | current: {current}"
        print(msg, flush=True)
        last_report_time, last_report_done = now, processed_transitions

    report_progress(force=True, current="initializing")
    with traces.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            failure = [int(v) for v in item.get("failures", [])]
            if len(failure) < 2:
                continue
            nseq += 1
            local = {k: [0, 0] for k in fractions}  # hits, evaluated checks
            for idx in range(1, len(failure)):
                history = failure[:idx]
                next_actual = failure[idx]
                recent = history[-1]
                current = (f"sequence {nseq}/{total_sequences}, transition "
                           f"{idx}/{len(failure)-1}, trace line {line_number}")
                report_progress(
                    force=(processed_transitions == 0 and nseq == 1 and idx == 1),
                    current=current,
                )
                if recent not in matrix_cache:
                    fp = base / f"causal_B_anomaly_F{recent:04d}.csv"
                    matrix_cache[recent] = read_square_matrix(fp, n) if fp.exists() else None
                B = matrix_cache[recent]
                if B is None:
                    for k in fractions:
                        stats[k]["missing"] += 1
                    processed_transitions += 1
                    report_progress(current=current)
                    continue

                # Compute one ranked causal candidate list and reuse it for all kappas.
                ranked_candidates, _scores = cpath_predict(
                    B, history, top_fraction=1.0,
                    max_hops=hops, edge_threshold=edge_threshold
                )
                pool = np.setdiff1d(np.arange(n), np.asarray(history, dtype=int))
                random_order = rng.permutation(pool)
                for k in fractions:
                    requested_count = max(1, int(np.ceil(n * k)))
                    predicted = ranked_candidates[:requested_count]
                    # Fair baseline: match the actual number of C-Path candidates.
                    random_count = min(len(pool), len(predicted))
                    random_pred = random_order[:random_count]
                    st = stats[k]
                    st["hit"] += int(next_actual in predicted)
                    st["random_hit"] += int(next_actual in random_pred)
                    st["denom"] += 1
                    st["predicted_candidates"] += len(predicted)
                    st["requested_candidates"] += requested_count
                    st["random_candidates"] += random_count
                    if not predicted:
                        st["zero_candidate_transitions"] += 1
                    local[k][0] += int(next_actual in predicted)
                    local[k][1] += 1
                processed_transitions += 1
                report_progress(current=current)

            for k in fractions:
                if local[k][1]:
                    stats[k]["sequence_precision"].append(local[k][0] / local[k][1])

    reports = []
    for k in fractions:
        st = stats[k]
        denom = st["denom"]
        if denom == 0:
            raise RuntimeError("No evaluable transitions: required B matrices may be missing")
        report = {
            "metric": "P1 next-stage hit@ceil(kappa*N) over evaluable transitions",
            "mask": mask, "kappa": k, "max_hops": hops,
            "n_sequences_with_len>=2": nseq,
            "evaluated_transitions": denom,
            "missing_B_transitions": st["missing"],
            "micro_hit_rate": st["hit"] / denom,
            "mean_sequence_precision": float(np.mean(st["sequence_precision"])),
            "random_hit_rate_candidate_matched": st["random_hit"] / denom,
            "mean_predicted_candidates": st["predicted_candidates"] / denom,
            "mean_requested_candidates": st["requested_candidates"] / denom,
            "mean_random_candidates": st["random_candidates"] / denom,
            "zero_candidate_transitions": st["zero_candidate_transitions"],
            "random_seed": seed,
            "random_baseline": "uniform random subset matched to actual C-Path candidate count; nested prefixes across kappa",
            "interpretation": "C-Path scores are influence proxies, not calibrated failure probabilities",
            "warning": "Full P2/CCI and exact Murty cyclic model candidate search NOT implemented",
        }
        report_path = outdir / f"evaluation_mask_{mask:g}_kappa_{k:g}.json"
        save_json(report_path, report)
        reports.append(report)
        print(f"[sweep] kappa={k:g}: C-Path hit={report['micro_hit_rate']:.4f}, "
              f"candidate-matched random={report['random_hit_rate_candidate_matched']:.4f}, "
              f"mean candidates={report['mean_predicted_candidates']:.2f}; "
              f"saved {report_path}", flush=True)

    summary = {
        "mask": mask,
        "kappas": fractions,
        "max_hops": hops,
        "edge_threshold": edge_threshold,
        "random_seed": seed,
        "evaluated_transitions": reports[0]["evaluated_transitions"],
        "results": reports,
    }
    summary_json = outdir / f"evaluation_sweep_mask_{mask:g}.json"
    summary_csv = outdir / f"evaluation_sweep_mask_{mask:g}.csv"
    save_json(summary_json, summary)
    csv_fields = ["mask", "kappa", "evaluated_transitions", "missing_B_transitions",
                  "micro_hit_rate", "mean_sequence_precision",
                  "random_hit_rate_candidate_matched", "mean_predicted_candidates",
                  "mean_requested_candidates", "mean_random_candidates",
                  "zero_candidate_transitions"]
    import csv
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for report in reports:
            writer.writerow({field: report.get(field) for field in csv_fields})

    plot_path = outdir / f"evaluation_sweep_mask_{mask:g}.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = [r["kappa"] for r in reports]
        y_cpath = [100 * r["micro_hit_rate"] for r in reports]
        y_random = [100 * r["random_hit_rate_candidate_matched"] for r in reports]
        plt.figure(figsize=(7.5, 5.0))
        plt.plot(x, y_cpath, marker="o", linewidth=2, label="C-Path")
        plt.plot(x, y_random, marker="s", linewidth=2, label="Candidate-matched random")
        plt.xlabel("Kappa (candidate fraction)")
        plt.ylabel("Next-stage hit rate (%)")
        plt.title(f"C-Path sensitivity to kappa (mask={mask:g})")
        plt.xticks(x)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, dpi=180)
        plt.close()
        print(f"[sweep] Plot saved: {plot_path}", flush=True)
    except Exception as exc:
        print(f"[sweep] Plot skipped ({exc}); CSV/JSON reports were saved.", flush=True)

    report_progress(force=True, current="finished")
    print(f"[sweep] Summary CSV: {summary_csv}", flush=True)
    print(f"[sweep] Summary JSON: {summary_json}", flush=True)
    return summary
