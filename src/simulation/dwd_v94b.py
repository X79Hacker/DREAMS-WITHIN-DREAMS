"""V94b: read-only statistical audit of V94a observed-history results.

Run beside your V94a output directory. No model imports or retraining.
Positive paired differences favor Fourier (including storage and latency).
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

DEFAULT = "v94a_smoke_20261221_180444_004480"
METHODS = ["fourier", "quadratic", "cubic", "bspline", "distance", "polyline"]
BUDGETS = [120, 256, 512]
METRICS = ["F1", "history_recall", "bytes", "ms"]
LAYOUTS = {
    "road_1d30faf8f877b9b0": ["mi3wxp", "6gnfzw", "nzsicm", "tcbthr"],
    "road_b0b7bb90dec1da10": ["qwy1wx"],
    "road_a035dd05186289f5": ["gwgeti", "ty9s5o", "myoalx", "9m82gw"],
    "road_c81e3f68022cba30": ["whban8", "uj0jgk", "utqife", "jjj8gj", "1w11vs"],
}
LAYOUT = {suffix: layout for layout, suffixes in LAYOUTS.items() for suffix in suffixes}
FILES = ["frames.csv", "episodes.csv", "summary.csv", "protocol.json"]
EK = ["budget", "method", "episode"]
KEY = ["episode", "budget", "frame"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(frames):
    # V94a uses episode MEDIAN latency, not episode mean latency.
    return frames.groupby(EK).agg(
        F1=("F1", "mean"), history_recall=("history_recall", "mean"),
        bytes=("bytes", "mean"), ms=("ms", "median"))


def paired(d, rng, n_boot):
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return dict(n=0, delta=np.nan, ci_low=np.nan, ci_high=np.nan,
                    wins=0, ties=0, losses=0, verdict="No valid pairs")
    samples = d[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975]) if n >= 2 else (np.nan, np.nan)
    wins, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    verdict = ("Supports Fourier" if lo > 0 else "Supports competitor" if hi < 0
               else "Inconclusive" if n >= 2 else "One pair only")
    return dict(n=n, delta=float(d.mean()), ci_low=lo, ci_high=hi,
                wins=wins, ties=n-wins-losses, losses=losses, verdict=verdict)


def compare(e, rng, n_boot):
    rows, details = [], []
    for budget in BUDGETS:
        subset = e[e.budget == budget]
        for metric in METRICS:
            tab = subset.pivot(index="episode", columns="method", values=metric)
            sign = 1 if metric in ("F1", "history_recall") else -1
            for competitor in METHODS[1:]:
                d = sign * (tab["fourier"] - tab[competitor])
                row = paired(d, rng, n_boot)
                unit = "pp" if sign == 1 else "bytes" if metric == "bytes" else "ms"
                rows.append(dict(budget=budget, metric=metric, competitor=competitor,
                                 unit=unit, **row))
                for episode, value in d.items():
                    details.append(dict(budget=budget, metric=metric, competitor=competitor,
                                        episode=episode, delta=value))
    return pd.DataFrame(rows), pd.DataFrame(details)


def audit(source, out, seed, n_boot, expected_episodes=14):
    hashes = {name: digest(source / name) for name in FILES}
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    require(protocol["scope"] == "exploratory observed-history only", "Unexpected scope")
    require(protocol["budgets"] == BUDGETS, "Unexpected protocol budgets")
    require(protocol["curve_selector"] == "matched nominal greedy; not V93a robust refinement",
            "Unexpected selector")
    f = pd.read_csv(source / "frames.csv")
    e = pd.read_csv(source / "episodes.csv")
    require(set(KEY + ["method"] + METRICS) <= set(f), "Missing frame columns")
    require(set(EK + METRICS) <= set(e), "Missing episode columns")
    require(not f.duplicated(KEY + ["method"]).any(), "Duplicate frame keys")
    require(not e.duplicated(EK).any(), "Duplicate episode keys")
    require(set(f.method) == set(METHODS) and set(f.budget) == set(BUDGETS),
            "Unexpected frame methods/budgets")
    require(f.episode.nunique() == expected_episodes, "Unexpected episode count")
    require(f.groupby(KEY).method.nunique().eq(len(METHODS)).all(),
            "Methods are not matched on every frame")
    require(f.groupby(["episode", "frame"]).budget.nunique().eq(len(BUDGETS)).all(),
            "Budgets are not matched on every frame")
    require(f.frame.ge(0).all() and f.frame.mod(1).eq(0).all(), "Invalid frame indices")
    for _, g in f[["episode", "frame"]].drop_duplicates().groupby("episode"):
        require(np.array_equal(np.sort(g.frame), np.arange(len(g))), "Noncontiguous frames")
    require(np.isfinite(f[["bytes", "ms"]]).all().all(), "Invalid bytes or timing")
    require((f.bytes >= 0).all() and f.bytes.mod(1).eq(0).all() and
            (f.bytes <= f.budget).all() and (f.ms >= 0).all(), "Budget or timing violation")
    for metric in ("F1", "history_recall"):
        require(f[metric].dropna().between(0, 100).all(), "Invalid " + metric)
        require(f.groupby(KEY)[metric].count().isin([0, len(METHODS)]).all(),
                "Unmatched missingness: " + metric)
    rebuilt = summarize(f).sort_index()
    saved = e.set_index(EK)[METRICS].sort_index()
    require(rebuilt.index.equals(saved.index), "Frame/episode keys differ")
    require(np.allclose(rebuilt, saved, equal_nan=True, atol=1e-7, rtol=1e-7),
            "Frame/episode aggregates differ")
    summary = rebuilt.groupby(["budget", "method"]).mean().sort_index()
    original = pd.read_csv(source / "summary.csv").set_index(["budget", "method"])
    original = original[METRICS].sort_index()
    require(summary.index.equals(original.index) and
            np.allclose(summary, original, equal_nan=True, atol=1e-7, rtol=1e-7),
            "Saved summary mismatch")
    e = rebuilt.reset_index()
    e["layout"] = e.episode.str.rsplit("_", n=1).str[-1].map(LAYOUT)
    require(e.layout.notna().all(), "Unrecognized episode suffix/layout")
    rng = np.random.default_rng(seed)
    stats, details = compare(e, rng, n_boot)
    # All subsequent writes are to a fresh directory, never the V94a data.
    out.mkdir(parents=True, exist_ok=False)
    stats.to_csv(out / "paired_statistics.csv", index=False)
    details.to_csv(out / "episode_deltas.csv", index=False)
    summary.to_csv(out / "equal_episode_summary.csv")
    f.groupby(["budget", "method"])[METRICS].mean().to_csv(
        out / "frame_weighted_summary.csv")
    e.groupby(["layout", "budget", "method"])[METRICS].agg(["mean", "count"]).to_csv(
        out / "layout_summary.csv")
    # Paired layout-level descriptive sensitivity; four layouts are too few
    # for a strong population-level significance claim.
    layout_deltas = details.assign(layout=details.episode.str.rsplit("_", n=1).str[-1].map(LAYOUT))
    layout_deltas.groupby(["layout", "budget", "metric", "competitor"]).delta.agg(
        ["mean", "count"]).to_csv(out / "layout_deltas.csv")
    f["frame_band"] = pd.cut(f.frame, [-1, 9, 49, 99, 199, np.inf],
                            labels=["1-10", "11-50", "51-100", "101-200", "201+"])
    h = f.groupby(EK + ["frame_band"], observed=True)[METRICS].mean().reset_index()
    h.to_csv(out / "history_by_episode.csv", index=False)
    h.groupby(["budget", "method", "frame_band"], observed=True)[METRICS].agg(
        ["mean", "count"]).to_csv(out / "history_summary.csv")
    hrows = []
    for (budget, band), part in h.groupby(["budget", "frame_band"], observed=True):
        for metric in ("F1", "history_recall"):
            tab = part.pivot(index="episode", columns="method", values=metric)
            for c in METHODS[1:]:
                d = tab["fourier"] - tab[c]
                hrows.append(dict(budget=budget, frame_band=band, metric=metric,
                                  competitor=c, **paired(d, rng, n_boot)))
    pd.DataFrame(hrows).to_csv(out / "history_paired.csv", index=False)
    f.groupby(["budget", "method"]).ms.agg(
        mean="mean", median="median", p95=lambda x: x.quantile(.95),
        p99=lambda x: x.quantile(.99), maximum="max").to_csv(out / "latency.csv")
    f["occupancy"] = 100 * f.bytes / f.budget
    f.groupby(["budget", "method"]).occupancy.agg(["mean", "median", "max"]).to_csv(
        out / "memory_occupancy.csv")
    f.groupby(EK).size().rename("frames").to_csv(out / "frame_counts.csv")
    require(hashes == {name: digest(source / name) for name in FILES},
            "Input files changed during audit")
    meta = dict(source=str(source.resolve()), hashes=hashes, protocol=protocol,
                seed=seed, resamples=n_boot, episodes=int(f.episode.nunique()),
                episode_frames=len(f[["episode", "frame"]].drop_duplicates()),
                frame_method_rows=len(f), notes=[
                    "Positive delta favors Fourier in all metrics.",
                    "F1 and recall differences are percentage points.",
                    "Latency pairing uses episode medians, matching V94a.",
                    "Bootstrap resamples paired episodes; shared layouts may induce dependence.",
                    "95% intervals are pointwise, exploratory and unadjusted for multiple comparisons.",
                    "Undefined historical recall is excluded, never replaced with zero.",
                    "Frame bands have changing episode composition; no causal time-trend claim.",
                    "Storage comparisons concern actual packet bytes under equal caps, not exact matched bytes.",
                    "Observed-history diagnostic, not independent future-view evaluation."
                ])
    (out / "audit.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nV94b | matched episode bootstrap | positive delta favors Fourier")
    print(stats.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nEpisodes: {meta['episodes']} | Recorded episode-frames: {meta['episode_frames']}")
    print(f"Frame-method rows: {len(f)} | Bootstrap resamples: {n_boot}")
    print("PASS: matched keys, byte caps, original episode/summary replay, unchanged inputs")
    print("Intervals are exploratory and unadjusted; shared layouts limit inference.")
    print("Saved", out.resolve())
    return stats


def self_test():
    rng = np.random.default_rng(94)
    r = paired([1, 1, 1], rng, 1000)
    require(r["wins"] == 3 and r["ci_low"] == r["ci_high"] == 1, "Bootstrap test")
    r = paired([0, np.nan, -1], rng, 1000)
    require(r["n"] == 2 and r["ties"] == 1 and r["losses"] == 1, "Missing/tie test")
    # Exercise the actual read-only audit on synthetic files with V94a schema.
    with TemporaryDirectory() as td:
        src = Path(td) / "input"
        src.mkdir()
        rows = []
        for suffix in LAYOUT:
            for budget in BUDGETS:
                for frame in range(4):
                    for j, method in enumerate(METHODS):
                        rows.append(dict(episode="synthetic_" + suffix, budget=budget, frame=frame,
                                         method=method, F1=98-j, history_recall=np.nan if frame==0 else 90-j,
                                         bytes=budget-j, ms=(j+1)*(frame+1)**2))
        f = pd.DataFrame(rows)
        f.to_csv(src / "frames.csv", index=False)
        e = summarize(f)
        e.to_csv(src / "episodes.csv")
        e.groupby(["budget", "method"]).mean().to_csv(src / "summary.csv")
        (src / "protocol.json").write_text(json.dumps(dict(
            scope="exploratory observed-history only", budgets=BUDGETS,
            curve_selector="matched nominal greedy; not V93a robust refinement")), encoding="utf-8")
        stats = audit(src, Path(td) / "output", 94, 1000)
        require(len(stats) == 60 and stats.query("metric == 'F1'").wins.eq(14).all(),
                "Synthetic audit results")
        # A modified saved median must fail the aggregate integrity check.
        e = pd.read_csv(src / "episodes.csv")
        e.loc[0, "ms"] += 1
        e.to_csv(src / "episodes.csv", index=False)
        try:
            audit(src, Path(td) / "bad", 94, 1000)
        except ValueError as exc:
            require("aggregates differ" in str(exc), "Expected aggregate check failure")
        else:
            raise AssertionError("Corrupt aggregate accepted")
    print("SELF-TEST PASS: paired resampling, missing values, full synthetic CSV audit, corrupted aggregate rejection")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(DEFAULT))
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=94)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    require(a.resamples >= 1000, "Use at least 1000 bootstrap resamples")
    out = a.out or Path("v94b_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    audit(a.input, out, a.seed, a.resamples)


if __name__ == "__main__":
    main()
