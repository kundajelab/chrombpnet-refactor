#!/usr/bin/env python
"""Section 5's reproducibility again, in the confident part of each region.

A reader's question (blog 2026-015, Section 5): "Did you try limiting your
correlation comparison to just the center (e.g. 400 bp) of each region, where
the main peak is? In my experience, the main source of lack of
reproducibility is in the background regions -- the more confident
contribution scores (e.g. anything above 0.005) are much more consistent.
When I've compared folds across a single model in this way, I get close to
0.9."

    python run_center_summarize.py --root <run tree> --ids <ids.tsv> --out-dir <dir> \
        [--biosamples biosamples.tsv] [--center 400] [--min-score 0.005] \
        [--min-positions 10] [--workers 4] [--results results.tsv] [--contributions contributions.tsv]

The same runs and files as run_summarize.py (whose helpers it imports), read
again; every table keeps the whole window beside the restricted ones, so its
rows can be checked against run_summarize.py's (--results, --contributions:
that check is printed). In any environment with numpy, scipy, h5py and
pyBigWig (the chrombpnet-pytorch env). CPU only.

predictions_center.tsv -- Section 5 (1)
    For each model (the three engines, the retrained original, the original),
    dataset and fold, on its test peaks (coords_peak = 1 in
    model/evaluation/chrombpnet_predictions.h5): the counts Pearson r and the
    profiles' median Jensen-Shannon distance (base 2), over the whole 1,000 bp
    output and over its central --center bp. In the window, counts are
    log(1 + counts in it) -- for a prediction, its total counts times the
    profile's share of the window -- and profiles are renormalized within it.
      versus observed   against the observed signal: each run's own
                        model/auxiliary/data_unstranded.bw; the original's
                        from its model directory (TENSORFLOW_DIR/auxiliary/,
                        any fold's: one file per dataset), else the retrained
                        original's, which is the same file wherever both exist
                        for ATAC and for ENCSR163PKT (not for ENCSR000EOT,
                        whose ENCODE model saw other reads)
      versus original   against the original model's predictions, on the
                        peaks both scored (matched by chromosome and summit;
                        each file's centre offset is found as run_summarize.py
                        finds it)

contributions_center.tsv -- Section 5 (2)
    Two runs' DeepSHAP scores on the same regions (matched by chromosome and
    summit, kept only with identical one-hot sequences). Per region, Pearson r
    over the positions of four subsets of the 2,114 bp input:
      full                 every position: run_summarize.py's comparison
      center<N>            the central N bp (--center)
      confident            positions where either run's projected score has
                           |score| > --min-score (either: a position only one
                           run finds important counts against agreement)
      center<N>_confident  both
    hypothetical: the 4 scores at each kept position; projected: the observed
    base's score. A region with fewer than --min-positions kept positions has
    no r. Per (run, reference, head, kind, subset): the median and mean r over
    regions, how many regions had an r, the mean kept positions per region,
    and pooled_r, one Pearson r over every kept value of every region.
    The pairs (design column):
      stored   the blog's design, where the original's stored genome-wide
               scores still exist (since 2026-11-02 only ENCSR163PKT's): each
               engine, original:seed1 and original_retrained:seed1 against
               original
      seed1    every dataset and fold: each engine and
               original_retrained:seed1 against original:seed1, the original
               model rescored by the original code with seed 1 on the
               engines' regions (run_deepshap_seeds.py). The retrained run
               shares those references; the engines' references are their
               own
      fold     the next fold's model (k+1 mod 5) against this fold's, on the
               regions both scored: the reader's comparison, for
               original:seed1, pytorch, and the stored original where it
               exists
    The engines' profile scores are the original's weighting
    (chrombpnet_nobias.midpoint.profile_scores.h5), as in the blog's figure.

Each dataset and fold's comparisons are cached in <out-dir>/.cache, keyed by
the parameters and the sizes and times of the files read.
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("run_summarize", os.path.join(HERE, "run_summarize.py"))
rs = importlib.util.module_from_spec(_spec)
sys.modules["run_summarize"] = rs
_spec.loader.exec_module(rs)

OUTPUT_LEN = 1000
SEED_RUN = "seed_1"
ENGINE_PROFILE_TAG = "midpoint"


# -- contribution scores --------------------------------------------------------

def _set_paths(root, assay, encid, fold, deeplift_dirs, head):
    """name -> (scores, regions) of every set of one dataset and fold that exists."""
    base = os.path.join(assay, encid, f"fold_{fold}")
    out = {}
    for engine in rs.ENGINES:
        run = os.path.join(root, engine, base)
        scores = os.path.join(run, rs.scores_rel(head, ENGINE_PROFILE_TAG))
        regions = os.path.join(run, f"{rs.SCORES_PREFIX}.interpreted_regions.bed")
        if os.path.isfile(os.path.join(run, "COMPLETED")) and os.path.isfile(scores) and os.path.isfile(regions):
            out[engine] = (scores, regions)
    for name, tree in ((f"{rs.ORIGINAL}:seed1", rs.ORIGINAL), (f"{rs.RETRAINED}:seed1", rs.RETRAINED)):
        seed = os.path.join(root, tree, base, SEED_RUN)
        scores = os.path.join(seed, f"scores.{head}_scores.h5")
        regions = os.path.join(seed, "scores.interpreted_regions.bed")
        if os.path.isfile(os.path.join(seed, "COMPLETED")) and os.path.isfile(scores):
            out[name] = (scores, regions)
    stored_dir = deeplift_dirs.get(head) or ""
    scores = os.path.join(stored_dir, f"{encid}.{head}_scores.h5")
    regions = os.path.join(stored_dir, f"{encid}.interpreted_regions.bed.gz")
    if os.path.isfile(scores) and os.path.isfile(regions):
        out[rs.ORIGINAL] = (scores, regions)
    return out


class ScoreSet:
    """One run's scores: its keys in file order, raw and hyp row-aligned with
    `rows`, and the first row of each key."""

    def __init__(self, scores, regions, keys=None):
        import h5py
        import numpy as np
        try:
            import hdf5plugin  # noqa: F401  (the originals are Blosc-compressed)
        except ImportError:
            pass
        file_keys = rs.region_keys(regions)
        if keys is None:
            with h5py.File(scores, "r") as f:
                self.raw = f["raw/seq"][:]
                self.hyp = f["shap/seq"][:]
            if len(file_keys) != len(self.raw):
                raise ValueError(f"{regions}: {len(file_keys)} regions, {len(self.raw)} score rows")
            self.keys = file_keys
            self.rows = np.arange(len(file_keys))
        else:
            self.raw, self.hyp, rows = rs.load_rows(scores, regions, keys)
            self.keys = list(keys)
            self.rows = np.asarray([-1 if r is None else r for r in rows])
        self.index = {}
        for k, r in zip(self.keys, self.rows.tolist()):
            if r >= 0:
                self.index.setdefault(k, r)


def _position_sums(x, y):
    """Per position, over its values (1 for projected scores, the 4 bases for
    hypothetical): count, sum x, sum y, sum x^2, sum y^2, sum xy, each (n, L)
    float64. x, y: (n, L) or (n, 4, L)."""
    import numpy as np
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if x.ndim == 2:
        return [np.ones_like(x), x, y, x * x, y * y, x * y]
    return [np.full(x[:, 0].shape, x.shape[1], dtype=np.float64), x.sum(1), y.sum(1),
            (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)]


def _rows_r(sums, min_elements):
    """Per-row Pearson r from per-row (count, sx, sy, sxx, syy, sxy)."""
    import numpy as np
    n, sx, sy, sxx, syy, sxy = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    r[n < min_elements] = np.nan
    return r


def _pooled_r(s):
    import math
    n, sx, sy, sxx, syy, sxy = s
    den = (n * sxx - sx * sx) * (n * syy - sy * sy)
    return (n * sxy - sx * sy) / math.sqrt(den) if n > 2 and den > 0 else float("nan")


def compare_sets(a, b, center, min_score, min_positions, chunk=2048):
    """Every subset's metrics of set a (each of its rows, in order) against
    set b (the first row of each key): ({(kind, subset): (r, positions, pooled)},
    n_compared, n_seq_mismatch)."""
    import numpy as np
    pairs = [(i, b.index[k]) for k, i in zip(a.keys, a.rows.tolist()) if i >= 0 and k in b.index]
    subsets = ("full", f"center{center}", "confident", f"center{center}_confident")
    acc = {(kind, s): ([], [], np.zeros(6)) for kind in rs.KINDS for s in subsets}
    mismatched = 0
    for lo in range(0, len(pairs), chunk):
        ia = np.asarray([i for i, _ in pairs[lo:lo + chunk]])
        ib = np.asarray([j for _, j in pairs[lo:lo + chunk]])
        ra, rb = a.raw[ia], b.raw[ib]
        same = (ra == rb).all(axis=(1, 2))
        mismatched += int((~same).sum())
        ra, rb = ra[same], rb[same]
        ha = a.hyp[ia][same].astype(np.float32)
        hb = b.hyp[ib][same].astype(np.float32)
        n, _, length = ha.shape
        if not n:
            continue
        pa, pb = (ha * ra).sum(1), (hb * rb).sum(1)
        mid = length // 2
        lo, hi = mid - center // 2, mid + center // 2
        confident = (np.abs(pa) > min_score) | (np.abs(pb) > min_score)
        for kind in rs.KINDS:
            per = 1 if kind == "projected" else 4
            sums = _position_sums(pa, pb) if kind == "projected" else _position_sums(ha, hb)
            in_center_conf = confident[:, lo:hi]
            per_subset = {
                "full": [s.sum(1) for s in sums],
                f"center{center}": [s[:, lo:hi].sum(1) for s in sums],
                "confident": [(s * confident).sum(1) for s in sums],
                f"center{center}_confident": [(s[:, lo:hi] * in_center_conf).sum(1) for s in sums],
            }
            for subset, row_sums in per_subset.items():
                r = _rows_r(row_sums, min_positions * per)
                rs_list, pos_list, pooled = acc[(kind, subset)]
                rs_list.append(r)
                pos_list.append(row_sums[0] / per)
                pooled += np.array([s.sum() for s in row_sums])
            del sums, per_subset
    return acc, len(pairs) - mismatched, mismatched


def _summarize(acc):
    import numpy as np
    out = {}
    for key, (r_list, pos_list, sums) in acc.items():
        r = np.concatenate(r_list) if r_list else np.full(1, np.nan)
        pos = np.concatenate(pos_list) if pos_list else np.zeros(1)
        finite = np.isfinite(r)
        out[key] = (int(finite.sum()), float(pos.mean()),
                    float(np.nanmedian(r)) if finite.any() else float("nan"),
                    float(np.nanmean(r)) if finite.any() else float("nan"), _pooled_r(sums))
    return out


def contributions_job(job):
    """One dataset and fold: every pair of every design. Returns rows and notes."""
    p = job["params"]
    rows, notes = [], []
    meta = (job["assay"], job["biosample"], job["encid"], job["fold"])
    for head in rs.HEADS:
        here = _set_paths(job["root"], job["assay"], job["encid"], job["fold"], job["deeplift_dirs"], head)
        nxt = _set_paths(job["root"], job["assay"], job["encid"], job["next_fold"], job["next_deeplift_dirs"], head) \
            if job["next_fold"] is not None else {}
        pairs = []                                   # (design, a name, b name)
        if rs.ORIGINAL in here:
            pairs += [("stored", n, rs.ORIGINAL) for n in
                      list(rs.ENGINES) + [f"{rs.ORIGINAL}:seed1", f"{rs.RETRAINED}:seed1"] if n in here]
        else:
            notes.append(f"{job['encid']} fold {job['fold']} {head}: no stored original scores")
        seed = f"{rs.ORIGINAL}:seed1"
        if seed in here:
            pairs += [("seed1", n, seed) for n in list(rs.ENGINES) + [f"{rs.RETRAINED}:seed1"] if n in here]
        for n in (seed, "pytorch", rs.ORIGINAL):
            if n in here and n in nxt:
                pairs.append(("fold", f"{n}@fold{job['next_fold']}", n))
        if not pairs:
            continue
        sets = {}

        def get(name):
            if name not in sets:
                if "@fold" in name:
                    base, _ = name.split("@fold")
                    scores, regions = nxt[base]
                else:
                    scores, regions = here[name]
                if name.split("@")[0] == rs.ORIGINAL:
                    # Genome-wide: read only the rows the other sets score.
                    wanted, seen = [], set()
                    for n in here:
                        if n != rs.ORIGINAL:
                            for k in rs.region_keys(here[n][1]):
                                if k not in seen:
                                    seen.add(k)
                                    wanted.append(k)
                    sets[name] = ScoreSet(scores, regions, keys=wanted)
                else:
                    sets[name] = ScoreSet(scores, regions)
            return sets[name]

        for design, a_name, b_name in pairs:
            a, b = get(a_name), get(b_name)
            acc, n_compared, n_mismatch = compare_sets(a, b, p["center"], p["min_score"], p["min_positions"])
            for (kind, subset), (n_r, mean_pos, r_med, r_mean, pooled) in sorted(_summarize(acc).items()):
                rows.append((a_name, b_name, design) + meta + (head, kind, subset, n_compared, n_mismatch,
                                                              n_r, round(mean_pos, 1), r_med, r_mean, pooled))
        del sets
    return rows, notes


# -- predictions ----------------------------------------------------------------

def _read_predictions(path):
    import h5py
    import numpy as np
    with h5py.File(path, "r") as f:
        chrom = [c.decode() if isinstance(c, bytes) else str(c) for c in f["coords/coords_chrom"][:]]
        center = f["coords/coords_center"][:].astype(np.int64)
        peak = f["coords/coords_peak"][:].astype(bool) if "coords/coords_peak" in f else np.ones(len(chrom), bool)
        logcounts = np.asarray(f["predictions/logcounts"][:], dtype=np.float64).reshape(-1)
        profs = np.asarray(f["predictions/profs"][:], dtype=np.float64)
    return chrom, center, peak, logcounts, profs


def _summit_offset(chrom, center, peak, summits):
    """The rs.CENTER_OFFSETS offset putting the most peak rows on a summit of `summits`."""
    best, best_n = 0, -1
    rows = [(c, x) for c, x, p in zip(chrom, center.tolist(), peak.tolist()) if p]
    for offset in rs.CENTER_OFFSETS:
        n = sum((c, x + offset) in summits for c, x in rows)
        if n > best_n:
            best, best_n = offset, n
    return best, best_n, len(rows)


def _observed(bigwig, chrom, summit):
    import numpy as np
    import pyBigWig
    half = OUTPUT_LEN // 2
    out = np.zeros((len(chrom), OUTPUT_LEN), dtype=np.float32)
    bw = pyBigWig.open(bigwig)
    try:
        sizes = bw.chroms()
        for i, (c, s) in enumerate(zip(chrom, summit)):
            lo, hi = s - half, s + half
            if c in sizes and lo >= 0 and hi <= sizes[c]:
                out[i] = np.nan_to_num(np.asarray(bw.values(c, int(lo), int(hi)), dtype=np.float32))
            else:
                out[i] = np.nan
    finally:
        bw.close()
    return out


def _window(profs, logcounts, window):
    """(log(1 + predicted counts in the window), the window's renormalized profile)."""
    import numpy as np
    if window >= OUTPUT_LEN:
        return logcounts, profs
    lo = (OUTPUT_LEN - window) // 2
    part = profs[:, lo:lo + window]
    share = part.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log1p(np.clip(np.expm1(logcounts), 0, None) * share), part / share[:, None]


def _obs_window(obs, window):
    import numpy as np
    lo = (OUTPUT_LEN - window) // 2 if window < OUTPUT_LEN else 0
    part = obs[:, lo:lo + window] if window < OUTPUT_LEN else obs
    total = part.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = part / total[:, None]
    prof[~(total > 0)] = np.nan
    return np.log1p(total), prof


def _counts_r(x, y):
    import numpy as np
    keep = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[keep], y[keep])[0, 1]) if keep.sum() > 2 else float("nan"), int(keep.sum())


def _median_jsd(p, q):
    import numpy as np
    from scipy.spatial.distance import jensenshannon
    keep = np.isfinite(p).all(1) & np.isfinite(q).all(1)
    if not keep.any():
        return float("nan")
    return float(np.median(jensenshannon(p[keep], q[keep], axis=1, base=2)))


def predictions_job(job):
    """One dataset and fold: each model against the observed signal and against
    the original, over the whole output and its centre. Returns rows and notes."""
    import numpy as np
    p = job["params"]
    windows = (("full", OUTPUT_LEN), (f"center{p['center']}", p["center"]))
    meta = (job["assay"], job["biosample"], job["encid"], job["fold"])
    rows, notes, models = [], [], {}
    for name, (preds, peaks_bed, bigwig) in job["models"].items():
        if not (preds and os.path.isfile(preds)):
            notes.append(f"{job['encid']} fold {job['fold']}: no predictions for {name}")
            continue
        try:
            chrom, center, peak, logcounts, profs = _read_predictions(preds)
        except (OSError, KeyError) as error:   # e.g. ENCSR337UIU fold 0's original: truncated
            notes.append(f"{job['encid']} fold {job['fold']}: cannot read {name}'s predictions ({error})")
            continue
        summits = set(rs.region_keys(peaks_bed)) if peaks_bed and os.path.isfile(peaks_bed) else None
        if summits is None:
            summits = job["reference_summits"]
        offset, n_on, n_peaks = _summit_offset(chrom, center, peak, summits)
        keep = np.flatnonzero(peak)
        summit = center[keep] + offset
        models[name] = {"keys": list(zip([chrom[i] for i in keep], summit.tolist())),
                        "logcounts": logcounts[keep], "profs": profs[keep]}
        if n_on < 0.9 * n_peaks:
            notes.append(f"{job['encid']} fold {job['fold']} {name}: only {n_on} of {n_peaks} peaks on a summit "
                         f"(offset {offset})")
        if bigwig and os.path.isfile(bigwig):
            obs = _observed(bigwig, [chrom[i] for i in keep], summit.tolist())
            for label, width in windows:
                pred_lc, pred_prof = _window(profs[keep], logcounts[keep], width)
                obs_lc, obs_prof = _obs_window(obs, width)
                r, n = _counts_r(pred_lc, obs_lc)
                rows.append((name, "observed") + meta + (label, n, r, _median_jsd(obs_prof, pred_prof),
                                                         job["bigwig_note"].get(name, "own")))
            del obs
        else:
            notes.append(f"{job['encid']} fold {job['fold']}: no observed bigWig for {name}")
    ref = models.get(rs.ORIGINAL)
    if ref is not None:
        index = {}
        for i, k in enumerate(ref["keys"]):
            index.setdefault(k, i)
        for name, m in models.items():
            if name == rs.ORIGINAL:
                continue
            pairs = [(i, index[k]) for i, k in enumerate(m["keys"]) if k in index]
            if len(pairs) < 3:
                notes.append(f"{job['encid']} fold {job['fold']}: {name} shares no peaks with the original")
                continue
            ia, ib = map(np.asarray, zip(*pairs))
            for label, width in windows:
                lc_a, prof_a = _window(m["profs"][ia], m["logcounts"][ia], width)
                lc_b, prof_b = _window(ref["profs"][ib], ref["logcounts"][ib], width)
                r, n = _counts_r(lc_a, lc_b)
                rows.append((name, rs.ORIGINAL) + meta + (label, n, r, _median_jsd(prof_a, prof_b), ""))
    return rows, notes


# -- driver ---------------------------------------------------------------------

def _cached(kind, job, inputs, cache_dir, run):
    key = {"version": 1, "params": job["params"], "inputs": rs.signature([p for p in inputs if os.path.isfile(p)])}
    path = os.path.join(cache_dir, f"{job['assay']}_{job['encid']}_fold{job['fold']}.{kind}.json")
    try:
        with open(path) as fh:
            cached = json.load(fh)
        if cached.get("key") == key:
            return [tuple(r) for r in cached["rows"]], cached["notes"], True
    except (OSError, ValueError):
        pass
    rows, notes = run(job)
    os.makedirs(cache_dir, exist_ok=True)
    with open(path + ".partial", "w") as fh:
        json.dump({"key": key, "rows": rows, "notes": notes}, fh)
    os.replace(path + ".partial", path)
    return rows, notes, False


def _contrib_inputs(job):
    out = []
    for head in rs.HEADS:
        for fold, dirs in ((job["fold"], job["deeplift_dirs"]), (job["next_fold"], job["next_deeplift_dirs"])):
            if fold is not None:
                for scores, regions in _set_paths(job["root"], job["assay"], job["encid"], fold, dirs, head).values():
                    out += [scores, regions]
    return out


def run_contributions(job):
    return _cached("contributions", job, _contrib_inputs(job), job["cache_dir"], contributions_job)


def run_predictions(job):
    inputs = [x for m in job["models"].values() for x in m if x]
    return _cached("predictions", job, inputs, job["cache_dir"], predictions_job)


def _mean(values):
    import math
    values = [v for v in values if isinstance(v, float) and not math.isnan(v)]
    return sum(values) / len(values) if values else float("nan")


def summary(pred_rows, contrib_rows, center, out):
    from collections import defaultdict
    lines = []
    lines.append("Predictions on test peaks (mean over datasets and folds; 1 - JSD, base 2):")
    agg = defaultdict(list)
    for name, versus, _, _, _, _, window, _, r, jsd, _ in pred_rows:
        agg[(versus, name, window)].append((r, jsd))
    for versus in ("observed", rs.ORIGINAL):
        lines.append(f"  versus {versus}:" + ("" if versus == "observed" else "  (agreement with the original model's predictions)"))
        lines.append(f"    {'model':22s} {'counts r full':>14s} {'center':>8s} {'1-JSD full':>11s} {'center':>8s}   n")
        for name in list(rs.ENGINES) + [rs.RETRAINED, rs.ORIGINAL]:
            full = agg.get((versus, name, "full"), [])
            cen = agg.get((versus, name, f"center{center}"), [])
            if not full:
                continue
            lines.append(f"    {name:22s} {_mean([r for r, _ in full]):14.3f} {_mean([r for r, _ in cen]):8.3f} "
                         f"{1 - _mean([j for _, j in full]):11.3f} {1 - _mean([j for _, j in cen]):8.3f}   {len(full)}")
    lines.append("")
    lines.append("DeepSHAP agreement: per-region median Pearson r, averaged over counts/profile x hypothetical/projected")
    lines.append("and over datasets and folds, as the blog's numbers are; pooled r in brackets (one r over every kept value):")
    subsets = ("full", f"center{center}", "confident", f"center{center}_confident")
    agg = defaultdict(list)
    for row in contrib_rows:
        a, b, design = row[0], row[1], row[2]
        subset, r_med, pooled = row[9], row[14], row[16]
        agg[(design, a.split("@")[0], b, subset)].append((r_med, pooled))
        agg[(design, a.split("@")[0], b, subset, "positions")].append((row[13], None))
    for design in ("stored", "seed1", "fold"):
        keys = sorted({(k[1], k[2]) for k in agg if k[0] == design and len(k) == 4})
        if not keys:
            continue
        lines.append(f"  design {design}:")
        lines.append(f"    {'run':28s} {'reference':16s} " + " ".join(f"{s:>22s}" for s in subsets) + "   n")
        for a, b in keys:
            cells, n = [], 0
            for s in subsets:
                vals = agg.get((design, a, b, s), [])
                n = max(n, len(vals))
                cells.append(f"{_mean([v for v, _ in vals]):.3f} [{_mean([p for _, p in vals]):.3f}]")
            lines.append(f"    {a:28s} {b:16s} " + " ".join(f"{c:>22s}" for c in cells) + f"   {n // 4}")
    lines.append("  mean kept positions per region (of 2114), confident subsets: " + ", ".join(
        f"{s}: {_mean([v for k, vs in agg.items() if len(k) == 5 and k[3] == s for v, _ in vs]):.0f}"
        for s in ("confident", f"center{center}_confident")))
    text = "\n".join(lines)
    with open(out, "w") as fh:
        fh.write(text + "\n")
    print(text)


def _check(pred_rows, contrib_rows, results, contributions):
    """Whole-window rows against run_summarize.py's tables."""
    import csv
    msgs = []
    if results and os.path.isfile(results):
        ref = {}
        for r in csv.DictReader(open(results), delimiter="\t"):
            if r["source"] == "own" and r["subset"] == "peaks" and r["metric"] in ("pearsonr", "median_jsd"):
                ref[(r["engine"], r["encid"], r["fold"], r["metric"])] = float(r["value"])
        dr, dj = [], []
        for name, versus, _, _, encid, fold, window, _, cr, jsd, _ in pred_rows:
            if versus == "observed" and window == "full":
                if (name, encid, str(fold), "pearsonr") in ref:
                    dr.append(abs(cr - ref[(name, encid, str(fold), "pearsonr")]))
                if (name, encid, str(fold), "median_jsd") in ref:
                    dj.append(jsd - ref[(name, encid, str(fold), "median_jsd")])
        if dr:
            msgs.append(f"predictions, full window vs results.tsv: counts r |diff| mean {_mean(dr):.4f} max {max(dr):.4f}; "
                        f"median JSD diff mean {_mean(dj):+.4f} (n {len(dr)})")
    if contributions and os.path.isfile(contributions):
        ref = {}
        for r in csv.DictReader(open(contributions), delimiter="\t"):
            ref[(r["engine"], r["reference"], r["encid"], r["fold"], r["head"], r["kind"])] = float(r["pearsonr_median"])
        diffs = []
        for row in contrib_rows:
            a, b, design, _, _, encid, fold, head, kind, subset = row[:10]
            if subset == "full" and (a, b, encid, str(fold), head, kind) in ref:
                diffs.append(abs(row[14] - ref[(a, b, encid, str(fold), head, kind)]))
        if diffs:
            msgs.append(f"contributions, full window vs contributions.tsv: median r |diff| mean {_mean(diffs):.6f} "
                        f"max {max(diffs):.6f} (n {len(diffs)})")
    for m in msgs:
        print("# check: " + m, file=sys.stderr)
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--biosamples", default=None)
    ap.add_argument("--center", type=int, default=400, help="central window, bp (default 400)")
    ap.add_argument("--min-score", type=float, default=0.005,
                    help="|projected score| above which a position is confident (default 0.005)")
    ap.add_argument("--min-positions", type=int, default=10,
                    help="fewest kept positions for a region's r (default 10)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--results", default=None, help="run_summarize.py's results.tsv, to check the full-window rows")
    ap.add_argument("--contributions", default=None, help="run_summarize.py's contributions.tsv, likewise")
    ap.add_argument("--no-predictions", action="store_true")
    ap.add_argument("--no-contributions", action="store_true")
    args = ap.parse_args(argv)
    params = {"center": args.center, "min_score": args.min_score, "min_positions": args.min_positions}
    cache_dir = os.path.join(args.out_dir, ".cache")
    biosamples = rs.load_biosamples(args.biosamples) if args.biosamples else {}
    rows = rs.ids_rows(args.ids)
    by_fold = {(encid, str(fold)): dirs for _, encid, fold, _, dirs in rows}
    folds_of = {}
    for _, encid, fold, _, _ in rows:
        folds_of.setdefault(encid, []).append(int(fold))
    # The original's observed bigWig, one per dataset: any fold's model directory.
    tf_bigwig = {}
    for _, encid, _, tf_dir, _ in rows:
        p = os.path.join(tf_dir or "", "auxiliary/data_unstranded.bw")
        if tf_dir and os.path.isfile(p):
            tf_bigwig.setdefault(encid, p)

    contrib_jobs, pred_jobs = [], []
    for assay, encid, fold, tf_dir, dirs in rows:
        biosample = biosamples.get(encid, encid)
        base = os.path.join(args.root, "{tree}", assay, encid, f"fold_{fold}")
        common = {"assay": assay, "biosample": biosample, "encid": encid, "fold": int(fold), "params": params,
                  "root": args.root, "cache_dir": cache_dir}
        order = sorted(folds_of[encid])
        nxt = order[(order.index(int(fold)) + 1) % len(order)] if len(order) > 1 else None
        contrib_jobs.append(dict(common, deeplift_dirs=dirs, next_fold=nxt,
                                 next_deeplift_dirs=by_fold.get((encid, str(nxt)), {})))
        models, note = {}, {}
        for name in list(rs.ENGINES) + [rs.RETRAINED]:
            run = base.format(tree=name)
            models[name] = (os.path.join(run, "model/evaluation/chrombpnet_predictions.h5"),
                            os.path.join(run, "model/auxiliary/filtered.peaks.bed"),
                            os.path.join(run, "model/auxiliary/data_unstranded.bw"))
        tf_preds = rs.first_file(tf_dir, rs.TF_PREDICTIONS) if tf_dir else None
        tf_peaks = next((os.path.join(tf_dir, c) for c in ("auxiliary/filtered.peaks.bed.gz", "auxiliary/filtered.peaks.bed")
                         if tf_dir and os.path.isfile(os.path.join(tf_dir, c))), None)
        if encid in tf_bigwig:
            tf_bw = tf_bigwig[encid]
            note[rs.ORIGINAL] = "original" if os.path.dirname(os.path.dirname(tf_bw)) == os.path.normpath(tf_dir) \
                else "original (another fold's copy)"
        else:
            tf_bw = models[rs.RETRAINED][2]
            note[rs.ORIGINAL] = "retrained original's (same reads unverified)"
        models[rs.ORIGINAL] = (tf_preds, tf_peaks, tf_bw)
        pytorch_peaks = models["pytorch"][1]
        pred_jobs.append(dict(common, models=models, bigwig_note=note,
                              reference_summits=set(rs.region_keys(pytorch_peaks)) if os.path.isfile(pytorch_peaks) else set()))

    os.makedirs(args.out_dir, exist_ok=True)
    pred_rows, contrib_rows = [], []
    work = []
    if not args.no_predictions:
        work += [(run_predictions, j, "predictions") for j in pred_jobs]
    if not args.no_contributions:
        work += [(run_contributions, j, "contributions") for j in contrib_jobs]
    print(f"# {len(work)} jobs, {args.workers} at a time (cache: {cache_dir})", file=sys.stderr)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(fn, job): (job, kind) for fn, job, kind in work}
        for future in concurrent.futures.as_completed(futures):
            job, kind = futures[future]
            try:
                found, notes, cached = future.result()
            except Exception as error:  # noqa: BLE001 -- report and go on
                print(f"#   {kind} {job['encid']} fold {job['fold']}: FAILED: {type(error).__name__}: {error}",
                      file=sys.stderr)
                continue
            for n in notes:
                print(f"#   {n}", file=sys.stderr)
            (pred_rows if kind == "predictions" else contrib_rows).extend(found)
            print(f"#   {kind} {job['encid']} fold {job['fold']}: {len(found)} rows{' (cached)' if cached else ''}",
                  file=sys.stderr)
    order = lambda r: tuple(str(x) for x in r)
    rs.write_tsv(os.path.join(args.out_dir, "predictions_center.tsv"),
                 ["model", "versus", "assay", "biosample", "encid", "fold", "window", "n", "counts_pearsonr",
                  "profile_median_jsd", "observed_bigwig"], sorted(pred_rows, key=order))
    rs.write_tsv(os.path.join(args.out_dir, "contributions_center.tsv"),
                 ["run", "reference", "design", "assay", "biosample", "encid", "fold", "head", "kind", "subset",
                  "n_matched", "n_seq_mismatch", "n_with_r", "mean_positions", "pearsonr_median", "pearsonr_mean",
                  "pooled_r"], sorted(contrib_rows, key=order))
    msgs = _check(pred_rows, contrib_rows, args.results, args.contributions)
    summary(pred_rows, contrib_rows, args.center, os.path.join(args.out_dir, "summary.txt"))
    if msgs:
        with open(os.path.join(args.out_dir, "summary.txt"), "a") as fh:
            fh.write("\n" + "\n".join("check: " + m for m in msgs) + "\n")


if __name__ == "__main__":
    sys.exit(main())
