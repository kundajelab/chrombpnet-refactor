#!/usr/bin/env python3
"""The blog's head-to-head with cherimoya, like for like: what each package's
command costs end to end, how much of it is the model's forward, and how fast
that forward runs for the compute its model needs.

    python summarize_headtohead.py ANALYSIS_DIR [GPU]   # the jobs' OUT_ROOT; GPU: NVIDIA-L40S_cuda-89

The packages run different models: chrombpnet's full model (bias model and main
tower, the original's and chrombpnet-refactor's alike) needs about ten times
the multiply-accumulates per sequence of cherimoya's CATv1 model, so their
commands' times alone compare the models as much as the software. This splits
each command into its forward over the 20,000 peaks and everything around it
(start-up, imports, model load and kernel compiling, reading the sequences and
the observed signal, the metrics), and states each forward's rate in TFLOP/s.

Every number comes from a job already run, by run tag (medians over every fold
and round in it):
  <GPU>_headtohead-fast   both chrombpnet packages' `pred_bw`, the full model, no
                          files written (run_headtohead.sh: orig_predict,
                          ref_predict, ref_predict_fast)
  <GPU>_headtohead        their attributions (orig_attr, ref_attr)
  <GPU>_sections34-fast   the forwards alone: chrombpnet-refactor's
                          (forward_timer.py: forward_eager, forward_fast) and the
                          original's forward stage (stock_stage_timer.py)
  <GPU>_cherimoya         cherimoya's own commands (evaluate, attribute)
  <GPU>_cherimoya-fair    cherimoya's forward alone and evaluate's phases
                          (submit_cherimoya_fair.sh, cherimoya_timer.py)
A part whose job has not run is printed as pending.

Compute per sequence is counted from the architectures (multiply-accumulates of
the convolutions and dense layers; 1 MAC = 2 FLOP): chrombpnet's model is
ENCSR868FGK's, a 512-filter, 8-layer main tower with valid convolutions and a
128-filter, 4-layer bias model; CATv1's comes from its checkpoint's
configuration as cherimoya_timer.py recorded it. The attribution rows are
normalized by the forward's compute only, an approximation: both packages do
DeepLIFT/DeepSHAP with 20 shuffled references per sequence, but the backward's
cost per forward MAC need not be the same for both architectures.
"""

import csv
import glob
import json
import os
import statistics
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
ROOT = sys.argv[1]
GPU = sys.argv[2] if len(sys.argv) > 2 else "NVIDIA-L40S_cuda-89"
IN_WINDOW = 2114
N_REGIONS = 20000
CHROMBPNET = {"main": (512, 8), "bias": (128, 4)}   # (filters, dilated layers): ENCSR868FGK's full model
#: CATv1's ENCSR868FGK configuration (each fold's cherimoya.torch), until cherimoya_timer.py has recorded it.
CATV1 = {"n_filters": 128, "n_layers": 9, "expansion": 2, "parameters": 613892}


def conv(cin, cout, k, length):
    """(parameters, multiply-accumulates) of a 1-D convolution producing `length` positions."""
    return cin * cout * k + cout, cin * cout * k * length


def chrombpnet_cost(length=IN_WINDOW):
    """BPNet towers as chrombpnet builds them: valid convolutions, each dilated layer
    2*d shorter, a profile convolution of width 75 and a dense count head."""
    params = macs = 0
    for filters, layers in CHROMBPNET.values():
        n = length - 20
        p, m = conv(4, filters, 21, n)
        params, macs = params + p, macs + m
        for i in range(1, layers + 1):
            n -= 2 * 2 ** i
            p, m = conv(filters, filters, 3, n)
            params, macs = params + p, macs + m
        p, m = conv(filters, 1, 75, n - 74)
        params, macs = params + p + filters + 1, macs + m + filters
    return params, macs


def cherimoya_cost(model, length=IN_WINDOW):
    """CATv1's blocks keep the full length (padded convolutions): an input convolution
    of width 21, per block a depthwise convolution of width 3 and an MLP of
    `expansion` times the filters, a profile convolution of width 75 and a dense
    count head. The layer norms and activations are left out, as for chrombpnet."""
    f, hidden = model["n_filters"], model["n_filters"] * model["expansion"]
    macs = 4 * f * 21 * length
    macs += model["n_layers"] * (f * 3 + 2 * f * hidden) * length
    macs += f * 75 * length + f
    return model.get("parameters"), macs


def timings(tag):
    """arm -> seconds of every ok run in the job's timings.tsv files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, tag, "fold_*", "timings.tsv"))):
        for row in csv.DictReader(open(path), delimiter="\t"):
            if row["status"] == "ok" and row["seconds"]:
                out.setdefault(row["arm"], []).append(float(row["seconds"]))
    return out


def records(tag, arm, name):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, tag, "fold_*", "r*_" + arm, name)))]


def median(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(values) if values else None


def runs(values):
    return len([v for v in values if isinstance(v, (int, float))])


def fmt(seconds, digits=1):
    return "pending" if seconds is None else "%.*f s" % (digits, seconds)


def tflops(macs, seconds, regions=N_REGIONS):
    return None if seconds is None else 2 * macs * regions / seconds / 1e12


def main():
    tags = {k: "%s_%s" % (GPU, k) for k in ("headtohead-fast", "headtohead", "sections34-fast", "cherimoya", "cherimoya-fair")}
    h2h_fast, h2h, cheri, fair = (timings(tags[k]) for k in ("headtohead-fast", "headtohead", "cherimoya", "cherimoya-fair"))
    s34 = tags["sections34-fast"]

    fw, regions = {}, {}
    for arm in ("forward_eager", "forward_fast"):
        found = records(s34, arm, "forward.json")
        fw[arm] = median([s for r in found for s in r["seconds"]])
        regions[arm] = found[0]["regions"] if found else N_REGIONS
    stock = [json.load(open(p)).get("forward")
             for p in sorted(glob.glob(os.path.join(ROOT, s34, "fold_*", "r*_stages", "stages.json")))]
    fw["original"] = median(stock)
    cheri_forward = records(tags["cherimoya-fair"], "forward", "forward.json")
    fw["cherimoya"] = median([r["median_s"] for r in cheri_forward])
    regions["cherimoya"] = cheri_forward[0]["regions"] if cheri_forward else N_REGIONS
    phases = records(tags["cherimoya-fair"], "evaluate_phases", "phases.json")

    cb_params, cb_macs = chrombpnet_cost()
    described = (cheri_forward or phases or [None])[0]
    cat_params, cat_macs = cherimoya_cost(described["model"] if described else CATV1)

    total = {"original": median(h2h_fast.get("orig_predict", [])), "eager": median(h2h_fast.get("ref_predict", [])),
             "fast": median(h2h_fast.get("ref_predict_fast", [])), "cherimoya": median(cheri.get("evaluate", []))}
    forward = {"original": fw["original"], "eager": fw["forward_eager"], "fast": fw["forward_fast"],
               "cherimoya": fw["cherimoya"]}
    macs = {"original": cb_macs, "eager": cb_macs, "fast": cb_macs, "cherimoya": cat_macs}
    regions = {"original": N_REGIONS, "eager": regions["forward_eager"], "fast": regions["forward_fast"],
               "cherimoya": regions["cherimoya"]}
    columns = [("original", "original ChromBPNet (TF 2.8)"), ("eager", "chrombpnet-refactor (PyTorch, TF32)"),
               ("fast", "chrombpnet-refactor (Triton, TF32)"), ("cherimoya", "cherimoya (its defaults)")]

    print("Head-to-head with cherimoya, like for like: %s (medians over every fold and round)" % GPU)
    print()
    print("Models, forward compute per %d bp sequence:" % IN_WINDOW)
    print("  chrombpnet full model (bias 128x4 + main 512x8): %.2f M parameters, %.2f GMAC" % (cb_params / 1e6, cb_macs / 1e9))
    m = described["model"] if described else CATV1
    print("  cherimoya CATv1 (%d filters x %d blocks, MLP x%d): %.2f M parameters, %.2f GMAC  (%.1fx less)%s" % (
        m["n_filters"], m["n_layers"], m["expansion"], cat_params / 1e6, cat_macs / 1e9, cb_macs / cat_macs,
        "" if described else "  [checkpoint configuration; %s pending]" % tags["cherimoya-fair"]))
    if described:
        print("    cherimoya %s, torch %s, triton %s; compile=%s (%s), dtype %s, float32 matmul precision %s, "
              "fused inference kernel %s" % (
                  described["cherimoya"], described["torch"], described["triton"], described["compile"],
                  described["compile_mode"], described["dtype"], described["float32_matmul_precision"],
                  "on (bf16 MLP)" if described["inference_kernel"] else "off"))
    print()

    print("Predictions over %d peaks, scored against the observed bigWig, nothing written:" % N_REGIONS)
    print("  %-34s %10s %10s %10s %12s" % ("", "command", "forward", "the rest", "forward rate"))
    for key, label in columns:
        rest = None if total[key] is None or forward[key] is None else total[key] - forward[key]
        rate = None if macs[key] is None else tflops(macs[key], forward[key], regions[key])
        print("  %-34s %10s %10s %10s %12s" % (label, fmt(total[key]), fmt(forward[key], 2), fmt(rest),
                                               "pending" if rate is None else "%.1f TFLOP/s" % rate))
    print("  (command: %s, %s; forward: %s and %s)" % (
        tags["headtohead-fast"], tags["cherimoya"], s34, tags["cherimoya-fair"]))
    print()

    if phases:
        def phase(key):
            return median([r[key] for r in phases])
        shell = median(fair.get("evaluate_phases", []))
        starts, exits = [], []
        for r, path in zip(phases, sorted(glob.glob(os.path.join(ROOT, tags["cherimoya-fair"], "fold_*",
                                                               "r*_evaluate_phases", "phases.json")))):
            timefile = os.path.join(os.path.dirname(path), "time")
            if os.path.exists(timefile):
                t0, t1 = (float(x) for x in open(timefile).read().split()[1:3])
                starts.append(r["started_wall"] - t0)
                exits.append(t1 - r["started_wall"] - r["script_s"])
        predictions = median([r["first_call_s"] + r["predict_rest_s"] for r in phases])
        print("cherimoya evaluate, phase by phase (%d runs):" % len(phases))
        for label, value in (("before the script: Python's start-up (and the container's)", median(starts)),
                             ("imports", phase("imports_s")), ("model load", phase("load_s")),
                             ("extract_loci (sequences and observed signal)", phase("extract_loci_s")),
                             ("first call (sets up the compiled forward, tunes its kernels)", phase("first_call_s")),
                             ("the rest of the predictions", phase("predict_rest_s")),
                             ("metrics", phase("metrics_s")), ("the rest of evaluate", phase("other_s")),
                             ("after the script: Python's exit", median(exits))):
            print("  %-62s %s" % (label, fmt(value, 2)))
        if predictions is not None and fw["cherimoya"] is not None:
            print("  %-62s %s, of which the forward alone %s: %s beyond it (setting up the compiled forward"
                  " and tuning its kernels, per batch shape, in each new process)" % ("predictions (first call and the rest)", fmt(predictions, 2),
                                                          fmt(fw["cherimoya"], 2), fmt(predictions - fw["cherimoya"], 2)))
        earlier = total["cherimoya"]
        note = ""
        if shell and earlier and abs(shell - earlier) / earlier > 0.15:
            note = "  <- differs from the earlier evaluate job by more than 15%: compare before quoting"
        print("  %-62s %s (the earlier job's evaluate: %s)%s" % ("whole command (from the shell)", fmt(shell, 2),
                                                                  fmt(earlier, 2), note))
        print()
    else:
        print("cherimoya evaluate, phase by phase: pending (%s)" % tags["cherimoya-fair"])
        print()

    attr = {"original": median(h2h.get("orig_attr", [])), "refactor": median(h2h.get("ref_attr", [])),
            "cherimoya": median(cheri.get("attribute", []))}
    print("Attributions, 2,000 peaks x 20 shuffled references, nothing written:")
    for key, label, m in (("original", "original ChromBPNet (TF 2.8)", cb_macs),
                          ("refactor", "chrombpnet-refactor (PyTorch)", cb_macs),
                          ("cherimoya", "cherimoya", cat_macs)):
        base = attr["original"]
        if attr[key] is None or base is None or m is None:
            print("  %-34s %10s" % (label, fmt(attr[key])))
            continue
        per_compute = (base / cb_macs) / (attr[key] / m)
        print("  %-34s %10s  %.1fx the original's speed; per unit of forward compute, %.2fx" % (
            label, fmt(attr[key]), base / attr[key], per_compute))
    print("  (%s, %s)" % (tags["headtohead"], tags["cherimoya"]))

    counts = {"orig_predict": h2h_fast.get("orig_predict", []), "ref_predict_fast": h2h_fast.get("ref_predict_fast", []),
              "evaluate": cheri.get("evaluate", []), "cherimoya forward": [r["median_s"] for r in cheri_forward]}
    print()
    print("runs per median: " + ", ".join("%s %d" % (k, runs(v)) for k, v in counts.items()))


if __name__ == "__main__":
    main()
