#!/usr/bin/env python3
"""cherimoya's side of the blog's like-for-like head-to-head (run_cherimoya.sh's
`forward` and `evaluate_phases` arms), measured as chrombpnet-refactor's side
was. Runs in the cherimoya env.

    python cherimoya_timer.py forward OUT_JSON PARAMS_JSON [REPEATS]
    python cherimoya_timer.py phases  OUT_JSON PARAMS_JSON

PARAMS_JSON is `cherimoya evaluate`'s parameters file (run_cherimoya.sh writes
the same one for evaluate and for both arms), merged with cherimoya's defaults
as evaluate merges it.

forward  The forward alone, as forward_timer.py times chrombpnet-refactor's
         (the inference row of Sections 3 and 4): the loci featurized once
         with extract_loci, as evaluate does; the model loaded as evaluate
         loads it (cherimoya's defaults: torch.compile in max-autotune mode,
         and on CUDA without gradients its blocks run cherimoya's fused Triton
         inference kernel); every batch shape the timed runs see predicted
         once outside the timing (the CUDA context, and compiling or loading
         the compiled kernels: chrombpnet-refactor's fused route builds its
         kernels per batch shape at load time too); then the whole set
         predicted REPEATS times with tangermeme's predict, evaluate's own
         call, each timed to a CUDA synchronize. In both packages' timings the
         inputs start in host memory and the outputs end there.
phases   cherimoya's evaluate command itself (cherimoya_cli.commands.evaluate),
         unchanged, with timers around what it calls: the model load,
         extract_loci, tangermeme's predict (and, inside it, the model's first
         call, which sets up the compiled forward and tunes its kernels), and
         the metrics; what is left of the command is the metrics table. The
         modules evaluate imports are imported first, and timed apart, so
         their functions can be wrapped. run_cherimoya.sh times the whole
         process from the shell, as for evaluate; the time before this script
         started (the interpreter's own start-up) is that time's start
         subtracted from `started_wall` here.
"""

import json
import statistics
import sys
import time

STARTED_WALL = time.time()
STARTED = time.perf_counter()

#: evaluate's extract_loci arguments other than its parameters (cherimoya_cli/commands/evaluate.py).
IGNORE = list("QWERYUIOPSDFHJKLZXVBNM")


def _sync(device):
    import torch
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _parameters(path):
    from cherimoya_cli.defaults import default_evaluate_parameters
    from cherimoya_cli.utils import merge_parameters
    return merge_parameters(path, dict(default_evaluate_parameters))


def _describe(model, parameters):
    """The model and software, for the summary's compute estimate and its footnote."""
    import torch
    from importlib.metadata import version
    device = parameters["device"]
    hidden = model.expansion * model.n_filters
    record = {
        "model": {"n_filters": model.n_filters, "n_layers": model.n_layers, "expansion": model.expansion,
                  "n_control_tracks": model.n_control_tracks, "trimming": model.trimming,
                  "parameters": sum(p.numel() for p in model.parameters())},
        "in_window": parameters["in_window"], "batch_size": parameters["batch_size"],
        "dtype": parameters["dtype"], "compile": bool(parameters["compile"]),
        "compile_mode": parameters["compile_mode"],
        # cheri.CheriBlock._can_use_inference_path, without the input: what the blocks run under no_grad.
        "inference_kernel": bool(str(device).startswith("cuda") and hidden % 16 == 0 and model.n_filters >= 16),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch": torch.__version__, "cherimoya": version("cherimoya"),
        "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else str(device),
    }
    for name in ("triton", "tangermeme"):
        try:
            record[name] = __import__(name).__version__
        except Exception:
            record[name] = None
    return record


def forward(out, params_path, repeats):
    from tangermeme.io import extract_loci
    from tangermeme.predict import predict
    from cherimoya import Cherimoya
    from cherimoya.io import normalize_signal_groups

    p = _parameters(params_path)
    signals, _ = normalize_signal_groups(p["signals"])
    X, _ = extract_loci(sequences=p["sequences"], signals=signals, in_signals=None, loci=p["loci"],
                        chroms=p["chroms"], in_window=p["in_window"], out_window=p["out_window"],
                        exclusion_lists=p["exclusion_lists"], summits=p["summits"], max_jitter=0,
                        ignore=IGNORE, verbose=False)
    device, batch, dtype = p["device"], p["batch_size"], p["dtype"]

    started = time.perf_counter()
    model = Cherimoya.load(p["model"], device=device, compile=p["compile"], compile_mode=p["compile_mode"])
    if model.n_control_tracks:
        sys.exit("cherimoya_timer: a model with control tracks needs evaluate's ControlWrapper; not timed here")
    shapes = [X[:batch]] + ([X[-(len(X) % batch):]] if len(X) % batch else [])
    for x in shapes:
        predict(model, x, batch_size=batch, device=device, dtype=dtype)
    _sync(device)
    setup = time.perf_counter() - started

    seconds = []
    for _ in range(repeats):
        begin = time.perf_counter()
        predict(model, X, batch_size=batch, device=device, dtype=dtype)
        _sync(device)
        seconds.append(round(time.perf_counter() - begin, 3))

    record = dict(_describe(model, p), mode="forward", regions=int(len(X)), seconds=seconds,
                  median_s=statistics.median(seconds), setup_s=round(setup, 3),
                  warmed_batch_shapes=[int(len(x)) for x in shapes])
    return record


def phases(out, params_path):
    import argparse
    # evaluate's imports (inside its run()), made here so their functions can be wrapped.
    import torch  # noqa: F401
    import sklearn.metrics  # noqa: F401
    import tangermeme.io  # noqa: F401
    import tangermeme.predict  # noqa: F401
    import cherimoya
    import cherimoya.io  # noqa: F401
    import cherimoya.performance  # noqa: F401
    from cherimoya_cli.commands import evaluate
    imported = time.perf_counter()

    p = _parameters(params_path)
    device = p["device"]
    seconds = {"load": 0.0, "extract_loci": 0.0, "predict": 0.0, "first_call": None, "metrics": 0.0}
    loaded = []

    def timed(key, function, sync=False):
        def wrapper(*args, **kwargs):
            begin = time.perf_counter()
            result = function(*args, **kwargs)
            if sync:
                _sync(device)
            seconds[key] += time.perf_counter() - begin
            return result
        return wrapper

    original_load = cherimoya.Cherimoya.load

    def load(*args, **kwargs):
        begin = time.perf_counter()
        model = original_load(*args, **kwargs)
        seconds["load"] += time.perf_counter() - begin
        forward_ = model.forward

        def first_call(*a, **k):
            begin = time.perf_counter()
            result = forward_(*a, **k)
            _sync(device)
            seconds["first_call"] = time.perf_counter() - begin
            model.forward = forward_   # every later call unwrapped: no extra synchronize
            return result

        model.forward = first_call
        loaded.append(model)
        return model

    cherimoya.Cherimoya.load = staticmethod(load)
    io, pred, perf = (sys.modules[m] for m in ("tangermeme.io", "tangermeme.predict", "cherimoya.performance"))
    io.extract_loci = timed("extract_loci", io.extract_loci)
    pred.predict = timed("predict", pred.predict, sync=True)
    perf.calculate_performance_measures = timed("metrics", perf.calculate_performance_measures)

    begin = time.perf_counter()
    evaluate.run(argparse.Namespace(cmd="evaluate", parameters=params_path))
    _sync(device)
    command = time.perf_counter() - begin
    if not loaded or seconds["first_call"] is None:
        sys.exit("cherimoya_timer: evaluate never loaded or called the model; nothing to report")

    timed_parts = seconds["load"] + seconds["extract_loci"] + seconds["predict"] + seconds["metrics"]
    record = dict(_describe(loaded[0], p), mode="phases", started_wall=STARTED_WALL,
                  imports_s=round(imported - STARTED, 3), evaluate_s=round(command, 3),
                  load_s=round(seconds["load"], 3), extract_loci_s=round(seconds["extract_loci"], 3),
                  first_call_s=round(seconds["first_call"], 3),
                  predict_rest_s=round(seconds["predict"] - seconds["first_call"], 3),
                  metrics_s=round(seconds["metrics"], 3), other_s=round(command - timed_parts, 3),
                  script_s=round(time.perf_counter() - STARTED, 3))
    return record


def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ("forward", "phases"):
        sys.exit(__doc__)
    mode, out, params_path = sys.argv[1:4]
    if mode == "forward":
        record = forward(out, params_path, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    else:
        record = phases(out, params_path)
    with open(out, "w") as handle:
        json.dump(record, handle, indent=1)
    print("cherimoya_timer:", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
