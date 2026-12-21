"""Parallelize independent MEME searches without pooling their q-values."""

import io
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from importlib.metadata import version
from importlib.util import module_from_spec
from pathlib import Path

import h5py
import numpy as np


def executable():
    return shutil.which("tomtom-simd") or shutil.which("tomtom")


def _trim(ppm, cwm, threshold):
    score = np.abs(cwm).sum(axis=1)
    passed = np.flatnonzero(score >= threshold * score.max())
    return ppm[passed[0]:passed[-1] + 1]


def _queries(source, groups):
    """Use TF-MoDISco 2.6's numeric ordering, lookup keys and default trimming."""
    with h5py.File(source) as handle:
        for group in groups:
            if group not in handle:
                continue
            keys = sorted(handle[group], key=lambda key: int(key.rsplit("_", 1)[1]))
            for index, key in enumerate(keys):
                motif = handle[group][key]
                yield f"{group}.pattern_{index}", _trim(
                    motif["sequence"][:], motif["contrib_scores"][:], 0.3)


def _match(program, database, name, ppm):
    import pandas as pd
    from modiscolite.report import write_meme_file

    with tempfile.TemporaryDirectory(prefix="cbp-tomtom-") as work:
        write_meme_file(ppm, [0.25] * 4, Path(work) / "query.meme")
        cmd = [program, "-no-ssc", "-oc", ".", "--verbosity", "1", "-text",
               "-min-overlap", "5", "-mi", "1", "-dist", "pearson", "-evalue",
               "-thresh", "10.0", "query.meme", database]
        result = subprocess.run(cmd, cwd=work, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Tomtom failed for {name} ({result.returncode}) "
                               + result.stderr.decode(errors="replace"))
    return pd.read_csv(io.BytesIO(result.stdout), sep="\t", usecols=(1, 5), comment="#")


def _init_renderer(style):
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import matplotlib

    matplotlib.rcParams.update(style)
    matplotlib.use("Agg")


def _draw(array, path, options):
    from modiscolite import report

    report._plot_weights(array, path, **options)


def _pool(workers, parallel_logos):
    if parallel_logos:
        import matplotlib

        # Spawn fresh CPU interpreters. Never fork a CUDA runtime or share pyplot state.
        return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_renderer, initargs=(matplotlib.rcParams.copy(),))
    return ThreadPoolExecutor(max_workers=workers)


def write_report(report, source, output, suffix, motif_file, groups, workers):
    """Keep the upstream writer and its hit ordering, formatting and logo styles."""
    if version("modisco") != "2.6.0":
        raise RuntimeError("--tomtom-workers requires the pinned TF-MoDISco 2.6.0")
    queries = dict(_queries(source, groups))
    if not queries:
        return report.report_motifs(source, output, suffix, motif_file, is_writing_tomtom_matrix=False)
    program = executable()
    if not program:
        raise FileNotFoundError("Cannot find tomtom-simd or tomtom on PATH")
    program = Path(program).absolute()
    database = Path(motif_file).resolve(strict=True)
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(workers, len(queries), available)
    parallel_logos = (len(queries) >= 16 and workers >= 4
                      and Path(getattr(sys.modules["__main__"], "__file__", "") or "").is_file())
    # Load the installed writer in a private namespace so concurrent reports
    # and serial callers never see each other's callbacks.
    writer = module_from_spec(report.__spec__)
    report.__spec__.loader.exec_module(writer)
    print(f"Matching {len(queries)} motifs with {program.name} and {workers} workers", flush=True)
    with _pool(workers, parallel_logos) as pool:
        jobs = {key: pool.submit(_match, program, database, key, queries[key])
                for key in sorted(queries, key=lambda k: -len(queries[k]))}

        def fetch(ppm, cwm, *, pattern_name, trim_threshold, motifs_db, **kwargs):
            if motifs_db != motif_file or not np.array_equal(queries[pattern_name], _trim(ppm, cwm, trim_threshold)):
                raise ValueError(f"Unexpected Tomtom input for {pattern_name}")
            return jobs[pattern_name].result()

        # Multiple query motifs can share a target. The writer uses one PNG per target ID.
        rendered = set()
        draw_logo = writer.make_logo

        def draw_once(match, logo_dir, motifs):
            if match not in rendered:
                draw_logo(match, logo_dir, motifs)
                rendered.add(match)

        figures = []

        def enqueue(array, path, **options):
            figures.append(pool.submit(_draw, array, path, options))

        writer.fetch_tomtom_matches = fetch
        writer.make_logo = draw_once
        if parallel_logos:
            writer._plot_weights = enqueue
        try:
            writer.report_motifs(source, output, suffix, motif_file, is_writing_tomtom_matrix=False)
            for future in figures:
                future.result()
        finally:
            for future in [*jobs.values(), *figures]:
                future.cancel()
