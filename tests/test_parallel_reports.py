"""Regression checks for per-query matching and the parallel report writer."""

from argparse import Namespace
from pathlib import Path
import shutil

import h5py
import numpy as np
import pytest

from chrombpnet import parsers
from chrombpnet.CHROMBPNET import check_tomtom
from chrombpnet.evaluation.modisco import api, parallel


def test_parallel_matching_is_opt_in():
    argv = ["modisco_motifs", "-i", "scores.h5", "-op", "out"]
    args = parsers.read_parser(argv)
    parsers.drop_absent(args)
    assert not hasattr(args, "tomtom_workers")
    assert parsers.read_parser(argv + ["--tomtom-workers", "3"]).tomtom_workers == 3
    with pytest.raises(SystemExit):
        parsers.read_parser(argv + ["--tomtom-workers", "0"])
    with pytest.raises(SystemExit, match="--tomtom-lite"):
        check_tomtom(Namespace(cmd="pipeline", tomtom_lite=True, tomtom_workers=2))


def test_binary_selection(monkeypatch):
    paths = {"tomtom": "/bin/tomtom"}
    monkeypatch.setattr(shutil, "which", paths.get)
    assert parallel.executable() == paths["tomtom"]
    paths["tomtom-simd"] = "/opt/bin/tomtom-simd"
    assert parallel.executable() == paths["tomtom-simd"]
    paths.clear()
    with pytest.raises(SystemExit, match="tomtom-simd"):
        check_tomtom(Namespace(cmd="bias", cmd_bias="pipeline", tomtom_workers=2))


def test_nonzero_exit_names_the_failed_pattern(tmp_path):
    pytest.importorskip("modiscolite.report")
    with pytest.raises(RuntimeError, match="neg_patterns.pattern_2"):
        parallel._match("/bin/false", tmp_path / "db", "neg_patterns.pattern_2", np.eye(4))


@pytest.mark.skipif(not shutil.which("tomtom"), reason="requires MEME Tomtom")
def test_serial_and_parallel_reports_match(tmp_path, monkeypatch):
    report = pytest.importorskip("modiscolite.report")
    original = report.fetch_tomtom_matches
    # Two queries with repeated hits, non-consecutive indices and a short target list.
    ppm = np.eye(4)[[2, 0, 3, 2, 2, 1, 1, 0, 2, 3, 0, 3]]
    db = tmp_path / "db.meme"
    report.write_meme_file(ppm, [0.25] * 4, db)
    db.write_text(db.read_text().replace("MOTIF 1 TEMP", "MOTIF example TEMP"))
    source = tmp_path / "patterns.h5"
    with h5py.File(source, "w") as handle:
        for index in [10, 2]:
            group = handle.create_group(f"pos_patterns/pattern_{index}")
            group["sequence"] = ppm
            group["contrib_scores"] = ppm * index
            group["seqlets/n_seqlets"] = [index]
    monkeypatch.setenv("CBP_TOMTOM_VERIFY", "1")
    a = api.generate_report(source, tmp_path / "serial", db)
    b = api.generate_report(source, tmp_path / "parallel", db, tomtom_workers=2)
    assert report.fetch_tomtom_matches is original
    assert a.read_bytes() == b.read_bytes()

    def logos(root: Path):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*.png")}

    assert logos(a.parent) == logos(b.parent)
    assert len(logos(b.parent)) >= 4
