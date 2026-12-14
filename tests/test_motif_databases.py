"""The motif databases the TF-MoDISco reports match against (``--motif-db``):
the human JASPAR 2026 + HOCOMOCO v14 set, after chrombpnet 1.x's Tn5 and
DNase bias motifs, by default."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chrombpnet import parsers
from chrombpnet.data import (
    DEFAULT_MOTIF_DATABASE,
    MOTIF_DATABASES,
    DefaultDataFile,
    get_default_data_path,
    motif_database_path,
)

MOTIF_COUNTS = {"human": 3128 + 14, "mouse": 1613 + 14, "chrombpnet": 2193}
BIAS_MOTIFS = ["DNASE_6", "DNASE_5", "DNASE_4", "DNASE_3", "DNASE_2", "DNASE_1",
               "TN5_8", "TN5_6", "TN5_7", "TN5_5", "TN5_4", "TN5_3", "TN5_2", "TN5_1"]


def _motifs(path):
    return [line.split()[1] for line in Path(path).read_text().splitlines()
            if line.startswith("MOTIF")]


def _blocks(path):
    """Each motif's block of lines, by name, in file order."""
    text = Path(path).read_text()
    return [block.strip() for block in text.split("\nMOTIF ")[1:]]


def test_the_default_is_the_human_set():
    assert DEFAULT_MOTIF_DATABASE == "human"
    assert motif_database_path() == get_default_data_path(DefaultDataFile.motifs_meme_human)
    assert (Path(motif_database_path()).name
            == "HUMAN_JASPAR26-HOCOMOCOV14_Core_single_PFM_ATAC_DNASE.meme.txt")


@pytest.mark.parametrize("name", sorted(MOTIF_DATABASES))
def test_each_named_database_is_a_packaged_meme_file(name):
    path = Path(motif_database_path(name))
    assert path.is_file() and path.parent.name == "data"
    assert path.read_text().startswith("MEME version")
    motifs = _motifs(path)
    assert len(motifs) == MOTIF_COUNTS[name] and len(set(motifs)) == len(motifs)


@pytest.mark.parametrize("name", ["human", "mouse"])
def test_the_new_sets_start_with_chrombpnet_1x_bias_motifs_verbatim(name):
    """motifs.meme.txt's leading Tn5 and DNase motifs, same names and
    matrices, first; none of the set's own motifs is a bias motif."""
    bias = _blocks(motif_database_path("chrombpnet"))[:len(BIAS_MOTIFS)]
    blocks = _blocks(motif_database_path(name))
    assert [block.split()[0] for block in bias] == BIAS_MOTIFS
    assert blocks[:len(BIAS_MOTIFS)] == bias
    rest = _motifs(motif_database_path(name))[len(BIAS_MOTIFS):]
    assert not [m for m in rest if m.upper().startswith(("TN5", "DNASE"))]


def test_a_path_is_used_as_given_and_anything_else_is_refused(tmp_path):
    own = tmp_path / "own.meme.txt"
    own.write_text("MEME version 4\n")
    assert motif_database_path(str(own)) == str(own)
    with pytest.raises(ValueError, match="neither one of human, mouse, chrombpnet"):
        motif_database_path("rat")


def test_memelite_reads_the_new_sets():
    memelite_io = pytest.importorskip("memelite.io")
    for name in ("human", "mouse"):
        assert len(memelite_io.read_meme(str(motif_database_path(name)))) == MOTIF_COUNTS[name]


def test_motif_db_is_recorded_only_when_given():
    base = ["modisco_motifs", "-i", "scores.h5", "-op", "out"]
    args = parsers.read_parser(base)
    parsers.drop_absent(args)
    assert not hasattr(args, "motif_db")
    args = parsers.read_parser(base + ["--motif-db", "mouse"])
    parsers.drop_absent(args)
    assert args.motif_db == "mouse"


def test_an_unknown_motif_db_stops_the_run_before_any_work():
    from chrombpnet.CHROMBPNET import check_tomtom

    with pytest.raises(SystemExit, match="--motif-db 'rat'"):
        check_tomtom(SimpleNamespace(cmd="modisco_motifs", motif_db="rat", tomtom_lite=True))
