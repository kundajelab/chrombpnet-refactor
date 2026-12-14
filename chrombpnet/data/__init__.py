import os
from importlib import resources
from enum import Enum

class DefaultDataFile(Enum):
    atac_ref_motifs = "ATAC.ref.motifs.txt"
    dnase_ref_motifs = "DNASE.ref.motifs.txt"
    motif_to_pwm_atac = "motif_to_pwm.ATAC.tsv"
    motif_to_pwm_dnase = "motif_to_pwm.DNASE.tsv"
    motif_to_pwm_tf = "motif_to_pwm.TF.tsv"
    motifs_meme = "chrombpnet_reference_motifs_old.meme.txt"
    motifs_meme_human = "HUMAN_JASPAR26-HOCOMOCOV14_Core_single_PFM_ATAC_DNASE.meme.txt"
    motifs_meme_mouse = "MOUSE_JASPAR26-HOCOMOCOV14_Core_single_PFM_ATAC_DNASE.meme.txt"


#: The motif databases the TF-MoDISco reports match motifs against
#: (``--motif-db``), by name. human, the default: the JASPAR 2026 and
#: HOCOMOCO v14 core motifs (3,128). mouse: the same collections' mouse
#: motifs (1,613). Both start with chrombpnet 1.x's 14 Tn5 and DNase bias
#: motifs (TN5_*, DNASE_*). chrombpnet: chrombpnet 1.x's motifs (2,193),
#: chrombpnet_reference_motifs_old.meme.txt (its motifs.meme.txt).
MOTIF_DATABASES = {
    "human": DefaultDataFile.motifs_meme_human,
    "mouse": DefaultDataFile.motifs_meme_mouse,
    "chrombpnet": DefaultDataFile.motifs_meme,
}
DEFAULT_MOTIF_DATABASE = "human"


def get_default_data_path(default_data_file_entry):
    with resources.path("chrombpnet.data", default_data_file_entry.value) as f:
        data_file_path=f
    return data_file_path

def motif_database_path(choice=None):
    """The MEME file ``--motif-db`` names: one of :data:`MOTIF_DATABASES`
    (``None``: the default, human), or a path to a MEME file."""
    choice = choice or DEFAULT_MOTIF_DATABASE
    if choice in MOTIF_DATABASES:
        return get_default_data_path(MOTIF_DATABASES[choice])
    if not os.path.isfile(choice):
        raise ValueError(f"--motif-db {choice!r} is neither one of "
                         f"{', '.join(MOTIF_DATABASES)} nor an existing MEME file")
    return choice

def print_meme_motif_file():
    print(motif_database_path())

