"""Build an isolated Tomtom 5.5.7 from a configured MEME tree, leaving it intact."""
import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SOURCE_SHA256 = "529d296f6253d80c242e023791f67b9c03ff6568be5aebed1689bed8502221b1"


def accelerated(source):
    """Replace just the discrete probability update. Keep the original for verification."""
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unsupported tomtom.c. Expected the verified MEME 5.5.7 source.")
    code = source.decode()
    begin = code.index('      // UK: "j" runs', code.index("void get_pv_lookup_new("))
    end = code.index("      // Compute 1-cdf", begin)
    original = code[begin:end]
    new = r"""
      if (!max_time) {
        sum_shifted_probabilities(pdf_old->items, pdf_new->items, max,
            get_matrix_row(start + i, scores)->items, targets_len, range, uniform_bg);
      }
      if (max_time || verify_sums) {
        double *expected = NULL;
        size_t bytes = size * sizeof(double);
        if (!max_time) {
          expected = mm_malloc(bytes);
          memcpy(expected, pdf_new->items, bytes);
          init_array(0, pdf_new);
        }
""" + original + r"""
        if (expected) {
          if (memcmp(expected, pdf_new->items, bytes) != 0) {
            fprintf(stderr, "Tomtom probability mismatch at start=%d i=%d\n", start, i);
            exit(EXIT_FAILURE);
          }
          free(expected);
        }
      }
"""
    code = code[:begin] + new + code[end:]
    code = code.replace("void get_pv_lookup_new(", '#include "tomtom_sum.h"\nvoid get_pv_lookup_new(', 1)
    code = code.replace("  address_index = 0;", '  int verify_sums = getenv("CBP_TOMTOM_VERIFY") != NULL;'
                        '\n  address_index = 0;', 1)
    return code.replace("  // Free space.\n  free_array(pdf_new);", r"""
  if (verify_sums && !max_time)
    fprintf(stderr, "Verified %d probability rows byte for byte.\n", address_index);
  free_array(pdf_new);""", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True, help="installation prefix")
    args = parser.parse_args()
    root = args.source.resolve()
    src = root / "src"
    code = accelerated((src / "tomtom.c").read_bytes())
    prefix = args.prefix.resolve()
    output = prefix / "bin"
    if output == root or root in output.parents:
        parser.error("choose an output directory outside the MEME tree")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        source = tmp / "tomtom.c"
        source.write_text(code)
        binary = tmp / "tomtom"
        subprocess.run([
            "gcc", "-O3", "-std=gnu89", "-fno-common", "-DUNIX", "-DMAIN", "-DHAVE_CONFIG_H",
            "-D__USE_FIXED_PROTOTYPES__", "-fno-fast-math", "-ffp-contract=off",
            "-mprefer-vector-width=512", f"-I{SCRIPTS}", f"-I{src}", f"-I{root}",
            f"-I{src}/libxml2/include", source, src / ".libs/libcommon.a",
            src / "libxml2/.libs/libxml2.a", "-lz", "-lm", "-o", binary,
        ], check=True)
        if subprocess.check_output([binary, "-version"], text=True).strip() != "5.5.7":
            raise RuntimeError("Unexpected Tomtom version")
        notices = prefix / "share/tomtom-simd"
        notices.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "COPYING", notices / "COPYING")
        binary.replace(output / "tomtom-simd")
    print(output / "tomtom-simd")


if __name__ == "__main__":
    main()
