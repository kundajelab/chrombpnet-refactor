/* Included in the local MEME 5.5.7 build by build_tomtom.py.
 * The caller has cleared dst. Scaled scores are integers in [0, range].
 * For each output bin k, process target columns j in their original order.
 * Only different k values can run in parallel. Never reassociate additions.
 */
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
static void sum_shifted_probabilities(const double *src, double *dst, int max,
    const double *row, int targets_len, int range, double uniform_bg) {
  int j, k, lo = 0, hi = max;
  while (lo <= hi && src[lo] == 0.0) ++lo;
  while (hi >= lo && src[hi] == 0.0) --hi;
  if (lo > hi) return;

  /* Round each product once in double precision. Padding on both sides
   * represents the zero probability outside the previous distribution. */
  double *buf = mm_calloc((size_t)max + 1 + 2 * range, sizeof(double));
  double *weights = buf + range;
  for (k = lo; k <= hi; ++k) weights[k] = src[k] * uniform_bg;

  for (j = 0; j <= targets_len - 8; j += 8) {
    const double *v0 = weights - (int)row[j];
    const double *v1 = weights - (int)row[j + 1];
    const double *v2 = weights - (int)row[j + 2];
    const double *v3 = weights - (int)row[j + 3];
    const double *v4 = weights - (int)row[j + 4];
    const double *v5 = weights - (int)row[j + 5];
    const double *v6 = weights - (int)row[j + 6];
    const double *v7 = weights - (int)row[j + 7];
    #pragma GCC ivdep
    for (k = lo; k <= hi + range; ++k) {
      double x = dst[k];
      x += v0[k];
      x += v1[k];
      x += v2[k];
      x += v3[k];
      x += v4[k];
      x += v5[k];
      x += v6[k];
      x += v7[k];
      dst[k] = x;
    }
  }
  for (; j < targets_len; ++j) {
    int shift = (int)row[j];
    for (k = lo; k <= hi; ++k) dst[k + shift] += weights[k];
  }
  free(buf);
}
