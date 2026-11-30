/* C references for the exhaustive 2^32 checks of fx_executor/host_math_cc (fx_executor/tests/exhaustive_cc.py).
 *
 * batch_{expf,tanhf,erff}: merlin's host-math supplier (CORE-MATH cr_*), linked from the deploy's x86 build
 *   (libmerlin-host-math.a), i.e. the functions reference_eval host.py calls.
 * batch_{sleef_expf,silu}: host.py _sleef_expf and the SiLU composite transcribed operation for operation: binary32 ops,
 *   fmaf correctly rounded, no contraction (build with -ffp-contract=off -fno-fast-math).
 * Each fills out[i] with the result word of input word start + i. */
#include <math.h>
#include <stdint.h>
#include <string.h>

float merlin_host_expf(float);
float merlin_host_tanhf(float);
float merlin_host_erff(float);

static float sleef_expf(float x) {
  float d = x < -104.f ? -104.f : (x > 100.f ? 100.f : x);
  if (x != x) d = x;
  float q = rintf(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  float s = fmaf(q, -0.693145751953125f, d);
  s = fmaf(q, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fmaf(u, s, 0.00139304355252534151077271f);
  u = fmaf(u, s, 0.00833336077630519866943359f);
  u = fmaf(u, s, 0.0416664853692054748535156f);
  u = fmaf(u, s, 0.166666671633720397949219f);
  u = fmaf(u, s, 0.5f);
  float ss = s * s;
  u = 1.0f + fmaf(ss, u, s);
  int32_t n = (int32_t)q;
  int32_t half = n >> 1;
  int32_t parts[2] = {half, n - half};
  for (int k = 0; k < 2; k++) {
    uint32_t b = (uint32_t)(parts[k] + 127) << 23;
    float f;
    memcpy(&f, &b, 4);
    u = u * f;
  }
  if (x < -104.f) u = 0.f;
  if (x > 100.f) u = INFINITY;
  return u;
}

static float silu(float x) {
  float e = sleef_expf(-x);
  float den = 1.0f + e;
  return x / den;
}

static void run(float (*f)(float), uint64_t start, uint64_t n, uint32_t *out) {
#pragma omp parallel for schedule(static)
  for (uint64_t i = 0; i < n; i++) {
    uint32_t u = (uint32_t)(start + i);
    float x, y;
    memcpy(&x, &u, 4);
    y = f(x);
    memcpy(&out[i], &y, 4);
  }
}

void batch_expf(uint64_t s, uint64_t n, uint32_t *o) { run(merlin_host_expf, s, n, o); }
void batch_tanhf(uint64_t s, uint64_t n, uint32_t *o) { run(merlin_host_tanhf, s, n, o); }
void batch_erff(uint64_t s, uint64_t n, uint32_t *o) { run(merlin_host_erff, s, n, o); }
void batch_sleef_expf(uint64_t s, uint64_t n, uint32_t *o) { run(sleef_expf, s, n, o); }
void batch_silu(uint64_t s, uint64_t n, uint32_t *o) { run(silu, s, n, o); }
