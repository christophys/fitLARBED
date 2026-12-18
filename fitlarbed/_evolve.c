/* SPDX-License-Identifier: BSD-3-Clause
   psi_b(t_j) = exp(i c_b t_j A_b) e_0 for a batch of complex matrices (Taylor steps on the vector) and its adjoint.
   A: B x N x N complex64 (interleaved); only the leading block that is not zero is used.  t: T x B, increasing. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define K 12
#define THETA 2.5f
typedef float F;
static int size_of(const F *A, int N) {
  for (int i = N - 1; i > 0; i--) {
    const F *r = A + 2 * (size_t)i * N;
    for (int j = 0; j < 2 * N; j++) if (r[j] != 0) return i + 1;
    for (int j = 0; j < N; j++) { const F *q = A + 2 * ((size_t)j * N + i); if (q[0] != 0 || q[1] != 0) return i + 1; }
  }
  return 1;
}
static F load(const F *A, int N, int n, F *R, F *I) {
  F m = 0;
  for (int i = 0; i < n; i++) { F s = 0; const F *a = A + 2 * (size_t)i * N;
    for (int j = 0; j < n; j++) { R[i * n + j] = a[2 * j]; I[i * n + j] = a[2 * j + 1]; s += sqrtf(a[2*j]*a[2*j] + a[2*j+1]*a[2*j+1]); }
    if (s > m) m = s; }
  return m;
}
/* y = A x */
static void mul(const F *R, const F *I, int n, const F *xr, const F *xi, F *yr, F *yi) {
  for (int i = 0; i < n; i++) { const F *r = R + i * n, *q = I + i * n; F a = 0, b = 0;
    for (int j = 0; j < n; j++) { a += r[j] * xr[j] - q[j] * xi[j]; b += r[j] * xi[j] + q[j] * xr[j]; }
    yr[i] = a; yi[i] = b; }
}
/* y = A^H x */
static void mulh(const F *R, const F *I, int n, const F *xr, const F *xi, F *yr, F *yi) {
  memset(yr, 0, n * sizeof(F)); memset(yi, 0, n * sizeof(F));
  for (int i = 0; i < n; i++) { const F *r = R + i * n, *q = I + i * n; F a = xr[i], b = xi[i];
    for (int j = 0; j < n; j++) { yr[j] += r[j] * a + q[j] * b; yi[j] += r[j] * b - q[j] * a; } }
}
static int nsteps(F norm, F c, F dt) { int s = (int)ceilf(norm * c * fabsf(dt) / THETA); return s < 1 ? 1 : s; }
/* one Taylor step; w holds w_0 .. w_K (2 n floats each), y: psi -> new psi */
static void step(const F *R, const F *I, int n, F x, F *w, F *y) {
  memcpy(w, y, 2 * n * sizeof(F));
  for (int k = 1; k <= K; k++) { F *p = w + (size_t)(k - 1) * 2 * n, *q = p + 2 * n, f = x / k;
    mul(R, I, n, p, p + n, q, q + n);
    for (int j = 0; j < n; j++) { F a = q[j], b = q[j + n]; q[j] = -f * b; q[j + n] = f * a; y[j] += q[j]; y[j + n] += q[j + n]; } }
}
void evolve(const F *A, int B, int N, const F *c, const F *t, int T, F *psi) {
  memset(psi, 0, sizeof(F) * 2 * T * B * (size_t)N);
#pragma omp parallel for schedule(dynamic)
  for (int b = 0; b < B; b++) {
    const F *M = A + 2 * (size_t)b * N * N; int n = size_of(M, N);
    F *R = malloc(sizeof(F) * (2 * (size_t)n * n + 2 * n * (K + 2))), *I = R + (size_t)n * n, *w = I + (size_t)n * n, *y = w + (K + 1) * 2 * n;
    F norm = load(M, N, n, R, I), prev = 0; memset(y, 0, 2 * n * sizeof(F)); y[0] = 1;
    for (int j = 0; j < T; j++) { F dt = t[j * B + b] - prev; int s = nsteps(norm, c[b], dt); prev = t[j * B + b];
      for (int q = 0; q < s; q++) step(R, I, n, c[b] * dt / s, w, y);
      F *o = psi + 2 * ((size_t)j * B + b) * N; for (int i = 0; i < n; i++) { o[2 * i] = y[i]; o[2 * i + 1] = y[i + n]; } }
    free(R); }
}
/* gY: cotangent of psi (torch convention); GA: gradient of A; dpsi: A psi(t_j) for the derivatives by c and t */
void evolve_adjoint(const F *A, int B, int N, const F *c, const F *t, int T, const F *gY, F *GA, F *dpsi) {
  memset(GA, 0, sizeof(F) * 2 * B * (size_t)N * N); memset(dpsi, 0, sizeof(F) * 2 * T * B * (size_t)N);
#pragma omp parallel for schedule(dynamic)
  for (int b = 0; b < B; b++) {
    const F *M = A + 2 * (size_t)b * N * N; int n = size_of(M, N); size_t nn = (size_t)n * n;
    F *R = malloc(sizeof(F) * (4 * nn + 10 * n)), *I = R + nn, *GR = I + nn, *GI = GR + nn, *y = GI + nn, *l = y + 2 * n, *q = l + 2 * n, *d = q + 2 * n;
    memset(GR, 0, 2 * nn * sizeof(F)); F norm = load(M, N, n, R, I), prev = 0; int S = 0, *ns = malloc(T * sizeof(int));
    for (int j = 0; j < T; j++) { ns[j] = nsteps(norm, c[b], t[j * B + b] - prev); prev = t[j * B + b]; S += ns[j]; }
    size_t L = (size_t)(K + 1) * 2 * n; F *W = malloc(S * L * sizeof(F)); memset(y, 0, 2 * n * sizeof(F)); y[0] = 1; prev = 0;
    for (int j = 0, u = 0; j < T; j++) { F dt = t[j * B + b] - prev; prev = t[j * B + b];
      for (int s = 0; s < ns[j]; s++, u++) step(R, I, n, c[b] * dt / ns[j], W + u * L, y);
      mul(R, I, n, y, y + n, d, d + n); F *o = dpsi + 2 * ((size_t)j * B + b) * N; for (int i = 0; i < n; i++) { o[2 * i] = d[i]; o[2 * i + 1] = d[i + n]; } }
    memset(l, 0, 2 * n * sizeof(F));
    for (int j = T - 1, u = S; j >= 0; j--) {
      const F *g = gY + 2 * ((size_t)j * B + b) * N; for (int i = 0; i < n; i++) { l[i] += g[2 * i]; l[i + n] += g[2 * i + 1]; }
      F x = c[b] * (t[j * B + b] - (j ? t[(j - 1) * B + b] : 0)) / ns[j];
      for (int s = 0; s < ns[j]; s++) { u--; const F *w = W + u * L; memcpy(q, l, 2 * n * sizeof(F));
        for (int k = K; k >= 1; k--) { F f = x / k; const F *p = w + (size_t)(k - 1) * 2 * n;
          for (int i = 0; i < n; i++) { F a = f * q[i + n], e = -f * q[i], *gr = GR + i * n, *gi = GI + i * n;      /* -i f q_i conj(p_j) */
            for (int m = 0; m < n; m++) { gr[m] += a * p[m] + e * p[m + n]; gi[m] += e * p[m] - a * p[m + n]; } }
          mulh(R, I, n, q, q + n, d, d + n);
          for (int i = 0; i < n; i++) { F a = d[i], e = d[i + n]; q[i] = l[i] + f * e; q[i + n] = l[i + n] - f * a; } }
        memcpy(l, q, 2 * n * sizeof(F)); } }
    F *G = GA + 2 * (size_t)b * N * N; for (int i = 0; i < n; i++) for (int m = 0; m < n; m++) { G[2 * ((size_t)i * N + m)] = GR[i * n + m]; G[2 * ((size_t)i * N + m) + 1] = GI[i * n + m]; }
    free(W); free(ns); free(R); }
}
