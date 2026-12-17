// Annealing search for a circulant weighing matrix CW(n, s^2) fixed by a group
// of multipliers. Usage: cwsa n s seed iters restarts g1 [g2 ...]
// Prints "P: ..." and "N: ..." (positions of +1 and -1) and exits 0 on a hit.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned long long S;
static inline unsigned long long rnd(void) {
  S ^= S << 13; S ^= S >> 7; S ^= S << 17; return S;
}
static inline double uni(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

int main(int argc, char **argv) {
  if (argc < 7) return 2;
  int n = atoi(argv[1]), s = atoi(argv[2]), k = s * s;
  S = 88172645463325252ULL ^ (strtoull(argv[3], 0, 10) * 0x9E3779B97F4A7C15ULL);
  long iters = atol(argv[4]);
  int restarts = atoi(argv[5]), ng = argc - 6, g[16];
  for (int i = 0; i < ng && i < 16; i++) g[i] = atoi(argv[6 + i]) % n;

  int *orb = malloc(n * sizeof(int)), *stack = malloc(n * sizeof(int)), m = 0;
  for (int i = 0; i < n; i++) orb[i] = -1;
  for (int i = 0; i < n; i++) {
    if (orb[i] >= 0) continue;
    int top = 0; stack[top++] = i; orb[i] = m;
    while (top) {
      int x = stack[--top];
      for (int j = 0; j < ng; j++) {
        int y = (int)((long)x * g[j] % n);
        if (orb[y] < 0) { orb[y] = m; stack[top++] = y; }
      }
    }
    m++;
  }
  int *rep = malloc(m * sizeof(int)), *size = calloc(m, sizeof(int));
  for (int i = n - 1; i >= 0; i--) { rep[orb[i]] = i; size[orb[i]]++; }
  fprintf(stderr, "orbits %d\n", m);
  if (m > 400) return 3;

  int *M = calloc((size_t)m * m * m, sizeof(int));
#define MM(D, a, b) M[((size_t)(D) * m + (a)) * m + (b)]
  for (int D = 0; D < m; D++)
    for (int i = 0; i < n; i++) MM(D, orb[i], orb[(i + rep[D]) % n])++;

  int *c = malloc(m * sizeof(int));
  long *R = malloc((size_t)m * m * sizeof(long)), *L = malloc((size_t)m * m * sizeof(long));
  long *A = malloc(m * sizeof(long)), *T = calloc(m, sizeof(long)), *nA = malloc(m * sizeof(long));
  T[orb[0]] = k;
  double t0 = getenv("T0") ? atof(getenv("T0")) : k, t1 = getenv("T1") ? atof(getenv("T1")) : 0.25, cool = pow(t1 / t0, 1.0 / iters);

  for (int r = 0; r < restarts; r++) {
    for (int a = 0; a < m; a++) {
      double u = uni();
      c[a] = u < 0.5 * k / n ? 1 : u < (double)k / n ? -1 : 0;
    }
    long E = 0;
    for (int D = 0; D < m; D++) {
      A[D] = 0;
      for (int a = 0; a < m; a++) {
        long x = 0, y = 0;
        for (int b = 0; b < m; b++) { x += MM(D, a, b) * c[b]; y += MM(D, b, a) * c[b]; }
        R[(size_t)D * m + a] = x; L[(size_t)D * m + a] = y; A[D] += c[a] * x;
      }
      E += size[D] * (A[D] - T[D]) * (A[D] - T[D]);
    }
    double t = t0;
    long best = E;
    for (long it = 0; it < iters && E; it++, t *= cool) {
      int a = rnd() % m, v = c[a] + 1 + (rnd() & 1);
      if (v > 1) v -= 3;
      int d = v - c[a];
      long nE = 0;
      for (int D = 0; D < m; D++) {
        long x = A[D] + d * (R[(size_t)D * m + a] + L[(size_t)D * m + a]) + d * d * MM(D, a, a);
        nA[D] = x; nE += size[D] * (x - T[D]) * (x - T[D]);
      }
      if (nE <= E || uni() < exp((E - nE) / t)) {
        for (int D = 0; D < m; D++) {
          A[D] = nA[D];
          long *Rr = R + (size_t)D * m, *Lr = L + (size_t)D * m;
          for (int b = 0; b < m; b++) { Rr[b] += d * MM(D, b, a); Lr[b] += d * MM(D, a, b); }
        }
        c[a] = v; E = nE;
        if (E < best) best = E;
      }
    }
    fprintf(stderr, "restart %d best %ld\n", r, best);
    if (!E) {
      for (int sign = 1; sign >= -1; sign -= 2) {
        printf(sign > 0 ? "P:" : "N:");
        for (int i = 0; i < n; i++) if (c[orb[i]] == sign) printf(" %d", i);
        printf("\n");
      }
      return 0;
    }
  }
  return 1;
}
