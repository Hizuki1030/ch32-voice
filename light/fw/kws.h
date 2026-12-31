// 16kHzの音 -> 「こんにちは」の点。掛け算・割り算なし、状態はすべて struct kws の中。PCとCH32V003で同じものを使う
// Python の shrike/arch/fir3/export.py gold() と1の位まで同じ答えになる
#pragma once
#include <stdint.h>
#include <string.h>
#include "model.h"
#define OCT 5
struct kws {
  int16_t h[OCT][32];                       // オクターブごとの直近32サンプル(間引きFIRと帯域FIRで共用)
  uint32_t e[NB];                           // 40ms分の強さの合計
  uint16_t fl[NB];                          // 雑音の床
  uint8_t s1[(K1 - 1) * D1][NC], s2[(K2 - 1) * D2][NC], s3[(K3 - 1) * D3][NC];   // 途中の値の履歴
  uint8_t q[NB], y[NC], z[NC];                                      // 網の入力と、1層分の置き場2つ
  uint16_t n; uint8_t m, first, ready, due, i1, i2, i3;
  int32_t p[16];
};
static struct kws K;
static void kws_judge0(void); static void kws_reset(void) { memset(&K, 0, sizeof K); kws_judge0(); K.m = 8; K.first = 1; }    // 最初の区切りは384サンプル目(Python側と同じ)
static inline int16_t half(const int16_t *h, uint8_t i) {                          // 半分に間引くFIR (-4 0 32 56 32 0 -4)/128
#define X(k) h[(i - (k)) & 31]
  int32_t a = X(0) + X(6), b = X(2) + X(4), c = X(3); return ((c << 4) - (c << 1) + (b << 3) - a) >> 5;
#undef X
}
static void kws_bands(void) {
  uint8_t i = (K.n - 1) & 31; uint32_t *e = K.e + 20;
  for (uint8_t o = 0, k = i; o < OCT; o++, e -= 5) {
    const int16_t *h = K.h[o]; uint8_t j = k + 1; for (uint8_t t = 0; t < 16; t++) K.p[t] = h[(k - t) & 31] + h[(j + t) & 31];
    fir5(K.p, e); k = ((K.n >> (o + 1)) - 1) & 31;
  }
}
static void kws_feat(void) {                                                       // 対数 -> 床からの高さ 0..31 (x4)
  for (uint8_t b = 0; b < NB; b++) {
    uint32_t v = K.e[b]; K.e[b] = 0; if (!v) v = 1; int x = 31 * 8; while (!(v >> 31)) { v += v; x -= 8; } x += (v >> 28) & 7; x <<= 2;
    int f = K.first ? x : K.fl[b] + 1; if (f > x) f = x; K.fl[b] = f; int d = ((x - f) >> 3) - GATE; K.q[b] = d < 0 ? 0 : d > 31 ? 124 : d << 2;
  }
  K.first = 0; K.due = 0; K.ready = 1;
}
#ifndef KWS_FEAT
#define KWS_FEAT() kws_feat()                                                      // 次の帯域計算(32サンプル後)までに呼べばよい
#endif
static void kws_push(int16_t x) {                                                  // 1サンプル。640個ごとに K.ready = 1
  uint16_t n = K.n; K.h[0][n & 31] = x;
  for (uint8_t o = 0; o < OCT - 1 && (n & 1); o++) { int16_t v = half(K.h[o], n & 31); n >>= 1; K.h[o + 1][n & 31] = v; }
  K.n++; if (!(K.n & 31)) { kws_bands(); if (++K.m == 20) { K.m = 0; K.due = 1; KWS_FEAT(); } }
}
#ifndef KWS_IDLE
#define KWS_IDLE()
#endif
static const uint8_t *wp; static uint8_t wh;
static inline int32_t mac(int32_t s, int32_t x) {                                   // s += x * 次の4bit重み
  uint8_t w = wh ? *wp++ >> 4 : *wp; wh ^= 1; if (w & 1) s += x; x += x; if (w & 2) s += x; x += x; if (w & 4) s += x; x += x; if (w & 8) s -= x; return s;
}
static inline uint8_t act(int32_t v) { v >>= 3; return v < 0 ? 0 : v > 255 ? 255 : v; }
static __attribute__((noinline)) int32_t dot(const uint8_t *x, uint8_t n, int32_t s) { do s = mac(s, *x++); while (--n); KWS_IDLE(); return s; }
static __attribute__((noinline)) void dense(const uint8_t *x, uint8_t *y, uint8_t n, const int8_t *b) { for (uint8_t c = 0; c < NC; c++) y[c] = act(dot(x, n, b[c] << 4)); }
static __attribute__((noinline)) void dwise(uint8_t *hs, uint8_t len, uint8_t *pos, uint8_t k, uint8_t d, uint8_t *x) {   // 帯域ごとの時間方向。結果は x に上書き、入力は履歴へ
  uint8_t *w = hs; for (uint8_t i = *pos; i; i--) w += NC;                           // いちばん古い所 = 今回の書き込み先
  for (uint8_t c = 0; c < NC; c++) {
    uint8_t in = x[c], *r = w + c; int32_t s = mac(0, in);
    for (uint8_t t = 1; t < k; t++) { for (uint8_t g = d; g; g--) { r -= NC; if (r < hs) r += len * NC; } s = mac(s, *r); }
    w[c] = in; x[c] = act(s); KWS_IDLE();
  }
  if (++*pos == len) *pos = 0;
}
static int32_t kws_out[2];                                                          // [0]=ライトをつけて [1]=ライトを消して
static void kws_net(void) {                                                        // 40msに1回。点 > 0 が NCON 回続いたら検出
  wp = WT; wh = 0; K.ready = 0; uint8_t *a = K.y, *b = K.z;
  dense(K.q, a, NB, BI); dwise(K.s1[0], (K1 - 1) * D1, &K.i1, K1, D1, a); dense(a, b, NC, BI + NC); dwise(K.s2[0], (K2 - 1) * D2, &K.i2, K2, D2, b);
  dense(b, a, NC, BI + 2 * NC); dwise(K.s3[0], (K3 - 1) * D3, &K.i3, K3, D3, a); dense(a, b, NC, BI + 3 * NC);
  kws_out[0] = dot(b, NC, BI[4 * NC] << 4); kws_out[1] = dot(b, NC, BI[4 * NC + 1] << 4);
}
static struct { uint8_t h[2], hold, warm; } J;                                            // 判定。戻り値 0=なし 1=つけて 2=消して
static uint8_t kws_judge(void) {
  uint8_t w = kws_out[1] > kws_out[0], r = 0; if (J.hold) J.hold--; if (J.warm < 50) { J.warm++; return 0; }      // 起動後2秒は音の履歴がたまっていないので反応しない
 
  for (uint8_t c = 0; c < 2; c++) { if (kws_out[c] > 0 && w == c) { if (J.h[c] < NCON) J.h[c]++; } else J.h[c] = 0; if (J.h[c] >= NCON && !J.hold) r = c + 1; }
  if (r) J.hold = 25;
  return r;                                                    // 1秒は数え直さない
}
static void kws_judge0(void) { memset(&J, 0, sizeof J); }
