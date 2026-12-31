// CH32V003の小さな模擬器: 書き込むのと同じ main.bin をPCで動かす。CPU命令(RV32EC)、ADC+DMA(128kHz)、USART、SysTick。USBはパケット処理関数を直接呼ぶ
// sim main.bin nm.txt 音.s16 [mic 振幅倍率x1000 雑音LSBx1000 | usb]  -> 標準出力に点(int32)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
typedef uint32_t u32; typedef int32_t i32; static uint8_t F[16384], R[2048]; static u32 x[16], pc; static uint64_t cyc; static u32 per[1 << 16]; static u32 minsp = ~0u, mepc; static int bad;
static struct { char n[48]; u32 a; } sy[2000]; static int ns; static u32 sym(const char *n) { for (int i = 0; i < ns; i++) if (!strcmp(sy[i].n, n)) return sy[i].a; fprintf(stderr, "記号なし %s\n", n); exit(1); }
static int16_t *au; static long nau; static double gain = 1, nois = 0; static u32 dmact, flags; static uint64_t next, txfree; static long nadc; static int micon; static char tx[1 << 16]; static int ntx;
static double rnd(void) { return (rand() + .5) / (RAND_MAX + 1.); }
static void die(const char *m, u32 a) { fprintf(stderr, "停止: %s 番地%08x pc=%08x cyc=%llu\n", m, a, pc, (unsigned long long)cyc); exit(3); }
static u32 *P(u32 a) { return &per[((a >> 2) & 0x7fff) | (a >> 28 == 0xe ? 0x8000 : 0)]; }
#define DM 0x40020000
#define OSR 8
static u32 prd(u32 a) {
  if (a == 0xE000F008) return cyc; if (a == DM) return flags; if (a == DM + 0xc) return dmact; if (a == 0x40021000) return *P(a) | 0x02020002; if (a == 0x40021004) return (*P(a) & ~0xcu) | (*P(a) & 3) << 2;
  if (a == 0x40012408) return *P(a) & ~0xcu; if (a == 0x40013800) return cyc >= txfree ? 0xc0 : 0; if (a == 0x40011408) return 0x10; if (a == 0x4002200C) return 0; return *P(a);
}
static void pwr(u32 a, u32 v) {
  *P(a) = v; if (a == DM + 4) flags &= ~v; if (a == DM + 0xc) dmact = v; if (a == 0x40013804) { tx[ntx++ & 65535] = v; txfree = cyc + 4167; }
  if (a == 0x40012C00) { int on = v & 1; if (on && !micon) next = cyc + 375; micon = on; }
}
static u32 ld(u32 a, int n, int sg) {
  uint8_t *p; if (a < 16384) { p = F + a; cyc += 2; } else if (a - 0x20000000u < 2048) { p = R + (a - 0x20000000u); cyc++; } else if (a >> 28 == 4 || a >> 28 == 0xe) { cyc += 2; u32 v = prd(a & ~3u) >> (8 * (a & 3)); return n == 4 ? v : n == 2 ? (sg ? (u32)(int16_t)v : (uint16_t)v) : (sg ? (u32)(int8_t)v : (uint8_t)v); } else if (a - 0x1ffff000u < 0x1000) return ~0u; else die("読み", a), p = 0;
  if (a & (n - 1)) die("ずれた読み", a); u32 v = 0; memcpy(&v, p, n); return sg ? n == 1 ? (u32)(int8_t)v : (u32)(int16_t)v : v;
}
static void st(u32 a, u32 v, int n) { if (a & (n - 1)) die("ずれた書き", a); if (a - 0x20000000u < 2048) { memcpy(R + (a - 0x20000000u), &v, n); cyc++; } else if (a >> 28 == 4 || a >> 28 == 0xe) { cyc++; if (n != 4) { u32 o = prd(a & ~3u), m = (n == 2 ? 0xffffu : 0xffu) << (8 * (a & 3)); v = (o & ~m) | ((v << (8 * (a & 3))) & m); } pwr(a & ~3u, v); } else die("書き", a); }
static void adc(void) {
  while (micon && cyc >= next) {
    next += *P(0x40012C2C) + 1; long i = nadc / OSR; double f = (nadc % OSR) / (double)OSR, s = i + 1 < nau ? au[i] * (1 - f) + au[i + 1] * f : 0; nadc++;
    if (!(*P(DM + 8) & 1)) continue; double g = nois ? nois * sqrt(-2 * log(rnd())) * cos(6.283185307 * rnd()) : 0; int v = (int)floor(512.3 + s * gain / 64 + g); v = v < 0 ? 0 : v > 1023 ? 1023 : v;
    u32 n = *P(DM + 0xc), k = n - dmact; uint16_t h = v; memcpy(R + (*P(DM + 0x14) - 0x20000000u) + 2 * k, &h, 2); if (--dmact == n / 2) flags |= 4; if (!dmact) { dmact = n; flags |= 2; }
  }
}
#define SX(v, b) ((i32)((u32)(v) << (32 - (b))) >> (32 - (b)))
static u32 rg(int r) { if (r > 15) die("x16以上", r); return x[r]; } static void wr(int r, u32 v) { if (r > 15) die("x16以上", r); if (r) x[r] = v; if (r == 2 && v < minsp && v >= 0x20000000u) minsp = v; }
#define J(t) (npc = (t), cyc += 4)
static void step(void) {
  adc(); uint16_t h; memcpy(&h, F + (pc & 16383), 2); if (pc >= 16384) die("実行番地", pc); u32 i, npc;
  if ((h & 3) == 3) {
    memcpy(&i, F + pc, 4); npc = pc + 4; cyc += 2; int rd = i >> 7 & 31, r1 = i >> 15 & 31, r2 = i >> 20 & 31, f3 = i >> 12 & 7; i32 I = (i32)i >> 20;
    switch (i & 127) {
      case 0x37: wr(rd, i & ~0xfffu); break; case 0x17: wr(rd, pc + (i & ~0xfffu)); break;
      case 0x6f: { i32 o = SX((i >> 31) << 20 | (i >> 12 & 255) << 12 | (i >> 20 & 1) << 11 | (i >> 21 & 1023) << 1, 21); wr(rd, npc); J(pc + o); break; }
      case 0x67: { u32 t = (rg(r1) + I) & ~1u; wr(rd, npc); J(t); break; }
      case 0x63: { i32 o = SX((i >> 31) << 12 | (i >> 7 & 1) << 11 | (i >> 25 & 63) << 5 | (i >> 8 & 15) << 1, 13); u32 a = rg(r1), b = rg(r2); int c = f3 == 0 ? a == b : f3 == 1 ? a != b : f3 == 4 ? (i32)a < (i32)b : f3 == 5 ? (i32)a >= (i32)b : f3 == 6 ? a < b : a >= b; if (c) J(pc + o); break; }
      case 0x03: wr(rd, ld(rg(r1) + I, 1 << (f3 & 3), f3 < 2)); break;
      case 0x23: st(rg(r1) + ((I & ~31) | rd), rg(r2), 1 << f3); break;
      case 0x13: case 0x33: { u32 a = rg(r1), b = (i & 32) ? rg(r2) : (u32)I, v; int alt = i >> 30 & 1; if ((i & 32) && (i >> 25 & 1)) die("掛け算命令", i);
        switch (f3) { case 0: v = (i & 32) && alt ? a - b : a + b; break; case 1: v = a << (b & 31); break; case 2: v = (i32)a < (i32)b; break; case 3: v = a < b; break; case 4: v = a ^ b; break; case 5: v = alt ? (u32)((i32)a >> (b & 31)) : a >> (b & 31); break; case 6: v = a | b; break; default: v = a & b; } wr(rd, v); break; }
      case 0x0f: break;
      case 0x73: if (i == 0x30200073) { npc = mepc; } else { if (i >> 20 == 0x341 && f3 == 1) mepc = rg(r1); wr(rd, 0); } break;
      default: die("未知の命令", i);
    }
  } else {
    npc = pc + 2; cyc++; int f = h >> 13, rd = h >> 7 & 31, r2 = h >> 2 & 31, a = 8 + (h >> 7 & 7), b = 8 + (h >> 2 & 7); i32 im = SX((h >> 12 & 1) << 5 | r2, 6);
    switch ((h & 3) << 3 | f) {
      case 0: if (!h) die("命令0", 0); wr(b, x[2] + ((h >> 7 & 15) << 6 | (h >> 11 & 3) << 4 | (h >> 5 & 1) << 3 | (h >> 6 & 1) << 2)); break;
      case 2: wr(b, ld(rg(a) + ((h >> 5 & 1) << 6 | (h >> 10 & 7) << 3 | (h >> 6 & 1) << 2), 4, 0)); break;
      case 6: st(rg(a) + ((h >> 5 & 1) << 6 | (h >> 10 & 7) << 3 | (h >> 6 & 1) << 2), rg(b), 4); break;
      case 8: wr(rd, rg(rd) + im); break;
      case 9: case 13: { i32 o = SX((h >> 12 & 1) << 11 | (h >> 8 & 1) << 10 | (h >> 9 & 3) << 8 | (h >> 6 & 1) << 7 | (h >> 7 & 1) << 6 | (h >> 2 & 1) << 5 | (h >> 11 & 1) << 4 | (h >> 3 & 7) << 1, 12); if (f == 1) wr(1, npc); J(pc + o); break; }
      case 10: wr(rd, im); break;
      case 11: if (rd == 2) wr(2, x[2] + SX((h >> 12 & 1) << 9 | (h >> 3 & 3) << 7 | (h >> 5 & 1) << 6 | (h >> 2 & 1) << 5 | (h >> 6 & 1) << 4, 10)); else wr(rd, (u32)im << 12); break;
      case 12: switch (h >> 10 & 3) { case 0: x[a] >>= r2; break; case 1: x[a] = (i32)x[a] >> r2; break; case 2: x[a] &= im; break; default: switch (h >> 5 & 3) { case 0: x[a] -= x[b]; break; case 1: x[a] ^= x[b]; break; case 2: x[a] |= x[b]; break; case 3: x[a] &= x[b]; } } break;
      case 14: case 15: { i32 o = SX((h >> 12 & 1) << 8 | (h >> 5 & 3) << 6 | (h >> 2 & 1) << 5 | (h >> 10 & 3) << 3 | (h >> 3 & 3) << 1, 9); if ((x[a] == 0) == (f == 6)) J(pc + o); break; }
      case 16: wr(rd, rg(rd) << r2); break;
      case 18: wr(rd, ld(x[2] + ((h >> 2 & 3) << 6 | (h >> 12 & 1) << 5 | (h >> 4 & 7) << 2), 4, 0)); break;
      case 20: if (!(h >> 12 & 1)) { if (!r2) J(rg(rd) & ~1u); else wr(rd, rg(r2)); } else { if (!r2) { if (!rd) die("ebreak", 0); u32 t = rg(rd) & ~1u; wr(1, npc); J(t); } else wr(rd, rg(rd) + rg(r2)); } break;
      case 22: st(x[2] + ((h >> 7 & 3) << 6 | (h >> 9 & 15) << 2), rg(r2), 4); break;
      default: die("未知の短い命令", h);
    }
  }
  x[0] = 0; pc = npc;
}
static u32 A_S, A_ist, A_data;
static void isr(u32 fn, u32 a0, const void *pkt, int n, u32 a2, u32 a3) {        // USB割り込みと同じ深さまでスタックを使って関数を呼ぶ
  u32 sv[16], sp = pc; memcpy(sv, x, 64); wr(2, x[2] - 80); u32 buf = x[2] + 60; if (n) memcpy(R + (buf - 0x20000000u), pkt, n); x[10] = a0; x[11] = buf; x[12] = a2; x[13] = a3; x[14] = A_ist; x[1] = 0x3ffe; pc = fn; long g = 0; while (pc != 0x3ffe) { step(); if (++g > 2000000) die("USB処理が戻らない", fn); } memcpy(x, sv, 64); pc = sp;
}
static void data(const uint8_t *p, int n, int setup) { u32 *ist = (u32 *)(R + (A_ist - 0x20000000u)); ist[0] = 0; if (setup) { ist[2] = 1; ist[7] = 1; ist[8] = 0; ist[11] = 0; ist[14] = 0; } isr(A_data, 0, p, 8, ist[8], n + 3); }
static void send(const uint8_t *p, int n) { uint8_t s[8] = {0x21, 9, 0xaa, 3, 0, 0, n, n >> 8}; data(s, 8, 1); for (int i = 0; i < n; i += 8) { uint8_t b[8] = {0}; memcpy(b, p + i, n - i < 8 ? n - i : 8); data(b, n - i < 8 ? n - i : 8, 0); for (int k = 0; k < 500; k++) step(); } }
int main(int c, char **v) {
  FILE *f = fopen(v[1], "rb"); memset(F, 0xff, sizeof F); if (!fread(F, 1, 16384, f)) return 1; fclose(f); f = fopen(v[2], "r"); char t; while (ns < 2000 && fscanf(f, "%x %c %47s", &sy[ns].a, &t, sy[ns].n) == 3) ns++; fclose(f);
  f = fopen(v[3], "rb"); fseek(f, 0, SEEK_END); nau = ftell(f) / 2; rewind(f); au = malloc(2 * nau + 4); nau = fread(au, 2, nau, f); int usb = !strcmp(v[4], "usb"); if (!usb) { gain = atof(v[5]) / 1000; nois = atof(v[6]) / 1000; }
  A_S = sym("S") - 0x20000000u; A_ist = sym("rv003usb_internal_data"); A_data = sym("usb_pid_handle_data"); for (int i = 0; i < 2048; i++) R[i] = rand();
  uint16_t fr = 0; u32 lim = nau / 640 + 2; long done = 0; uint8_t p[128] = {0xaa, 'T'};
#define OUT() do { uint16_t q; memcpy(&q, R + A_S + 2, 2); if (q != fr) { fwrite(R + A_S + 16 + 4 * ((q - 1) & 3), 4, 1, stdout); fr = q; } } while (0)
  if (usb) {
    while (cyc < 48000 * 250) step(); send(p, 8); fr = 0; while (R[A_S + 9] != R[A_S + 8]) step();
    for (done = 0; done < nau; done += 62) { int n = nau - done < 62 ? nau - done : 62; p[1] = 'A'; p[2] = n; memcpy(p + 4, au + done, 2 * n); send(p, 128); while (R[A_S + 9] != R[A_S + 8]) step(); for (int k = 0; k < 90000 && n; k++) { step(); OUT(); } }
  } else { int pk = 0; while (nadc < nau * OSR) { step(); OUT(); if (cyc / 480000 != (u32)pk) { pk = cyc / 480000; uint8_t z[8] = {0xa1, 1, 0xab, 3, 0, 0, 64, 0}; if (cyc > 48000 * 200) data(z, 8, 1); } } }
  uint16_t *u = (uint16_t *)(R + A_S); u32 *w = (u32 *)(R + A_S); fflush(stdout); (void)lim;
  fprintf(stderr, "フレーム %u 検出 %u 取りこぼし %u | 中心 %u 最小 %u 最大 %u 平均振れ %u | 使われなかったRAM %u バイト(最低sp %08x) | 網 %uus(%.2fms) 音の処理の最長 %uus クロックから換算 | 送信 [%.60s]\n", u[1], u[2], u[3], u[16], u[17], u[18], u[5], u[19], minsp, u[20], u[20] / 1000., u[21], tx);
}
