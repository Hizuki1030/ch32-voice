// 標準入力のint16音 -> 点(int32)を標準出力へ。PCで kws.h をそのまま動かす
#include <stdio.h>
#include "../fw/kws.h"
int main(int c, char **v) { int16_t x; kws_reset(); int n = 0; while (fread(&x, 2, 1, stdin)) { kws_push(x); if (K.ready) { kws_net(); int r = kws_judge(); if (c > 1) { if (r) printf("%d %d\n", n, r); } else fwrite(kws_out, 4, 2, stdout); n++; } } fprintf(stderr, "状態 %zu バイト\n", sizeof K); }
