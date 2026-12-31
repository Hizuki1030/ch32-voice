// 標準入力のint16音 -> 点(int32)を標準出力へ。PCで kws.h をそのまま動かす
#include <stdio.h>
#include "../fw/kws.h"
int main(void) { int16_t x; kws_reset(); while (fread(&x, 2, 1, stdin)) { kws_push(x); if (K.ready) { int32_t s = kws_net(); fwrite(&s, 4, 1, stdout); } } fprintf(stderr, "状態 %zu バイト\n", sizeof K); }
