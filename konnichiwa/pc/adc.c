// 音(int16) -> CH32V003のADC(10bit、4回足し)と直流取りをまねる -> kws.h -> 点。 adc 倍率 雑音(LSB) [1サンプルに足す回数4か8] [デジタルの倍率 2^n]
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../fw/kws.h"
static double rnd(void) { return (rand() + .5) / (RAND_MAX + 1.); }
int main(int c, char **v) {
  double g = atof(v[1]), no = atof(v[2]); int os = c > 3 ? atoi(v[3]) : 4, sh = c > 4 ? atoi(v[4]) : 0; int16_t s; int32_t dc = -1; double pr = 0; kws_reset(); srand(1);
  while (fread(&s, 2, 1, stdin)) {
    int a = 0; for (int i = 0; i < os; i++) { double y = pr + (s - pr) * i / os; int q = floor(512.3 + y * g / 64 + no * sqrt(-2 * log(rnd())) * cos(6.283185307 * rnd())); a += q < 0 ? 0 : q > 1023 ? 1023 : q; } pr = s; if (os == 8) a = a; 
    if (dc < 0) dc = (int32_t)a << (os == 8 ? 11 : 12); int32_t x = ((int32_t)a << (os == 8 ? 11 : 12)) - dc; dc += x >> 10; x >>= 8 - sh; if (x > 32767) x = 32767; if (x < -32768) x = -32768;
    kws_push(x); if (K.ready) { int32_t z = kws_net(); fwrite(&z, 4, 1, stdout); }
  }
}
