// A0(PA2)のアナログマイク -> 「ライトをつけて/消して」でLEDを操作 (CH32V003 単体、USB以外の割り込みなし)
//   タイマー1が128kHzでADCを起動 -> DMA(前半/後半) -> 8個ずつ足して16kHz(小さい音の細かさをかせぐ) -> 2倍 -> kws.h
//   「ライトをつけて」でLED(PC0)点灯、「ライトを消して」で消灯、PD5(TX/D15)に115200bpsで "light on 回数" / "light off 回数"、USB(HID)で状態を返す
#include "ch32fun.h"
#include "rv003usb.h"
static void poll(void);
#define KWS_IDLE() poll()
#define KWS_FEAT() (void)0                                      // 長い処理を分けるため、次の poll で呼ぶ
#include "kws.h"
#define OS 8
#define HALF (OS * 8)                                           // 128kHzで64個 = 16kHzで8個 = 0.5ms
static union { uint16_t ad[2 * HALF]; uint8_t rx[128]; int16_t s[64]; } B;   // 試験中はUSBの受け皿に使う
enum { MIC, TEST, CAP };
static struct __attribute__((packed, aligned(4))) {             // 48バイト。PCの pc/kws.py と同じ並び
  uint8_t id, mode; uint16_t frames; uint16_t det, over; uint8_t rxn, done; uint16_t avg; int32_t last;   // ここまで16バイトだけ読めば足りる(USBの負担が軽い)
  int32_t score[4]; uint16_t dc, lo, hi, stack, tnet, tblk; uint32_t end;                                             // dc, lo, hi はADC8回の和(0..8184)。時間はus
} S;
_Static_assert(sizeof S == 48, "size");
static volatile uint8_t head[4], cmd; static uint8_t half2; static int32_t dc; static uint16_t lo, hi, fn; static uint32_t sum, blk, last;
extern uint32_t _ebss; extern char _eusrstack;
#define PAINT 0xC5C5C5C5u
static uint16_t cap; static volatile uint8_t page;
static void feed(int16_t x) { if (cap) { ((int16_t *)&K)[512 - cap] = x; cap--; if (!cap) S.mode = CAP; } else if (S.mode != CAP) kws_push(x); }
static void poll(void) {                                        // たまった0.5ms分を処理。どこから何度呼んでもよい
  if (S.mode != MIC) return;
  if (K.due && !cap) { kws_feat(); return; }
  uint32_t f = DMA1->INTFR; if (!(f & (half2 ? DMA1_IT_TC1 : DMA1_IT_HT1))) return;
  uint32_t t = SysTick->CNT; DMA1->INTFCR = half2 ? DMA1_IT_TC1 : DMA1_IT_HT1; int16_t v[HALF / OS]; const uint16_t *a = B.ad + (half2 ? HALF : 0);
  for (uint8_t i = 0; i < HALF / OS; i++, a += OS) v[i] = a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
  uint16_t left = DMA1_Channel1->CNTR; if ((left > HALF) != half2 || t - last > 47000) S.over++; last = t;   // 読み終わる前にDMAが戻った/前回から1ms近い = 取りこぼし
  half2 ^= 1; if (dc < 0) dc = (int32_t)v[0] << 11;
  for (uint8_t i = 0; i < HALF / OS; i++) {
    int32_t x = v[i]; if (x < lo) lo = x; if (x > hi) hi = x; x = (x << 11) - dc; dc += x >> 10; x >>= 7; if (x > 32767) x = 32767; if (x < -32768) x = -32768;
    sum += x < 0 ? -x : x; feed(x);
  }
  fn += HALF / OS; if (fn >= 1024) { S.lo = lo; S.hi = hi; S.dc = dc >> 11; S.avg = sum >> 10; lo = 65535; hi = 0; sum = 0; fn = 0; }
  t = SysTick->CNT - t; if (t > blk) blk = t;
}
static void mic_on(void) {
  DMA1_Channel1->CFGR = 0; TIM1->CTLR1 = 0; ADC1->CTLR2 = 0; kws_reset(); half2 = 0; dc = -1; lo = 65535; hi = 0; sum = 0; fn = 0; last = SysTick->CNT;
  RCC->APB2PRSTR = RCC_APB2Periph_ADC1; RCC->APB2PRSTR = 0;
  ADC1->SAMPTR2 = 6 << (3 * 0);                                 // A0 = チャネル0、73クロック(12MHzで7us/回)
  ADC1->RSQR1 = 0; ADC1->RSQR3 = 0; ADC1->CTLR2 = ADC_ADON; Delay_Us(10);
  ADC1->CTLR2 |= ADC_RSTCAL; while (ADC1->CTLR2 & ADC_RSTCAL); ADC1->CTLR2 |= ADC_CAL; while (ADC1->CTLR2 & ADC_CAL);
  DMA1_Channel1->PADDR = (uint32_t)&ADC1->RDATAR; DMA1_Channel1->MADDR = (uint32_t)B.ad; DMA1_Channel1->CNTR = 2 * HALF; DMA1->INTFCR = 15;
  DMA1_Channel1->CFGR = DMA_CFGR1_MINC | DMA_CFGR1_PSIZE_0 | DMA_CFGR1_MSIZE_0 | DMA_CFGR1_CIRC | DMA_CFGR1_EN | DMA_CFGR1_PL;
  ADC1->CTLR2 = ADC_ADON | ADC_DMA | ADC_EXTTRIG;               // EXTSEL=0: TIM1のTRGO
  TIM1->PSC = 0; TIM1->ATRLR = 48000000 / 16000 / OS - 1; TIM1->CTLR2 = TIM_MMS_1; TIM1->SWEVGR = TIM_UG; S.mode = MIC; last = SysTick->CNT; TIM1->CTLR1 = TIM_CEN;
}
static void tx(char c) { while (!(USART1->STATR & USART_FLAG_TXE)) poll(); USART1->DATAR = c; }
static void say(uint8_t c, uint16_t n) {                        // "light on 12\n" / "light off 13\n"
  for (const char *p = c == 1 ? "light on " : "light off "; *p; p++) tx(*p);
  static const uint16_t T[] = {10000, 1000, 100, 10, 1}; uint8_t on = 0; for (uint8_t i = 0; i < 5; i++) { char c = '0'; while (n >= T[i]) { n -= T[i]; c++; } if (c != '0' || i == 4) on = 1; if (on) tx(c); } tx('\r'); tx('\n');
}
void usb_handle_hid_set_report_start(struct usb_endpoint *e, int n, uint32_t v) { e->max_len = (v & 0xff) == 0xaa && n <= 128 ? n : 0; }
void usb_handle_hid_get_report_start(struct usb_endpoint *e, int n, uint32_t v) { e->opaque = (v & 0xff) == 0xac ? (uint8_t *)&K + (page << 6) : (uint8_t *)&S; int m = (v & 0xff) == 0xac ? 64 : sizeof S; e->max_len = n > m ? m : n; }
void usb_handle_user_data(struct usb_endpoint *e, int ep, uint8_t *d, int n, struct rv003usb_internal *ist) {
  int o = e->count << 3; if (ep || o >= (int)e->max_len) return;
  if (!o) *(uint32_t *)head = *(uint32_t *)d;
  if (S.mode == TEST) { ((uint32_t *)(B.rx + o))[0] = ((uint32_t *)d)[0]; ((uint32_t *)(B.rx + o))[1] = ((uint32_t *)d)[1]; }
  e->count++; if (o + 8 >= (int)e->max_len) { cmd = head[1]; S.rxn++; }
}
static void to_boot(void) {                                     // 書き込み待ちへ。リセットボタンを押した印(PINRSTF)が残っていないとブートローダーはすぐ戻ってくる
  NVIC_DisableIRQ(EXTI7_0_IRQn); GPIOD->BSHR = 1 << (16 + 4); GPIOD->CFGLR = (GPIOD->CFGLR & ~(0xf << (4 * 4))) | GPIO_CFGLR_OUT_10Mhz_PP << (4 * 4); Delay_Ms(300); NVIC_SystemReset();
}
static void next_boot(void) { FLASH->KEYR = FLASH_KEY1; FLASH->KEYR = FLASH_KEY2; FLASH->BOOT_MODEKEYR = FLASH_KEY1; FLASH->BOOT_MODEKEYR = FLASH_KEY2; FLASH->STATR = 1 << 14; FLASH->CTLR = CR_LOCK_Set; }   // 次のリセットはブートローダーから(メーカー資料の方法。フラッシュの中身は変えない)
int main(void) {
  SystemInit(); { uint32_t *p = &_ebss, *q = (uint32_t *)((uint32_t)__builtin_frame_address(0) - 64); while (p < q) *p++ = PAINT; }
  RCC->APB2PCENR |= RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOC | RCC_APB2Periph_GPIOD | RCC_APB2Periph_AFIO | RCC_APB2Periph_ADC1 | RCC_APB2Periph_TIM1 | RCC_APB2Periph_USART1; RCC->AHBPCENR |= RCC_AHBPeriph_DMA1;
  AFIO->PCFR1 &= ~AFIO_PCFR1_PA12_REMAP;                        // PA1/PA2 を発振子ではなく普通のピンに
  RCC->CFGR0 = (RCC->CFGR0 & ~RCC_ADCPRE) | RCC_ADCPRE_DIV4;    // ADC 12MHz
  GPIOA->CFGLR &= ~(0xf << (4 * 2)); GPIOC->CFGLR = (GPIOC->CFGLR & ~0xf) | GPIO_CFGLR_OUT_10Mhz_PP; GPIOC->BSHR = 1 << 16;
  GPIOD->CFGLR = (GPIOD->CFGLR & ~(0xf << (4 * 5))) | GPIO_CFGLR_OUT_10Mhz_AF_PP << (4 * 5); USART1->BRR = 48000000 / 115200; USART1->CTLR1 = USART_CTLR1_TE | USART_CTLR1_UE;
  S.id = 0xab; S.end = 0x33534d4b;
  GPIOD->BSHR = 1 << (16 + 4); GPIOD->CFGLR = (GPIOD->CFGLR & ~(0xf << (4 * 4))) | GPIO_CFGLR_OUT_10Mhz_PP << (4 * 4); Delay_Ms(100); usb_setup();      // D-を0.1秒下げてPCに挿し直しと思わせる
  next_boot(); mic_on();
  for (;;) {
    poll();
    if (cmd) {                                                  // USBからの命令。M: マイク  T: 試験  A: 音(試験中)  Z: 数をゼロに
      uint8_t c = cmd, n = head[2]; cmd = 0;
      if (c == 'T') { TIM1->CTLR1 = 0; DMA1_Channel1->CFGR = 0; S.mode = TEST; kws_reset(); S.frames = S.det = 0; }
      if (c == 'M') { S.frames = S.det = S.over = 0; mic_on(); }
      if (c == 'C') { S.mode = MIC; cap = 0; mic_on(); for (uint8_t i = 0; i < 150; ) { uint8_t h = half2; poll(); if (half2 != h) i++; } cap = 512; }   // 生の音512サンプル(32ms)を取り、K の場所に置いて止まる
      if (c == 'B') to_boot();
      if (c == 'P') page = n;                                   // 0xac で読む場所
      if (c == 'Z') { S.det = S.over = 0; blk = 0; S.tnet = 0; }
      if (c == 'A' && S.mode == TEST) for (uint8_t i = 0; i < n && i < 62; i++) { uint32_t t = SysTick->CNT; kws_push(B.s[2 + i]); if (K.due) kws_feat(); t = SysTick->CNT - t; if (t > blk) blk = t; }
      S.done = S.rxn;
    }
    if (K.ready && !cap && S.mode != CAP) {
      uint32_t t = SysTick->CNT; kws_net(); t = SysTick->CNT - t; t /= 48; if (t > S.tnet) S.tnet = t; S.tblk = blk / 48; S.last = kws_out[0];
      S.score[0] = kws_out[0]; S.score[1] = kws_out[1]; __asm__ volatile("" ::: "memory"); S.frames++; uint8_t r = kws_judge();
      if (r) { S.det++; S.score[2] = r; S.score[3] += r == 1 ? 1 : 65536; GPIOC->BSHR = r == 1 ? 1 : 1 << 16; say(r, S.det); }   // LEDは次の命令までそのまま。score[2]=最後の命令、[3]=つけての回数|消しての回数<<16
      const uint32_t *p = &_ebss; while (*p == PAINT) p++; S.stack = (p - &_ebss) << 2;           // 使われなかったRAM
    }
  }
}
