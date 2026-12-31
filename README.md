# CH32V003 で音声認識

UIAPduino Pro Micro CH32V003 と、アナログマイク1個だけで動く音声認識です。PC にもネットにもつながず、マイコンの中だけで判定します。

| フォルダ | 反応する言葉 | 動き |
|---|---|---|
| `konnichiwa/` | 「こんにちは」 | LED が1秒つく |
| `light/` | 「ライトをつけて」「ライトを消して」 | LED がつく / 消える |

- FFT も掛け算命令も使わず、整数の足し算・引き算・ビットずらしだけで小さな CNN を動かします
- 重みは 4bit。学習データは、OpenRouter の音声生成モデルと VOICEVOX で作った合成音声です

## 配線

| マイク(アナログ出力、アンプつき) | UIAPduino |
|---|---|
| OUT | A0 (PA2) |
| VCC / GND | 電源 / GND |

プログラムは、信号が電源電圧の半分より少し低いあたり(実測で 327/1023)を中心に振れるマイクで試しました。音が小さいマイクでは精度が落ちます。LED は PC0、文字の出力は PD5(TX) 115200bps です。

## 書き込み (Linux x64)

```sh
sudo apt install build-essential git curl libusb-1.0-0-dev libudev-dev
./setup.sh                       # ch32fun、rv003usb、gcc を tools/ に取得(gcc は約430MBのダウンロード)
make -C light/fw                 # または make -C konnichiwa/fw
sudo cp 99-uiapduino-kws.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger
./flash.sh light/fw/main.bin     # 動かしたら、リセットボタンを押しながら USB を挿し、すぐ離す
```

`flash.sh` は、今入っているプログラムを2回読んで `backup/` に控えを取ってから書きます。戻すときは `./flash.sh backup/flash-日時.bin`。

様子を見る: `python3 light/pc/kws.py watch` / マイクの音量を見る: `python3 light/pc/kws.py mic 10`(`konnichiwa/pc/kws.py` も同じ)

## 仕組み

1. A0 を 128kHz で読み、8個ずつ足して 16kHz にする(DMA)
2. 半分に間引きながら同じ FIR を使い回し、25帯域の強さを出す
3. 40ms ごとに対数にして、周りの雑音の大きさを引く
4. 時間方向の小さな CNN(depthwise + pointwise を3段)で点数を出す
5. 2回続けて基準を超えたら反応。1秒間は数え直さない

判定の本体は `*/fw/kws.h` で、マイコンと PC で同じものを使います。

## 大きさと成績

| | こんにちは | ライト |
|---|---|---|
| フラッシュ (16KB) | 8,280 バイト | 7,904 バイト |
| 静的RAM (2KB) | 1,716 バイト | 1,752 バイト |
| CNN 1回 (40msごと、模擬器) | 6.8ms | 5.0ms |
| 検出率(合成音声のテスト) | 80.3% | つけて 79.1% / 消して 78.3% |
| 誤反応(同) | 0.87回/分 | 0.95回/分 |
| つけて/消しての取り違え(同) | - | 0.9% |

- 成績は、静か・小声・雑音 10dB・雑音 20dB の平均を PC で計算したものです。声の一部は、学習に使っていない提供元の音声です
- 静かな条件に限ると、「ライト」は 91〜98% です。雑音 10dB では 39〜65% まで下がります
- 誤反応は、似た言葉も含めて話し続ける音声で数えたものです
- **実機で人の声に反応することは確認しましたが、実機での正解率は測っていません**

## 計算の照合

```sh
pip install numpy torch
light/build.sh b1 1.0256996988766218 1.23828125 2                                  # 重み→model.h、ビルド、照合
konnichiwa/pc/build.sh && (cd konnichiwa && python3 pc/t_match.py && pc/t_sim.sh)
```

Python と C の点数、そして書き込むものと同じ機械語を CPU の模擬器で動かした点数が、1の位まで同じかを確かめます。重みを1つ壊した版が不一致になることも確かめます。

## 学習

学習済みの重みは `voice/arch/m/r_c27k8_L1.pt` と `voice/light/m/b1.pt` です。合成音声は入れていません。作り直すには VOICEVOX(`localhost:50021`)、ffmpeg、環境変数 `OPENROUTER_API_KEY` が必要で、**OpenRouter の料金がかかります**。

| 順番 | こんにちは (`voice/`) | ライト (`voice/light/`、左が先に必要) |
|---|---|---|
| 音声を作る | `synth.py` `synth2.py` / `or/gen.py` `or/env.py` | `gen.py` `gen_h.py` `vv.py` `vv_h.py` |
| 読みを確認 | `or/asr_or.py` | `asr.py` |
| 部屋の響きと雑音を足す | `or/data4.py` → `arch/audio4.py` | `mk.py` |
| 25帯域に変える | `arch/front.py` | `fe.py` |
| 学習 | `arch/tr4.py` | `train2.py` |
| 採点 | `konnichiwa/pc/evalc.py` | `final.py` `words.py` `quiet.py` |

学習のプログラムは実験の記録としてそのまま載せています。音声モデルの提供状況や乱数で、同じ重みにはなりません。整理後に、最初から通しての学習は試していません。

## 使っているもの

- [ch32fun](https://github.com/cnlohr/ch32fun)、[rv003usb](https://github.com/cnlohr/rv003usb) (CNLohr、MIT License)。`setup.sh` で取得します。`*/fw/usb_config.h` は rv003usb の見本をもとにしています(ライセンス表示は `THIRD_PARTY.md`)
- [xPack GNU RISC-V Embedded GCC](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack)
