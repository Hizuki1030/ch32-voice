#!/bin/bash
# 書き込み。リセットボタンを押しながらUSBを挿し、すぐ離した状態で: flash.sh 書き込むbin   (例: konnichiwa/fw/main.bin、light/fw/main.bin)
# 今のプログラムを backup/ に2回読んで控えを取ってから書く。ブートローダーとオプションバイトには触らない
set -e -o pipefail; cd "$(dirname "$0")"; BIN=${1:?書き込むbinを指定してください 例: light/fw/main.bin}; mkdir -p backup; M="tools/ch32fun/minichlink/minichlink -c 0x1209b803 -C b003boot"; [ -s "$BIN" ] && [ "$(stat -c %s "$BIN")" -le 16384 ]
lsusb -d 1209:d003 >/dev/null 2>&1 && { python3 konnichiwa/pc/kws.py boot || true; sleep 3; }     # 検出プログラムが動いていれば、書き込み待ちへ切り替える
for i in $(seq ${WAIT:-360}); do for h in /sys/class/hidraw/hidraw*; do grep -qi "1209.*B803" $h/device/uevent 2>/dev/null && D=/dev/$(basename $h); done; [ -n "$D" ] && break; [ $i = 1 ] && echo "3分待ちます。リセットボタンを押しながらUSBを挿し、すぐ離してください"; sleep .5; done
[ -n "$D" ] || { echo "見つかりません。リセットを押しながらUSBを挿し、すぐ離してください"; exit 1; }
[ -w "$D" ] || { echo "$D を開く権限がありません。README の udev の手順をお願いします"; exit 1; }
T=$(date +%Y%m%d-%H%M%S); W=$(mktemp -d); $M -r $W/a.bin flash 16384 2>&1 | tee $W/log; grep -q "Detected CH32V003" $W/log || { echo "CH32V003ではない/読めないので中止(何も書いていません)"; exit 1; }; grep -q "Read protection: disabled" $W/log || { echo "読み出し保護があり控えが取れないので中止(何も書いていません)"; exit 1; }
$M -r $W/b.bin flash 16384; cmp $W/a.bin $W/b.bin; [ "$(stat -c %s $W/a.bin)" = 16384 ]; [ "$(od -An -v -tx1 -w1 $W/a.bin | sort -u | wc -l)" -gt 8 ] || { echo "読んだ中身が空か一様なので中止(何も書いていません)"; exit 1; }
if cmp -s $W/a.bin backup/latest-own.bin; then echo "今の中身は前回ここから書いたもの(控えは省略)"; else cp --update=none $W/a.bin backup/flash-$T.bin; echo "控え: backup/flash-$T.bin"; fi
$M -w "$BIN" flash; $M -r $W/c.bin flash 16384; cmp -n "$(stat -c %s "$BIN")" "$BIN" $W/c.bin && echo "書き込み確認OK"; cp $W/c.bin backup/latest-own.bin; $M -b
