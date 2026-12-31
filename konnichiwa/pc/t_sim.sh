#!/bin/bash
# 書き込むのと同じ機械語(fw/main.bin)を模擬器で動かし、点がPC版(=Pythonと一致済み)と同じか確かめる。重みを1つ壊した版が不合格になることも確かめる
cd "$(dirname "$0")/.."; W=$(mktemp -d); R=0; A=$(awk '$3=="WT"{print $1}' fw/main.nm)
python3 -c "b=bytearray(open('fw/main.bin','rb').read()); b[0x$A+900]^=0x11; open('$W/bad.bin','wb').write(b)"
for i in 0 1 2 3; do
  pc/run < ../testdata/b$i.s16 > $W/r 2>/dev/null; [ -s $W/r ] || R=1; pc/sim fw/main.bin fw/main.nm ../testdata/b$i.s16 usb > $W/u 2>$W/e
  if cmp $W/r $W/u; then echo "b$i 一致 $(($(stat -c %s $W/u)/4))フレーム $(grep -a -o '使われなかった.*クロック' $W/e)"; else R=1; fi
done
pc/run < ../testdata/b0.s16 > $W/r 2>/dev/null; pc/sim $W/bad.bin fw/main.nm ../testdata/b0.s16 usb > $W/u 2>/dev/null
[ $(stat -c %s $W/r) = $(stat -c %s $W/u) ] || { echo "壊した版の長さが違う"; R=1; }; if cmp -s $W/r $W/u; then echo "壊した版が一致してしまった"; R=1; else echo "壊した版は不一致: $(cmp -l $W/r $W/u | wc -l)バイト(期待どおり)"; fi
[ $R = 0 ] && echo 合格 || echo 不合格; exit $R
