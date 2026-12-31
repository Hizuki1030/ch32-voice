#!/bin/bash
# 書き込むのと同じ fw/main.bin を模擬器で動かし、2つの点がPC版(=Pythonと一致済み)と同じか確かめる。重みを1つ壊した版が不合格になることも確かめる
cd "$(dirname "$0")/.."; W=$(mktemp -d); R=0; A=$(awk '$3=="WT"{print $1}' fw/main.nm)
python3 -c "b=bytearray(open('fw/main.bin','rb').read()); b[0x$A+700]^=0x11; open('$W/bad.bin','wb').write(b)"
one() { pc/run < $2 > $W/r$1 2>/dev/null; pc/sim $3 fw/main.nm $2 usb > $W/u$1 2>$W/e$1; }
for i in 0 1 2 3; do one $i ../testdata/b$i.s16 fw/main.bin & done; one 9 ../testdata/b0.s16 $W/bad.bin & wait
for i in 0 1 2 3; do if [ -s $W/r$i ] && cmp $W/r$i $W/u$i; then echo "b$i 一致 $(($(stat -c %s $W/u$i)/8))コマ $(grep -a -o '使われなかった.*クロック' $W/e$i)"; else R=1; cat $W/e$i; fi; done
if [ ! -s $W/u9 ] || cmp -s $W/r9 $W/u9; then echo "壊した版を見抜けない"; R=1; else echo "壊した版は不一致(期待どおり)"; fi
[ $R = 0 ] && echo 合格 || echo 不合格; exit $R
