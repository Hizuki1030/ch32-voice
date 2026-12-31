"""voice/light のモデル -> light/fw/model.h (4bit重みの表 + 掛け算なしのFIR)。gen.py モデル名 しきい値1 しきい値2 連続回数"""
import sys, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; sys.dont_write_bytecode = True; sys.path[:0] = [H + 'export', H + 'light/pc']; from lmodel import *
name, thr, ncon = sys.argv[1], (float(sys.argv[2]), float(sys.argv[3])), int(sys.argv[4])
a, L = load(name); setthr(L, thr); f = FR[a['front']](); C = int(a['c'].split(',')[0]); K = [int(v) for v in a['k'].split(',')]; D = [int(v) for v in a['d'].split(',')]; assert f.hb.tolist() == [-4, 0, 32, 56, 32, 0, -4] and f.taps == 32 and f.outs == 20 and f.shift == 9
def csd(v):                                                   # 符号つき2進。足し引きの回数が最小になる
    o = []; i = 0
    while v:
        if v & 1: d = 2 - (v & 3); o.append((i, d)); v -= d
        v >>= 1; i += 1
    return o
nib = []
for l in L:
    for c in range(l['w'].shape[0]): nib += [int(v) for v in (l['w'][c, 0, ::-1] if l['k'].startswith('dw') else l['w'][c, :, 0])]     # 時間方向は新しい順
nib += [0] * (len(nib) & 1); wt = [(nib[i] & 15) | (nib[i + 1] & 15) << 4 for i in range(0, len(nib), 2)]
bias = [int(v) for l in L if not l['k'].startswith('dw') for v in l['b']]; assert min(bias) >= -128 and max(bias) < 128
o = [f'// gen.py が {name} (しきい値 {thr}) から自動生成\n#pragma once\n#define NB {f.nb}\n#define NC {C}\n#define K1 {K[1]}\n#define K2 {K[2]}\n#define K3 {K[3]}\n#define D1 {D[1]}\n#define D2 {D[2]}\n#define D3 {D[3]}\n#define NCON {ncon}\n#define GATE {int(a["gate"]) // 2}\nstatic const uint8_t WT[{len(wt)}] = {{{",".join(map(str, wt))}}};\nstatic const int8_t BI[{len(bias)}] = {{{",".join(map(str, bias))}}};\n// p[i] = 新しい方からi番目 + 古い方からi番目。係数は左右対称なので16組\nstatic inline __attribute__((always_inline)) void fir5(const int32_t *p, uint32_t *e) {{ int32_t s;\n']; n = 0
for b, h in enumerate(f.h[0]):
    assert (h == h[::-1]).all(); T = {}
    for i in range(16):
        for q, d in csd(int(h[i])): T.setdefault(q, []).append((d, i))
    s = '  s = 0;'
    for q in range(max(T), -1, -1):
        s += ''.join(f' s {"+" if d > 0 else "-"}= p[{i}];' for d, i in T.get(q, [])) + (' s += s;' if q else ''); n += len(T.get(q, []))
    o.append(s + f' s >>= 9; e[{b}] += s < 0 ? ~s : s;\n')
open(H + 'light/fw/model.h', 'w').write(''.join(o) + '}\n'); print('重み', len(wt), 'バイト かたより', len(bias), 'FIRの足し引き', n)
