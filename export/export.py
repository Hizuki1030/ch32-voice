"""学習済みモデル -> 整数の表と重み(小型版 fir2 用)。gold() はPython側の正解。export.py <名前> <しきい値> <連続回数> <出力フォルダ>"""
import sys, os, numpy as np; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; sys.path[:0] = [H + 'voice/arch', H + 'voice']; sys.dont_write_bytecode = True
import torch; from front import FR, Oct2; torch.set_num_threads(2)
def load(name):
    z = torch.load(H + f'voice/arch/m/{name}.pt', map_location='cpu', weights_only=False); a, s = z['a'], z['st']; assert a['arch'] == 'dstcn' and a['res'] == 0 and a['k'] in ('1,4,8,8', '1,4,8,16') and a['d'][:5] == '1,1,1' and a['wb'] == 4 and a['ko'] == 1 and a['ws'] == .125 and a['fv'] == 2 and not a['dwb'], a; L = []
    for k in ['i'] + [f'{q}.{i}' for i in range(3) for q in ('dw', 'pw')] + ['o']: W = np.round(s[k + '.w'].numpy().astype(float).clip(-.875, .875) * 8).astype(int); b = np.round(s[k + '.b'].numpy().astype(float).clip(-4, 3.9) * 32).astype(int); L.append(dict(k=k, w=W, b=b)); assert abs(W).max() <= 7
    L[0]['d3'] = int(a['d'].split(',')[3]); return a, L
def feats(Lg, a):
    fl = None; o = []
    for x in Lg.astype(int): fl = 4 * x if fl is None else np.minimum(fl + 1, 4 * x); o.append(np.clip(((4 * x - fl) >> 3) - int(a['gate']) // 2, 0, 31))
    return np.array(o) * 4
def net(q, L):
    act = lambda v: np.clip(v >> 3, 0, 255); x = act(q @ L[0]['w'][:, :, 0].T + 16 * L[0]['b'])
    for i, d in enumerate((1, 1, L[0]['d3'])):
        D, P = L[1 + 2 * i], L[2 + 2 * i]; K = D['w'].shape[2]; v = np.zeros_like(x); z = (K - 1) * d; pad = np.concatenate([np.zeros((z, x.shape[1]), int), x])
        for k in range(K): v += D['w'][:, 0, K - 1 - k] * pad[z - k * d:len(pad) - k * d]
        x = act(act(v) @ P['w'][:, :, 0].T + 16 * P['b'])
    return x @ L[7]['w'][0, :, 0] + 16 * L[7]['b'][0]
def setthr(L, thr): L[7]['b'][0] -= int(round(thr * 32)); assert -128 <= L[7]['b'][0] < 128       # 判定は 点>0
def gold(x, a, L, bits=False):
    f = FR[a['front']](); y = np.concatenate([np.zeros(640, np.int16), x]); g = f(torch.tensor(y)[None])[0].cpu().numpy().astype(int); g2 = f(torch.tensor(y)[None])[0].cpu().numpy().astype(int); assert (g == g2).all(); q = feats(g, a); s = net(q, L); assert (s == net(q, L)).all(); return s, q
def nibbles(L, nb, per):
    O = nb // per; od = [(O - 1 - b // per) * per + b % per for b in range(nb)]; o = []      # 回路は高いオクターブから、特徴は低い帯域から
    for l in L:
        for c in range(len(l['w'])):
            if not l['k'].startswith('dw'): b = int(l['b'][c]); hi = (b + 8) >> 4; hi = min(hi, 7); lo = b - 16 * hi; assert -8 <= hi and -8 <= lo <= 7, b; o += [hi & 15, lo & 15]
            o += [int(v) & 15 for v in (l['w'][c, 0, ::-1] if l['k'].startswith('dw') else l['w'][c, od, 0] if l['k'] == 'i' else l['w'][c, :, 0])]
    return o + [0] * (len(o) & 1)
def lfsr(k):
    x = 1
    for _ in range(k): x = (x << 1 & 2047) | (x >> 10 ^ x >> 8) & 1
    return x
def stream(L, f):
    """回路が読む順のバイト列: 間引きFIR、帯域FIR(下位4bit、上位4bit)、網"""
    c = [int(v) & 255 for v in f.hb] + [int(v) & 255 for r in f.h[0] for v in r]; nz = nibbles(L, f.nb, f.per[0]); b = [(v & 15) << 4 | v >> 4 for v in c] + [nz[i] << 4 | nz[i + 1] for i in range(0, len(nz), 2)]; assert len(b) <= 2047, len(b); return bytes(b)
if __name__ == '__main__':
    n, thr, ncon, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; os.makedirs(out, exist_ok=True); a, L = load(n); setthr(L, thr); f = FR[a['front']](); assert isinstance(f, Oct2) and len(f.per) == 5; C = int(a['c'].split(',')[0]); per = f.per[0]; T = f.taps; g = int(a['gate']) // 2
    st = stream(L, f); open(out + '/weights.bin', 'wb').write(st); used = len(st); qs = "|d[9:8] ? 5'd31 : d[7:3]" if g == 0 else f"d[9:3] < 7'd{g} ? 5'd0 : d[9:3] >= 7'd{31 + g} ? 5'd31 : d[7:3] - 5'd{g}"
    open(out + '/params.vh', 'w').write(f"// {n} から export.py で生成\n`define NB {f.nb}\n`define C {C}\n`define PER {per}\n`define TAPS {T}\n`define K2 {L[3]['w'].shape[2]}\n`define K3 {L[5]['w'].shape[2]}\n`define D3 {L[0]['d3']}\n`define KHB {lfsr(0)}\n`define KFIR {lfsr(len(f.hb))}\n`define STM {640 // f.outs - 1}\n`define HMASK {2 ** (ncon - 1) - 1}\n`define QSUB {qs}\n")
    print(n, '重み', used, '/2047 バイト 帯域', f.nb, 'C', C, 'タップ', T, '回数', f.outs)
