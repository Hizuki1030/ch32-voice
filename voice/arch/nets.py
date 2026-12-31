"""流し込み型(1フレームごとに差分だけ計算)の小型モデル各種。重みはwbit、活性は8bit(0..255)、桁合わせはシフトだけ = そのまま整数回路になる
nets.py <名前> <構造> [--opt 値]...   構造: tdnn / dstcn / gru / svdf / lin / bnn"""
import sys, os, time, argparse, json, ast, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
A = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, A + '/..'); sys.dont_write_bytecode = True; DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
_p = A + '/../../build/v9b.npz'; C0 = np.load(_p) if os.path.exists(_p) else None      # 0/1化の古い方式(FPGA版の初期)だけで使う。このリポジトリのモデルには不要
def feat(db, fl, kind, jit=0.):
    """(B,T,28) dB -> (B,T,F) 整数。基準は直近28フレームの最大と雑音の床だけ(未来を見ない)"""
    if jit:
        B, T, _ = db.shape; db = db + jit * torch.randn(B, 1, 1, device=db.device) + jit * torch.randn(B, 1, 28, device=db.device) + .3 * jit * torch.randn_like(db)
    m = db.amax(2)[:, None]; pk = F.max_pool1d(F.pad(m, (27, 0), value=-90.), 28, 1)[:, 0, :, None]
    if kind == 't2d':
        w = db + (15 - pk).clamp(-50, 50); c, cb = (torch.tensor(C0[k], device=db.device) for k in ('c0', 'cb')); dt = torch.zeros_like(w); dt[:, 2:] = w[:, 2:] - w[:, :-2]; q = torch.zeros_like(w); q[..., 1:] = w[..., 1:] - w[..., :-1] - cb[1:]
        return (torch.cat([w > c - 6, w > c + 6, dt > 1.5, q > 0], 2) & (db > fl + 8).repeat(1, 1, 4)).float()
    ref = torch.maximum(fl + 6, pk - 42)
    if kind == 'q4': return ((db - ref) / 3).floor().clamp(0, 15)
    if kind == 'q3': return ((db - ref) / 6).floor().clamp(0, 7)
    if kind == 'q8': return ((db - ref) * 6).floor().clamp(0, 255)
FS = {'t2d': 1., 'q4': 1 / 8, 'q3': 1 / 4, 'q8': 1 / 128}; NI = {'t2d': 112, 'q4': 28, 'q3': 28, 'q8': 28}       # 整数入力 -> 実数の倍率(2のべき)
class Q: on = False; wb = 4; ab = 8; amax = 4.; ws = 0.
def sr(x): return x + (x.round() - x).detach()
def sf(x): return x + (x.floor() - x).detach()
def qw(w, wb=None):
    wb = wb or Q.wb
    if Q.ws: w = w.clamp(-7 * Q.ws, 7 * Q.ws)
    if wb == 1: return w + (torch.where(w >= 0, 1., -1.) * scale(w, 1) - w).detach() if Q.on else w
    if not Q.on: return w
    s = scale(w, wb); n = 2 ** (wb - 1) - 1; return sr((w / s).clamp(-n, n)) * s
def scale(w, wb):
    if Q.ws: return torch.tensor(Q.ws, device=w.device)
    if wb == 1: return 2. ** torch.log2(w.detach().abs().mean() + 1e-9).round()
    n = 2 ** (wb - 1) - 1; m = w.detach().abs().max() if wb > 3 else 2.5 * w.detach().abs().mean() * (1.2 if wb == 3 else .8)
    return 2. ** torch.ceil(torch.log2(m / n) - .3)
def act(x):                                                     # 0..4 を 1/64 刻み(8bit)
    x = x.clamp(0, Q.amax * (1 - 2. ** -Q.ab)); return sf(x * 2 ** Q.ab / Q.amax) * Q.amax / 2 ** Q.ab if Q.on else x
class Conv(nn.Module):                                          # 時間方向の因果畳み込み
    def __init__(s, i, o, k, d=1, g=1, wb=None, bias=True):
        super().__init__(); s.w = nn.Parameter(torch.randn(o, i // g, k) * (2 / (i // g * k)) ** .5 * .7); s.b = nn.Parameter(torch.zeros(o)); s.b.requires_grad_(bias); s.k, s.d, s.g, s.wb = k, d, g, wb
    def forward(s, x): return F.conv1d(F.pad(x, ((s.k - 1) * s.d, 0)), qw(s.w, s.wb), (sr(s.b.clamp(-4, 3.9) * 32) / 32 if Q.ws else sr(s.b * 1024) / 1024) if Q.on else s.b, dilation=s.d, groups=s.g)
class TDNN(nn.Module):
    """--c 16,16,16 --k 3,5,5 --d 1,2,4 : 普通の畳み込みを重ねる"""
    def __init__(s, ni, a):
        super().__init__(); C, K, D = ([int(v) for v in getattr(a, n).split(',')] for n in 'ckd'); s.l = nn.ModuleList([Conv(i, o, k, d) for i, o, k, d in zip([ni] + C, C, K, D)]); s.o = Conv(C[-1], 1, a.ko, a.do)
    def forward(s, x):
        for l in s.l: x = act(l(x))
        return s.o(x)[:, 0]
s_dwb = lambda a: bool(getattr(a, 'dwb', 1))
class DSTCN(nn.Module):
    """最初だけ普通の畳み込み、以降は帯域ごとの時間方向+混ぜ合わせ"""
    def __init__(s, ni, a):
        super().__init__(); C, K, D = ([int(v) for v in getattr(a, n).split(',')] for n in 'ckd'); s.i = Conv(ni, C[0], K[0], D[0]); s.dw = nn.ModuleList([Conv(c, c, k, d, c, bias=s_dwb(a)) for c, k, d in zip(C, K[1:], D[1:])]); s.pw = nn.ModuleList([Conv(c, o, 1) for c, o in zip(C, C[1:] + [C[-1]])]); s.o = Conv(C[-1], 1, a.ko, a.do); s.res = a.res
    def forward(s, x):
        x = act(s.i(x))
        for d, p in zip(s.dw, s.pw): z = p(act(d(x))); r = s.res and x.shape == z.shape; x = act(z + x) if r and s.res == 2 else act(x + act(z)) if r else act(z)
        return s.o(x)[:, 0]
class SVDF(nn.Module):
    """帯域のまとめ(1階)と時間方向のまとめを分ける。--c 出力数 --k 記憶フレーム数"""
    def __init__(s, ni, a):
        super().__init__(); C, K = ([int(v) for v in getattr(a, n).split(',')] for n in 'ck'); r = a.rank; s.r = r; s.f = nn.ModuleList([Conv(i, c * r, 1) for i, c in zip([ni] + C, C)]); s.t = nn.ModuleList([Conv(c * r, c * r, k, 1, c * r) for c, k in zip(C, K)]); s.o = Conv(C[-1], 1, a.ko, a.do)
    def forward(s, x):
        for f, t in zip(s.f, s.t): x = act(f(x)); x = t(x); x = act(x.reshape(len(x), -1, s.r, x.shape[2]).sum(2))
        return s.o(x)[:, 0]
class GRU(nn.Module):
    """h = z*h + (1-z)*c。z = hardsigmoid, c = 0..4に切ったReLU。--c 記憶の数"""
    def __init__(s, ni, a):
        super().__init__(); s.C = c = int(a.c.split(',')[0]); s.n = ni; s.w = nn.Parameter(torch.randn(2 * c, ni + c) * .7 * (2 / (ni + c)) ** .5); s.b = nn.Parameter(torch.cat([torch.full((c,), 1.), torch.zeros(c)])); s.o = Conv(c, 1, a.ko, a.do)
    def forward(s, x):
        w = qw(s.w); h = x.new_zeros(len(x), s.C); xi = F.linear(x.transpose(1, 2), w[:, :s.n], s.b); wh = w[:, s.n:].T; out = []
        for t in range(x.shape[2]):
            g = xi[:, t] + h @ wh; z = (g[:, :s.C] / 4 + .5).clamp(0, 1); z = sf(z * 16) / 16 if Q.on else z; h = act(z * h + (1 - z) * act(g[:, s.C:])); out.append(h)
        return s.o(torch.stack(out, 2))[:, 0]
class BNN(nn.Module):
    """重みも活性も1bit(+1/-1)。--c 64,64 : XNORとビット数え"""
    def __init__(s, ni, a):
        super().__init__(); C, K, D = ([int(v) for v in getattr(a, n).split(',')] for n in 'ckd'); s.l = nn.ModuleList([Conv(i, o, k, d, 1, 1) for i, o, k, d in zip([ni] + C, C, K, D)]); s.bn = nn.ModuleList([nn.BatchNorm1d(c) for c in C]); s.o = Conv(C[-1], 1, a.ko, a.do, 1, 4)
    def forward(s, x):
        x = x * 2 - 1
        for l, b in zip(s.l, s.bn): x = b(l(x)); y = x.clamp(-1, 1); x = y + (torch.where(x >= 0, 1., -1.) - y).detach()
        return s.o(x)[:, 0]
class LIN(nn.Module):
    def __init__(s, ni, a): super().__init__(); s.o = Conv(ni, 1, a.ko, 1)
    def forward(s, x): return s.o(x)[:, 0]
ARCH = dict(tdnn=TDNN, dstcn=DSTCN, svdf=SVDF, gru=GRU, bnn=BNN, lin=LIN)
def ev(d, e, b, n):                                             # curve.py の ev と同じ数え方
    h = np.lib.stride_tricks.sliding_window_view(d > b, n).all(1); t = (np.arange(len(h)) + 26 + n) * .04 + .064; hit = np.zeros(len(e), bool); fa = 0; last = -9
    for u in t[h]:
        if u - last < 1: continue
        last = u; m = np.flatnonzero((u > e - .25) & (u < e + .8)); fa += not len(m); hit[m] = True
    return hit, fa
class Eval:
    def __init__(s, extra=()):
        from feat import floors; z = np.load(A + '/evalset.npz'); s.k = [ast.literal_eval(str(k)) for k in z['keys']]; s.d = [z[f'd{i}'] for i in range(len(s.k))]; s.e = [z[f'e{i}'] for i in range(len(s.k))]
        for sp in ('val', 'test'): q = np.load(A + f'/../stream_{sp}.npz'); s.k.append((sp, 0, 0, 0, 0)); s.d.append(q['db'].astype(np.float32)); s.e.append(q['ev'])
        fc = A + '/evalfl.npz'
        if not os.path.exists(fc): np.savez(fc + f'.{os.getpid()}.npz', *[floors(d) for d in s.d]); os.replace(fc + f'.{os.getpid()}.npz', fc)
        q = np.load(fc); s.f = [q[f'arr_{i}'] for i in range(len(s.d))]
    def report(s, S, test=False, lam=.02):
        """S: 流れごとの点。検証だけで基準(b,n)を選ぶ"""
        g = lambda i, b, n: ev(S[i], s.e[i], b, n); V = [i for i, k in enumerate(s.k) if k[0] == 'val']; al = np.concatenate([S[i] for i in V]); hi = np.unique(np.quantile(al, 1 - np.geomspace(.004, .12, 26))); R = []
        for b in hi:
            for n in (1, 2, 3, 4): q = [g(i, b, n) for i in V]; R.append((np.mean([h.mean() for h, _ in q]) - lam * np.mean([f for _, f in q]), float(np.mean([h.mean() for h, _ in q])), float(np.mean([f for _, f in q])), float(b), n))
        r = max(R); o = dict(val=round(r[0], 4), vdet=round(r[1], 3), vfa=round(r[2], 2), b=r[3], n=r[4])
        if test:
            T = [i for i, k in enumerate(s.k) if k[0] == 'test']; q = {i: g(i, r[3], r[4]) for i in T}; st = [i for i in T if s.k[i][1] == 0][0]; o['stream'] = (round(float(q[st][0].mean()), 3), int(q[st][1]))
            o['vol'] = {pk: (round(float(np.mean([q[i][0].mean() for i in T if s.k[i][4] == pk and s.k[i][1]])), 3), round(float(np.mean([q[i][1] for i in T if s.k[i][4] == pk and s.k[i][1]])), 1)) for pk in (-3, -10, -20, -30, -36, -42)}
            R2 = [(np.mean([h.mean() for h, _ in q]), np.mean([f for _, f in q])) for b in hi for n in (1, 2, 3, 4) for q in [[g(i, b, n) for i in T if s.k[i][4] != -42]]]; o['at'] = {m: round(float(max([h for h, f in R2 if f <= m] or [0])), 3) for m in (5, 10, 15, 20)}
        return o
def cost(net): return sum(p.numel() for p in net.parameters())
def build(a):
    Q.wb = a.wb; Q.on = False; return ARCH[a.arch](NI[a.feat], a)
def scores(net, E, a, idx=None):
    net.eval(); out = []
    with torch.no_grad():
        for i, (d, f) in enumerate(zip(E.d, E.f)): out.append(net((feat(torch.tensor(d, device=DEV)[None], torch.tensor(f, device=DEV)[None], a.feat) * FS[a.feat]).transpose(1, 2))[0, 27:].cpu().numpy() if idx is None or i in idx else None)
    net.train(); return out
def args(v=None):
    p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('arch'); p.add_argument('--feat', default='q4'); p.add_argument('--c', default='16,16,16'); p.add_argument('--k', default='3,5,5'); p.add_argument('--d', default='1,2,4'); p.add_argument('--ko', type=int, default=1); p.add_argument('--do', type=int, default=1); p.add_argument('--rank', type=int, default=1); p.add_argument('--res', type=int, default=0)
    p.add_argument('--wb', type=int, default=4); p.add_argument('--steps', type=int, default=6000); p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--seed', type=int, default=0); p.add_argument('--jit', type=float, default=1.5); p.add_argument('--wd', type=float, default=.01); p.add_argument('--neg', type=float, default=1.); p.add_argument('--data', default='seq.npz'); p.add_argument('--test', type=int, default=0); return p.parse_args(v)
def train(a, E):
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1); net = build(a).to(DEV); d = np.load(f'{A}/{a.data}'); D, FL, Y = (torch.tensor(d[k + 'train']).to(DEV) for k in 'dfy'); D, FL = D.half(), FL.half()
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); t0 = time.time(); best = (-9,); st = None; pos = (Y == 1).any(1).nonzero()[:, 0]; neg = (~(Y == 1).any(1)).nonzero()[:, 0]; V = [i for i, k in enumerate(E.k) if k[0] == 'val']
    for u in range(a.steps):
        Q.on = u >= a.steps * .4; lr = a.lr * min(1, u / 200) * (.5 * (1 + np.cos(np.pi * u / a.steps)) + .01)
        for g in opt.param_groups: g['lr'] = lr
        i = torch.cat([pos[torch.randint(len(pos), (128,), device=DEV)], neg[torch.randint(len(neg), (128,), device=DEV)]]); x = feat(D[i].float(), FL[i].float() + torch.randn(len(i), 1, 28, device=DEV), a.feat, a.jit) * FS[a.feat]; y = Y[i]
        o = net(x.transpose(1, 2)); w = (y >= 0).float(); n = y == 0; l = F.binary_cross_entropy_with_logits(o, (y == 1).float(), reduction='none'); w = torch.where(y == 1, 6. / a.neg, w); loss = (l * w).sum() / w.sum() * 3 + 1e-4 * o.pow(2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u > a.steps * .6 and (u % (a.steps // 25) == 0 or u == a.steps - 1):
            r = E.report(scores(net, E, a, V)) if True else 0
            if r['val'] > best[0]: best = (r['val'], u); st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(st); return net, time.time() - t0
if __name__ == '__main__':
    a = args(); E = Eval(); net, sec = train(a, E); S = scores(net, E, a); r = E.report(S, bool(a.test)); torch.save(dict(a=vars(a), st=net.state_dict(), r=r), f'{A}/m/{a.name}.pt'); print(json.dumps(dict(name=a.name, arch=a.arch, feat=a.feat, wb=a.wb, params=cost(net), sec=round(sec), **r), ensure_ascii=False), flush=True)
