"""前処理(front.pyの出力)× 判定モデル を順番に学習。tr.py <ジョブ一覧> <出力jsonl>。1プロセスで続けて回し、メモリを節約
特徴はFPGA向け: 床 = すぐ下がりゆっくり上がる最小値、音量 = すぐ上がりゆっくり下がる最大値(並べ替えなし)"""
import sys, json, time; from nets import *; import nets
def pfeat(L, a, jit=0., tr=False):
    """L: (B,T,帯域) 1=0.75dB の整数 -> 0..2^b-1 の整数"""
    B, T, n = L.shape; t = torch.arange(T, device=L.device)[None, :, None].float()
    if jit: L = (L + (jit / .75 * (torch.randn(B, 1, 1, device=L.device) + torch.randn(B, 1, n, device=L.device)))).round()
    L = L.clamp(min=0); fl = ((L - a.up * t).cummin(1)[0] + a.up * t).floor(); 
    if a.fv == 2: d = 4 * L - ((4 * L - t).cummin(1)[0] + t); return ((d / 8).floor() - a.gate / 2).clamp(0, 31)          # 床からの高さだけ(音量そろえなし)
    m = L.amax(2, keepdim=True); pk = ((m + a.dec * t).cummax(1)[0] - a.dec * t).ceil(); ref = torch.maximum(fl + a.gate, pk - a.rng)
    return ((L - ref) / 2 ** a.sh).floor().clamp(0, 2 ** a.fb - 1)
_D = {}
def load(k):
    if k not in _D: _D.clear(); z = np.load(f'{A}/fr_{k}.npz'); _D[k] = (torch.tensor(z['train']).to(DEV), [torch.tensor(z[f'd{i}'].astype(np.float32)) for i in range(46)])
    return _D[k]
def pargs(l):
    p = argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('arch'); p.add_argument('front')
    for n, v in dict(c='24,24,24,24', k='3,5,5,5,5', d='1,1,2,3,4', ko=1, do=1, rank=1, res=1, wb=4, steps=8000, lr=3e-3, seed=0, jit=1.5, wd=.01, up=.25, dec=.5, gate=8, rng=56, sh=1, fb=5, test=0, pw=6., save=1, dwb=1, fv=1, ws=0.).items(): p.add_argument('--' + n, type=type(v), default=v)
    return p.parse_args(l)
def run(a, E, Y):
    torch.manual_seed(a.seed); L, EL = load(a.front); ni = L.shape[2]; Q.wb = a.wb; Q.ws = a.ws; Q.on = False; net = ARCH[a.arch](ni, a).to(DEV); fs = 2. ** (1 - a.fb); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); t0 = time.time(); best = -9; V = [i for i, k in enumerate(E.k) if k[0] == 'val']
    X = [(pfeat(e[None].to(DEV), a) * fs).transpose(1, 2) for e in EL]
    def sc(ids):
        net.eval()
        with torch.no_grad(): r = [net(x)[0, 27:].cpu().numpy() if i in ids else None for i, x in enumerate(X)]
        net.train(); return r
    pos = (Y == 1).any(1).nonzero()[:, 0]; neg = (~(Y == 1).any(1)).nonzero()[:, 0]
    for u in range(a.steps):
        Q.on = u >= a.steps * .35
        for g in opt.param_groups: g['lr'] = a.lr * min(1, u / 200) * (.5 * (1 + np.cos(np.pi * u / a.steps)) + .01)
        i = torch.cat([pos[torch.randint(len(pos), (128,), device=DEV)], neg[torch.randint(len(neg), (128,), device=DEV)]]); x = pfeat(L[i].float(), a, a.jit) * fs; y = Y[i]; o = net(x.transpose(1, 2)); l = F.binary_cross_entropy_with_logits(o, (y == 1).float(), reduction='none'); w = torch.where(y == 1, a.pw, (y >= 0).float()); loss = (l * w).sum() / w.sum() * 3 + 1e-4 * o.pow(2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u > a.steps * .6 and (u % (a.steps // 16) == 0 or u == a.steps - 1):
            r = E.report(sc(V))
            if r['val'] > best: best = r['val']; st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(st); sec = time.time() - t0; r = E.report(sc(range(46)), bool(a.test)); a.save and torch.save(dict(a=vars(a), ni=ni, st=net.state_dict(), r=r), f'{A}/m/{a.name}.pt'); return dict(name=a.name, front=a.front, arch=a.arch, wb=a.wb, params=cost(net), sec=round(sec), **r)
if __name__ == '__main__':
    torch.set_num_threads(2); E = Eval(); E.f = None; Y = torch.tensor(np.load(A + '/audio_y.npy')).to(DEV)
    for l in open(sys.argv[1]):
        if l.strip() and l[0] != '#':
            try: r = run(pargs(l.split()), E, Y); open(sys.argv[2], 'a').write(json.dumps(r, ensure_ascii=False) + '\n')
            except Exception as e: print('失敗', l, repr(e)[:300], flush=True)
