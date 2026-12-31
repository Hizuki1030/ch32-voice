"""新データ(speech4と同じ作り方の音)で学習・評価。tr4.py <ジョブ> <出力>。評価は or/eval4.py と同じ組分けと数え方(誤検出は回/分)"""
import tr; from tr import *; import glob
class Eval4:
    def __init__(s):
        s.k = [os.path.basename(p)[:-4] for p in sorted(glob.glob(A + '/audio4_eval/val_*.npz'))]; s.e = [np.load(f'{A}/audio4_eval/{k}.npz')['e'] for k in s.k]
    def grp(s, k): p = k.split('_'); return p[1] + ('静' if p[2] == 'quiet' else '小' if p[2] == 'far' else '騒' + p[3])
    def tab(s, S, sp, b, n):
        g = {}
        for i, k in enumerate(s.k):
            if k.startswith(sp) and S[i] is not None: h, f = ev(S[i], s.e[i], b, n); g.setdefault(s.grp(k), []).append((h.mean(), f / (len(S[i]) * .04 / 60)))
        return {k: tuple(np.mean(v, 0)) for k, v in g.items()}
    def report(s, S, test=False):
        al = np.concatenate([S[i] for i, k in enumerate(s.k) if k.startswith('val')]); R = []
        for b in np.unique(np.quantile(al, 1 - np.geomspace(.002, .1, 24))):
            for n in (1, 2, 3, 4): t = s.tab(S, 'val', b, n); m = np.mean(list(t.values()), 0); R.append((m[0], m[1], float(b), n))
        at = lambda fa: max([r for r in R if r[1] <= fa] or [(0, 9, 0, 1)]); r = at(1.); o = dict(val=round(float(np.mean([at(f)[0] for f in (.5, 1., 2.)])), 4), vdet=round(float(r[0]), 3), vfa=round(float(r[1]), 2), b=r[2], n=r[3])
        if test:
            t = s.tab(S, 'test', r[2], r[3]); o['test'] = {k: (round(float(v[0]), 3), round(float(v[1]), 2)) for k, v in t.items()}; m = np.mean(list(t.values()), 0); o['stream'] = (round(float(m[0]), 3), round(float(m[1]), 2))
            U = [np.mean(list(s.tab(S, 'test', b, n).values()), 0) for b in np.unique(np.quantile(al, 1 - np.geomspace(.002, .1, 24))) for n in (1, 2, 3, 4)]; o['at'] = {f: round(float(max([u[0] for u in U if u[1] <= f] or [0])), 3) for f in (.5, 1., 2.)}
        return o
def run4(a, E, Y):
    global _
    torch.manual_seed(a.seed); L, EL = load4(a.front); ni = L.shape[2]; Q.wb = a.wb; Q.ws = a.ws; Q.on = False; net = ARCH[a.arch](ni, a).to(DEV); fs = 2. ** (1 - a.fb); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd); t0 = time.time(); best = -9; V = {i for i, k in enumerate(E.k) if k.startswith('val')}
    X = [(pfeat(e[None].to(DEV), a) * fs).transpose(1, 2) for e in EL]
    def sc(ids):
        net.eval()
        with torch.no_grad(): r = [net(x)[0, 27:].cpu().numpy() if i in ids else None for i, x in enumerate(X)]
        net.train(); return r
    pos = (Y == 1).any(1).nonzero()[:, 0]; neg = (~(Y == 1).any(1)).nonzero()[:, 0]
    for u in range(a.steps):
        Q.on = u >= a.steps * .35
        for g in opt.param_groups: g['lr'] = a.lr * min(1, u / 200) * (.5 * (1 + np.cos(np.pi * u / a.steps)) + .01)
        i = torch.cat([pos[torch.randint(len(pos), (128,), device=DEV)], neg[torch.randint(len(neg), (160,), device=DEV)]]); x = pfeat(L[i].float(), a, a.jit) * fs; y = Y[i]; o = net(x.transpose(1, 2)); l = F.binary_cross_entropy_with_logits(o, (y == 1).float(), reduction='none'); w = torch.where(y == 1, a.pw, (y >= 0).float()); loss = (l * w).sum() / w.sum() * 3 + 1e-4 * o.pow(2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if u > a.steps * .7 and (u % (a.steps // 12) == 0 or u == a.steps - 1):
            r = E.report(sc(V))
            if r['val'] > best: best = r['val']; st = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(st); sec = time.time() - t0; r = E.report(sc(set(range(len(E.k)))), bool(a.test)); a.save and torch.save(dict(a=vars(a), ni=ni, st=net.state_dict(), r=r), f'{A}/m/{a.name}.pt'); return dict(name=a.name, front=a.front, arch=a.arch, wb=a.wb, params=cost(net), sec=round(sec), **r)
_D4 = {}
def load4(k):
    if k not in _D4: _D4.clear(); z = np.load(f'{A}/fr4_{k}.npz'); _D4[k] = (torch.tensor(z['train']).to(DEV), [torch.tensor(z[q].astype(np.float32)) for q in KEYS])
    return _D4[k]
if __name__ == '__main__':
    torch.set_num_threads(2); E = Eval4(); KEYS = E.k; Y = torch.tensor(np.load(A + '/audio4_y.npy')).to(DEV)
    for l in open(sys.argv[1]):
        if l.strip() and l[0] != '#':
            try: r = run4(pargs(l.split()), E, Y); open(sys.argv[2], 'a').write(json.dumps(r, ensure_ascii=False) + '\n')
            except Exception as e: print('失敗', l, repr(e)[:400], flush=True)
