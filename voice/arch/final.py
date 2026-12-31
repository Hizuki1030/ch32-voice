"""最後のテスト。final.py <名前>...  基準(しきい値, 連続)は検証で決めた値のまま。学習に無い提供元の声(or)と従来の話者(vv)、環境別、さらに前からのテスト(audio_eval)"""
import tr4; from tr4 import *
def sc(z, X): 
    a = argparse.Namespace(**z['a']); Q.wb, Q.ws, Q.on = a.wb, a.ws, True; net = ARCH[a.arch](z['ni'], a).to(DEV); net.load_state_dict(z['st']); net.eval()
    with torch.no_grad(): return [net((pfeat(torch.tensor(x.astype(np.float32))[None].to(DEV), a) * 2. ** (1 - a.fb)).transpose(1, 2))[0, 27:].cpu().numpy() for x in X]
E1 = nets.Eval()
for n in sys.argv[1:]:
    z = torch.load(f'{A}/m/{n}.pt', weights_only=False); f = z['a']['front']; r = z['r']; t = np.load(f'{A}/frt_{f}.npz'); K = sorted(t.files); K = [k for k in K if k != 'train']; S = sc(z, [t[k] for k in K]); g = {}; env = {}
    for k, s in zip(K, S):
        e = np.load(f'{A}/audio4_eval/{k}.npz')['e']; h, fa = ev(s, e, r['b'], r['n']); m = len(s) * .04 / 60; p = k.split('_'); q = p[1] + ('静' if p[2] == 'quiet' else '小' if p[2] == 'far' else '騒' + p[3]); g.setdefault(q, []).append((h.mean(), fa / m)); p[1] == 'or' and env.setdefault(p[2], []).append((h.mean(), fa / m))
    t1 = {k: tuple(np.mean(v, 0).round(3).tolist()) for k, v in g.items()}; print(n, f, '基準', round(r['b'], 3), r['n'], '| 検証', r['vdet'], r['vfa'], '| テスト平均', np.mean(list(t1.values()), 0).round(3).tolist(), '\n   ', t1, '\n    環境別(未知の提供元)', {k: tuple(np.mean(v, 0).round(2).tolist()) for k, v in env.items()}, flush=True)
    try: o = np.load(f'{A}/fr_{f}.npz')
    except Exception: continue
    S = sc(z, [o[f'd{i}'] for i in range(46)]); h, fa = ev(S[45], E1.e[45], r['b'], r['n']); print('    従来テスト(10分)', round(float(h.mean()), 3), '誤', fa, '| 音量別', {pk: tuple(np.mean([(lambda q: (q[0].mean(), q[1]))(ev(S[i], E1.e[i], r['b'], r['n'])) for i, k in enumerate(E1.k) if k[0] == 'test' and k[4] == pk and k[1]], 0).round(2).tolist()) for pk in (-3, -10, -20, -30, -36, -42)}, flush=True)
