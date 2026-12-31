"""speech4.npz: 従来のVOICEVOX + OpenRouterの声を、部屋・環境音つきで窓にする。data4.py <split>"""
import json, sys; from scene import *; from endpt import span; from concurrent.futures import ProcessPoolExecutor
os.chdir(V); from data import M as OLD, SPLIT
NM = {json.loads(l)['f']: json.loads(l) for l in open(OR + '/asr_or.jsonl')}
def norm(s): return ''.join(c for c in s if c not in '「」。、!！?？ 　~〜ー…・.,')
def hello(m): t = NM.get(m['f']); return bool(t) and norm(t['text']).endswith(('こんにちは', 'こんにちわ'))
def items():
    A = [dict(path='wav/' + m['f'], split=SPLIT[m['spk']], pos=m['pos'], iso=m['text'] == 'こんにちは', end=m['end'], prov='voicevox', spk=m['spk'], text=m['text'], near=int(len(m['text']) < 8)) for m in OLD]; drop = {}
    for m in map(json.loads, open(OR + '/meta.jsonl')):
        e = None; k = (m['prov'], m['split'], m['pos'])
        if m['pos']:
            p = OR + '/wav/' + m['f']; x = resample(*load(p)); s0, e = span(x, 26) if len(x) > 4000 else (0, 0); ok = hello(m) and .3 < e - s0 < 1.9
            drop.setdefault(k, [0, 0])[int(bool(ok))] += 1
            if not ok: continue
        elif m['dur'] < .15 or (m['near'] and hello(m)): continue
        A.append(dict(path='or/wav/' + m['f'], split=m['split'], pos=m['pos'], iso=True, end=e, prov=m['prov'], spk=m['spk'], text=m['text'], near=m['near']))
    return A, drop
def snd(m): x = resample(*load(m['path'])); return x / (np.abs(x).max() + 1e-6)
G = {}
def job(a):
    k, seed = a; r = np.random.default_rng(seed); A, OTH = G['A'], G['O']
    if k < 0:                                               # 声なし・環境音だけ(テレビの声や音楽を含む)
        n = int(5.5 * SR); sp = G['sp']; x = ambient(n, r, sp) if r.random() < .8 else color(n, r, r.integers(3)); lev = np.interp(np.arange(n), np.linspace(0, n, 6), 10 ** (r.uniform(-8, 8, 6) / 20)); x = mic(x * lev, r); x = pcm(x / np.abs(x).max() * 10 ** (r.uniform(-45, -2) / 20))
        D = frames_db(x); fl = floors(D)[NF - 1:]; w = windows(D); i = r.permutation(len(w))[:7]; return w[i].astype(np.float16), fl[i], np.zeros(7, np.int64), np.full(7, -1)
    m = A[k]; sp = m['split']; x = snd(m); s = 1. if m['pos'] and r.random() < .3 else r.uniform(.84, 1.2); x = resample(x, SR * s) if s != 1 else x
    a0, a1 = int(r.uniform(3.2, 3.6) * SR), int(.8 * SR); lead, tail = np.zeros(a0, np.float32), np.zeros(a1, np.float32)
    def other(): o = snd(A[OTH[r.integers(len(OTH))]]); return o * 10 ** (r.uniform(-18, 8) / 20)
    q = a0
    while r.random() < .6:
        q -= int(r.uniform(.1, 1.) * SR)
        if q < SR // 2: break
        y = other()[-q:]; lead[q - len(y):q] = y; q -= len(y)
    if r.random() < .35: g = int(r.uniform(.15, .6) * SR); y = other()[:max(0, a1 - g)]; tail[g:g + len(y)] = y
    x = np.concatenate([lead, x, tail]).astype(np.float32); u = r.random()
    if u < .7: B = rirs(sp); x = conv(x, B[r.integers(len(B))][0])
    x = mic(x, r) if r.random() < .8 else x; c = x[a0:len(x) - a1]; rms = np.sqrt(np.mean(c ** 2)) + 1e-9
    if r.random() < .55: x = x + ambient(len(x), r, sp) * rms * 10 ** (-r.uniform(3, 35) / 20)
    x = x + color(len(x), r, r.integers(3)) * rms * 10 ** (-r.uniform(6, 45) / 20); g = 10 ** (r.uniform(-45, 0) / 20) / np.abs(x).max()
    if r.random() < .06: g *= 3                             # 音割れ
    D = frames_db(pcm(x * g)); fl = floors(D)[NF - 1:]; w = windows(D); t = (np.arange(len(w)) + NF - 1) * HOP / SR + N / SR - a0 / SR
    if m['pos']: e = m['end'] / s; good = (t >= e + .02) & (t <= e + .30); bad = ((t < e - .22) & (t > -1.)) | (t > e + .62)
    else: good = np.zeros(len(w), bool); bad = t > -.6
    gi, bi = r.permutation(np.flatnonzero(good))[:4], r.permutation(np.flatnonzero(bad))[:(5 if m['pos'] else 7)]; i = np.r_[gi, bi]
    return w[i].astype(np.float16), fl[i], np.r_[np.ones(len(gi)), np.zeros(len(bi))].astype(np.int64), np.full(len(i), k)
if __name__ == '__main__':
    A, drop = items(); json.dump(A, open(OR + '/items.json', 'w'), ensure_ascii=False); [print(k, '除外', v[0], '採用', v[1]) for k, v in sorted(drop.items())]
    G['A'] = A; out = {}
    for sp in ('train', 'val', 'test'):
        ix = [i for i, m in enumerate(A) if m['split'] == sp]; G['O'] = [i for i in ix if not A[i]['pos']]; G['sp'] = sp; rirs(sp)
        rep = lambda m: (7 if m['prov'] == 'voicevox' else 4) if sp == 'train' and m['pos'] else (4 if m['prov'] == 'voicevox' else 3) if sp == 'train' else 3 if m['prov'] == 'voicevox' else 2
        base = {'train': 0, 'val': 1 << 28, 'test': 1 << 29}[sp]; J = [(i, base + i * 100 + c) for i in ix for c in range(rep(A[i]))] + [(-1, base + (1 << 27) + c) for c in range(3000 if sp == 'train' else 200)]
        with ProcessPoolExecutor(9) as ex: R = list(ex.map(job, J, chunksize=16))
        out['x' + sp], out['f' + sp], out['y' + sp], out['i' + sp] = (np.concatenate(q) for q in zip(*R)); print(sp, out['x' + sp].shape, '陽性', out['y' + sp].mean().round(3), flush=True)
    np.savez(V + '/speech4.npz', **out)
