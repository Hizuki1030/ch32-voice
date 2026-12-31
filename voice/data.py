"""meta.jsonl/wav から学習・検証・テスト(話者で分割)を作る。speech.npz と、連続音声テスト stream_*.npz"""
import json, sys, numpy as np; from feat import *
from concurrent.futures import ProcessPoolExecutor
M = [json.loads(l) for l in open('meta.jsonl')]
spk = sorted({m['spk'] for m in M}); np.random.default_rng(7).shuffle(spk)
SPLIT = {s: 'test' if i < 9 else 'val' if i < 14 else 'train' for i, s in enumerate(spk)}
OTHER = {s: [m for m in M if not m['pos'] and SPLIT[m['spk']] == s] for s in ('train', 'val', 'test')}
def noise(n, r):
    k = r.integers(3)
    if k == 0: return r.standard_normal(n).astype(np.float32)
    X = np.fft.rfft(r.standard_normal(n)); f = np.arange(len(X)) + 20.; X /= f ** (.5 if k == 1 else 1)
    y = np.fft.irfft(X, n); return (y / y.std()).astype(np.float32)
def augment(x, r, clean=False):
    x = x / (np.abs(x).max() + 1e-6)
    if r.random() < .5:                                     # 簡易な部屋の響き
        n = int(SR * r.uniform(.05, .3)); h = r.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n) * r.uniform(.02, .15); h[0] = 1
        m = len(x) + n; x = np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[:len(x)]
    if r.random() < .5:                                     # マイクの周波数特性のばらつき
        X = np.fft.rfft(x); f = np.linspace(0, 1, 6); X *= 10 ** (np.interp(np.linspace(0, 1, len(X)), f, r.uniform(-6, 6, 6)) / 20); x = np.fft.irfft(X, len(x))
    if clean: return x.astype(np.float32)
    s = np.sqrt(np.mean(x ** 2)); x = x + noise(len(x), r) * s * 10 ** (-r.uniform(8, 45) / 20)
    return (x * 10 ** (r.uniform(-30, -3) / 20)).astype(np.float32)
def job(a):
    m, seed = a; r = np.random.default_rng(seed); x, sr = load('wav/' + m['f']); sp = 1. if m['pos'] and r.random() < .3 else r.uniform(.84, 1.2)
    x = resample(x, sr * sp); a0, a1 = int(r.uniform(1.2, 1.6) * SR), int(.7 * SR)
    lead, tail = np.zeros(a0), np.zeros(a1)
    def other():                                            # 前後に入る別の発話(こんにちは以外、同じ分割の話者)
        o = OTHER[SPLIT[m['spk']]]; y, s2 = load('wav/' + o[r.integers(len(o))]['f']); y = resample(y, s2); return y / np.abs(y).max() * 10 ** (r.uniform(-12, 6) / 20) * np.abs(x).max()
    if r.random() < .6: g = int(r.uniform(.1, 1.) * SR); y = other()[-(a0 - g):]; lead[a0 - g - len(y):a0 - g] = y
    if r.random() < .4: g = int(r.uniform(.15, .6) * SR); y = other()[:a1 - g]; tail[g:g + len(y)] = y
    x = np.concatenate([lead, x, tail]).astype(np.float32)
    w = windows(frames_db(augment(x, r))); t = (np.arange(len(w)) + NF - 1) * HOP / SR + N / SR - a0 / SR   # 窓の終端時刻
    if m['pos']:
        e = m['end'] / sp; good = (t >= e + .02) & (t <= e + .30); bad = (t < e - .22) | (t > e + .62)
    else: good = np.zeros(len(w), bool); bad = np.ones(len(w), bool)
    gi = np.flatnonzero(good); bi = np.flatnonzero(bad); gi = r.permutation(gi)[:4]; bi = r.permutation(bi)[:(5 if m['pos'] else 7)]
    i = np.concatenate([gi, bi]); return w[i].astype(np.float16), np.r_[np.ones(len(gi)), np.zeros(len(bi))].astype(np.int64)
if __name__ == '__main__':
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for sp, rep in (('train', 9), ('val', 5), ('test', 5)):
            js = [(m, hash((sp, i, k)) & 0xffffffff if False else i * 1000 + k + {'train': 0, 'val': 1 << 28, 'test': 1 << 29}[sp]) for i, m in enumerate(M) if SPLIT[m['spk']] == sp for k in range(rep * (2 if m['pos'] and sp == 'train' else 1))]
            R = list(ex.map(job, js, chunksize=32)); out['x' + sp] = np.concatenate([a for a, _ in R]); out['y' + sp] = np.concatenate([b for _, b in R])
            print(sp, len([1 for s in SPLIT.values() if s == sp]), '話者', out['x' + sp].shape, '陽性', out['y' + sp].mean().round(3), flush=True)
    np.savez('speech.npz', **out)
    for sp in ('val', 'test'):                               # 連続音声: 全クリップを間を空けて並べる
        r = np.random.default_rng(5); xs, ev, p = [np.zeros(SR * 2, np.float32)], [], SR * 2; seg = []
        for i in r.permutation([i for i, m in enumerate(M) if SPLIT[m['spk']] == sp]):
            m = M[i]; x, sr = load('wav/' + m['f']); x = augment(resample(x, sr), r, True); x *= .1 * 10 ** (r.uniform(-5, 5) / 20) / np.abs(x).max()
            if m['pos']: ev.append(p / SR + m['end'])
            seg.append((p / SR, (p + len(x)) / SR, m['text']))
            g = np.zeros(int(r.uniform(.3, 1.2) * SR), np.float32); xs += [x, g]; p += len(x) + len(g)
        x = np.concatenate(xs); x += noise(len(x), r) * np.sqrt(np.mean(x ** 2)) * 10 ** (-20 / 20); np.savez(f'stream_{sp}.npz', db=frames_db(x), ev=np.array(ev), t0=[q[0] for q in seg], text=[q[2] for q in seg]); print('stream', sp, round(len(x) / SR), '秒', len(ev), '回')
