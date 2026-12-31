"""部屋の響き(鏡像法)・環境音・マイク特性。split('train','val','test')ごとに部屋も環境音も別"""
import os, sys, glob, numpy as np; V = (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice'); sys.path.insert(0, V); from feat import *
OR = V + '/or'
def rir(r, L, src, mic, rt):
    """直方体の部屋の鏡像法。直接音=1に正規化"""
    L = np.array(L); vol = L.prod(); S = 2 * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2]); al = min(.95, .161 * vol / (S * rt)); be = np.sqrt(1 - al); n = int(SR * min(rt, .7)); K = np.minimum(np.ceil(343 * n / SR / (2 * L)).astype(int), 14)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in K], indexing='ij'), -1).reshape(-1, 3); h = np.zeros(n + 64); d0 = np.linalg.norm(src - mic)
    for q in np.ndindex(2, 2, 2):
        q = np.array(q); p = (1 - 2 * q) * src + 2 * g * L - mic; d = np.linalg.norm(p, axis=1); k = np.abs(2 * g - q).sum(1); t = (d - d0) / 343 * SR; m = t < n; a = be ** k[m] * d0 / d[m] * np.where(k[m] > 1, r.choice([-1, 1], m.sum()), 1); np.add.at(h, t[m].astype(int), a)
    return h.astype(np.float32)
def bank(split, n):
    r = np.random.default_rng({'train': 101, 'val': 202, 'test': 303}[split]); B = []
    for _ in range(n):
        L = np.array([r.uniform(2, 8), r.uniform(1.8, 6), r.uniform(2.2, 3.2)]); mic = np.array([r.uniform(.2, L[0] - .2), r.uniform(.2, L[1] - .2), r.uniform(.5, 1.4)])
        for _ in range(50):
            s = np.array([r.uniform(.3, L[0] - .3), r.uniform(.3, L[1] - .3), r.uniform(.9, 1.8)]); d = np.linalg.norm(s - mic)
            if .25 < d < 5: break
        B.append((rir(r, L, s, mic, r.uniform(.15, .7)), d))
    return B
_c = {}
def rirs(split):
    if split not in _c:
        p = f'{OR}/rir_{split}.npy'
        if not os.path.exists(p): np.save(p, np.array([(h, d) for h, d in bank(split, {'train': 240, 'val': 30, 'test': 40}[split])], dtype=object), allow_pickle=True)
        _c[split] = np.load(p, allow_pickle=True)
    return _c[split]
def envs(split):
    k = 'e' + split
    if k not in _c: _c[k] = [resample(*load(f)) for f in sorted(glob.glob(f'{OR}/env/{split}_*.wav'))]
    return _c[k]
def conv(x, h): n = len(x) + len(h); m = 1 << int(np.ceil(np.log2(n))); return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h, m), m)[:len(x)].astype(np.float32)
def color(n, r, k): X = np.fft.rfft(r.standard_normal(n)); X /= (np.arange(len(X)) / n * SR + 20.) ** (k / 2); y = np.fft.irfft(X, n); return (y / y.std()).astype(np.float32)
def ambient(n, r, split, i=None):
    """環境音を繰り返してn点。つなぎ目は0.1秒で混ぜる"""
    E = envs(split); e = E[r.integers(len(E)) if i is None else i]; f = SR // 10; w = np.linspace(0, 1, f, dtype=np.float32); y = np.zeros(n + len(e), np.float32); p = -int(r.integers(len(e) // 2)); 
    while p < n:
        a = max(p, 0); s = e[a - p:].copy(); 
        if p > 0: s[:f] *= w
        s[-f:] *= w[::-1]; m = min(len(s), len(y) - a); y[a:a + m] += s[:m]; p += len(e) - f
    y = y[:n]; return y / (y.std() + 1e-9)
def mic(x, r, dB=6):
    X = np.fft.rfft(x); f = np.linspace(0, 1, 7); X *= 10 ** (np.interp(np.linspace(0, 1, len(X)), f, r.uniform(-dB, dB, 7)) / 20)
    hz = np.arange(len(X)) / len(x) * SR; fc = r.uniform(50, 250); X *= hz / np.hypot(hz, fc)          # 小さなマイクは低音が弱い
    if r.random() < .25: X *= 1 / np.sqrt(1 + (hz / r.uniform(3500, 7000)) ** 8)                      # 高音が落ちるマイク・通話
    return np.fft.irfft(X, len(x)).astype(np.float32)
def pcm(x): return (np.round(x.clip(-1, 1) * 32767) / 32768).astype(np.float32)
