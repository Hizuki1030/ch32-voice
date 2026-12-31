"""音声 -> FFT -> 28帯域のdB -> 28フレーム(1.12秒)の窓。1bit化は bits() """
import numpy as np, wave
SR, N, HOP, NB, NF = 16000, 1024, 640, 28, 28      # 64ms窓、40msごと
def _bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    e = np.round(inv(np.linspace(mel(120), mel(7200), NB + 1)) / SR * N).astype(int)
    for i in range(1, NB + 1): e[i] = max(e[i], e[i - 1] + 1)
    return e
EDGE = _bank(); WIN = np.hanning(N).astype(np.float32)
def load(path):
    w = wave.open(str(path)); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768; return x, w.getframerate()
def resample(x, src, dst=SR):
    X = np.fft.rfft(x); n = int(round(len(x) * dst / src)); Y = np.zeros(n // 2 + 1, X.dtype); m = min(len(X), len(Y)); Y[:m] = X[:m]
    return (np.fft.irfft(Y, n) * n / len(x)).astype(np.float32)
def frames_db(x):
    k = 1 + (len(x) - N) // HOP; f = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP][:k] * WIN
    P = np.abs(np.fft.rfft(f)) ** 2; c = np.concatenate([np.zeros((k, 1)), np.cumsum(P, 1)], 1)
    return (10 * np.log10((c[:, EDGE[1:]] - c[:, EDGE[:-1]]) / np.diff(EDGE) + 1e-9)).astype(np.float32)   # (フレーム, 帯域)
def windows(db): return np.lib.stride_tricks.sliding_window_view(db, NF, axis=0)      # (窓, 帯域, 時間) 窓iは i..i+27フレーム
def rel(w):
    """窓内の最大-40dBより小さい値は底上げしてから、窓の平均を引く。無音の深さや声の大きさに影響されにくい"""
    w = np.maximum(w, w.max((1, 2), keepdims=True) - 40); return w - w.mean((1, 2), keepdims=True)
def bits(w, mode, c):
    """abs: dB > c(帯域ごとの固定値) / rel: dB - 窓の平均 > c(声の大きさに影響されない)"""
    if mode == 'rel': w = rel(w)
    return (w > np.asarray(c)[None, :, None]).reshape(len(w), -1).astype(np.uint8)

def level(w, T=15.):
    """窓内の最大がT dBになるよう±30dBの範囲で音量をそろえる"""
    return w + np.clip(T - w.max((1, 2), keepdims=True), -30, 30)
KINDS = {'t2': (-6, 6), 't3': (-9, 0, 9), 't4': (-12, -4, 4, 12), 'd3': (0, 'dt', 'db'), 't2d': (-6, 6, 'dt', 'db')}
def planes(w, kind, c, xp=np):
    """w: そろえた後のdB (n,28,28)。面ごとに0/1: 数値=帯域の基準c+その値を超えたか, dt=2フレーム前より大, db=1つ低い帯域との差が平均より大"""
    c0, cb = c; out = []
    for k in KINDS[kind]:
        if k == 'dt': q = xp.zeros_like(w); q[:, :, 2:] = w[:, :, 2:] - w[:, :, :-2]; out.append(q > 1.5)
        elif k == 'db': q = xp.zeros_like(w); q[:, 1:] = w[:, 1:] - w[:, :-1] - cb[None, 1:, None]; out.append(q > 0)
        else: out.append(w > c0[None, :, None] + k)
    return xp.stack(out, 1)
def refs(pos): return np.median(pos, (0, 2)), np.r_[0, np.median(pos[:, 1:] - pos[:, :-1], (0, 2))].astype(np.float32)
def bits2(w, kind, c): return planes(level(w), kind, c).reshape(len(w), -1).astype(np.uint8)
# --- v3: 雑音の床を引く。床 = 直近75フレーム(3秒)の下から15%の値(帯域ごと)。床+GATE dBを超えた所だけ1になれる
HIST, GATE = 75, 8.
def floors(db):
    """各フレームまでの直近HISTフレームの床 (フレーム, 帯域)"""
    p = np.concatenate([np.full((HIST - 1, db.shape[1]), np.nan, np.float32), db]); v = np.lib.stride_tricks.sliding_window_view(p, HIST, axis=0); out = np.empty_like(db)
    for a in range(0, len(db), 2000):
        s = np.sort(v[a:a + 2000], axis=2); n = np.minimum(np.arange(a, a + len(s)) + 1, HIST); out[a:a + len(s)] = np.take_along_axis(s, ((n * 15) // 100)[:, None, None], 2)[..., 0]   # nanは末尾に並ぶ
    return out
def level3(w, fl):
    """最大を15dBにそろえる(±50dB)。床も同じだけずらして返す"""
    g = np.clip(15 - w.max((1, 2), keepdims=True), -50, 50); return w + g, fl + g[:, :, 0]
def bits3(w, fl, kind, c): w, fl = level3(w, fl); return (planes(w, kind, c) & (w > fl[:, :, None] + GATE)[:, None]).reshape(len(w), -1).astype(np.uint8)
