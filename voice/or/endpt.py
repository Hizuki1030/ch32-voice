"""単独の「こんにちは」の始まりと終わりを、短時間パワーから求める"""
import sys, os, numpy as np; sys.path.insert(0, (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice')); from feat import load, resample, SR
def span(x, drop):
    x = x - x.mean(); X = np.fft.rfft(x); X[:int(80 * len(x) / SR)] = 0; x = np.fft.irfft(X, len(x)); n = 320; h = 80
    if len(x) < n * 2: return 0, len(x) / SR
    c = np.r_[0, np.cumsum(x ** 2)]; i = np.arange(0, len(x) - n, h); p = 10 * np.log10((c[i + n] - c[i]) / n + 1e-10); on = p > p.max() - drop
    # 0.25秒以上の無音で切れた離れ小島(息・雑音)は捨て、最大の塊を取る
    k = np.flatnonzero(on); g = np.split(k, np.flatnonzero(np.diff(k) > .25 * SR / h) + 1); b = max(g, key=len); return i[b[0]] / SR, (i[b[-1]] + n) / SR
if __name__ == '__main__':
    import json; os.chdir((os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice')); M = [m for m in map(json.loads, open('meta.jsonl')) if m['text'] == 'こんにちは'][::3]; X = [resample(*load('wav/' + m['f'])) for m in M]
    for d in (15, 18, 20, 22, 25, 30, 35):
        e = np.array([span(x, d)[1] - m['end'] for x, m in zip(X, M)]); s = np.array([span(x, d)[0] - m['start'] for x, m in zip(X, M)]); print(d, '終了の誤差 中央', e.__abs__().mean().round(3), np.percentile(e, [5, 25, 50, 75, 95]).round(3), '開始', np.percentile(s, [5, 50, 95]).round(3))
