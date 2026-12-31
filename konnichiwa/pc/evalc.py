"""C版(fw/kws.h)の検出率。evalc.py val|test [倍率 雑音LSB]...  ADCは8個足し・2倍(今の fw/main.c と同じ)。組なしなら音をそのまま入れる。採点は voice/arch/final.py と同じ(組ごとの平均)"""
import sys, os, glob, subprocess, numpy as np; from concurrent.futures import ThreadPoolExecutor as TP; H = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; A = H + 'voice/arch/audio4_eval/'
def ev(d, e, b=0, n=2):
    h = np.lib.stride_tricks.sliding_window_view(d > b, n).all(1); t = (np.arange(len(h)) + 26 + n) * .04 + .064; hit = np.zeros(len(e), bool); fa = 0; last = -9
    for u in t[h]:
        if u - last < 1: continue
        last = u; m = np.flatnonzero((u > e - .25) & (u < e + .8)); fa += not len(m); hit[m] = True
    return hit, fa
def one(k, cmd):
    z = np.load(A + k + '.npz'); d = np.frombuffer(subprocess.run(cmd, input=z['x'].tobytes(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout, np.int32)
    return z['e'], d
def go(sp, cmd, w=3):
    K = [os.path.basename(p)[:-4] for p in sorted(glob.glob(A + sp + '_*.npz'))]; g = {}
    with TP(w) as ex: R = list(ex.map(lambda k: one(k, cmd), K))
    for k, (e, d) in zip(K, R):
        T = (len(np.load(A + k + '.npz')['x']) - 1024) // 640 + 1; d = d[:len(d)]; s = d[OFF:]; h, fa = ev(s, e); p = k.split('_'); g.setdefault(p[1] + {'quiet': '静', 'far': '小'}.get(p[2], '騒' + p[-1]), []).append((h.mean(), fa / (len(s) * .04 / 60)))
    t = {k: np.mean(v, 0) for k, v in g.items()}; return np.mean(list(t.values()), 0), t
OFF = 28      # C版は最初の区切りが640サンプル早い(28 = 27 + 1)
if __name__ == '__main__':
    v = sys.argv[2:]; J = [('そのまま', [H + 'konnichiwa/pc/run'])] if not v else [(f'倍率{v[i]} 雑音{v[i+1]}LSB', [H + 'konnichiwa/pc/adc', v[i], v[i + 1], '8', '1']) for i in range(0, len(v), 2)]
    for n, c in J: m, t = go(sys.argv[1], c); print(f'{sys.argv[1]} {n}: 検出 {100*m[0]:.1f}% 誤検出 {m[1]:.2f}回/分 |', ' '.join(f'{k} {100*a:.0f}%/{b:.2f}' for k, (a, b) in t.items()), flush=True)
