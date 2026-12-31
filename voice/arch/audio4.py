"""新データ(or/data4.py, stream4.py)と同じ作り方で、音そのものを保存 -> audio4_train.npy, audio4_y.npy, audio4_eval/<split>_<src>_<cond>.npz。audio4.py train|eval"""
import sys, os; sys.dont_write_bytecode = True; V = (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice'); sys.path[:0] = [V, V + '/arch', V + '/or']
import json, numpy as np; from concurrent.futures import ProcessPoolExecutor; import data4; from data4 import *; TL = 136; LS = (TL - 1) * HOP + N; i16 = lambda x: np.round(x * 32768).clip(-32768, 32767).astype(np.int16)
def aj(a):
    """data4.job をそのまま動かし、最後に対数へ変える直前の音を取り出す。目印は同じ式で全フレームにつける"""
    k, seed = a; c = {}; f0 = data4.frames_db
    def cap(x): c['x'] = x; return f0(x)
    w0 = data4.windows; tt = {}
    def win(D): tt['n'] = len(D); return w0(D)
    data4.frames_db, data4.windows = cap, win; data4.job(a); data4.frames_db, data4.windows = f0, w0; x = c['x']; n = 1 + (len(x) - N) // HOP
    if k < 0: y = np.zeros(n, np.int8)
    else:                                                   # 乱数の先頭を同じ順に引き直して、話速と前の長さを得る
        r = np.random.default_rng(seed); m = data4.G['A'][k]; s = 1. if m['pos'] and r.random() < .3 else r.uniform(.84, 1.2); a0 = int(r.uniform(3.2, 3.6) * SR); t = np.arange(n) * HOP / SR + N / SR - a0 / SR; y = np.zeros(n, np.int8)
        if m['pos']: e = m['end'] / s; y[(t > e - .22) & (t < e + .62)] = -1; y[(t >= e + .02) & (t <= e + .30)] = 1
    y[:27] = -1; x = i16(x[:(n - 1) * HOP + N])[-LS:]; y = y[-TL:]
    return (np.pad(x, (LS - len(x), 0), 'reflect') if len(x) < LS else x), np.r_[np.full(TL - len(y), -1, np.int8), y]
def ej(a):
    from stream4 import make4; o = f'{V}/arch/audio4_eval/{"_".join(a)}.npz'
    if not os.path.exists(o): x, e = make4(*a); np.savez(o, x=i16(x), e=e)
    return a
if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        from stream4 import conds; os.makedirs(V + '/arch/audio4_eval', exist_ok=True)
        with ProcessPoolExecutor(5) as ex: list(ex.map(ej, [(s, c, k) for s in ('val', 'test') for c in ('or', 'vv') for k in conds(s)]))
    else:
        A = json.load(open(OR + '/items.json')); data4.G.update(A=A, sp='train'); ix = [i for i, m in enumerate(A) if m['split'] == 'train']; data4.G['O'] = [i for i in ix if not A[i]['pos']]; rirs('train'); envs('train')
        rep = lambda m: (7 if m['prov'] == 'voicevox' else 4) if m['pos'] else (4 if m['prov'] == 'voicevox' else 3); J = [(i, i * 100 + c) for i in ix for c in range(rep(A[i]))] + [(-1, (1 << 27) + c) for c in range(3000)]; J = [J[i] for i in np.random.default_rng(0).permutation(len(J))]
        X = np.lib.format.open_memmap(V + '/arch/audio4_train.npy', 'w+', np.int16, (len(J), LS)); Y = np.zeros((len(J), TL), np.int8); print(len(J), flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for i, (x, y) in enumerate(ex.map(aj, J, chunksize=16)): X[i], Y[i] = x, y
        X.flush(); np.save(V + '/arch/audio4_y.npy', Y); print('完了', Y.shape, (Y == 1).mean(), flush=True)
