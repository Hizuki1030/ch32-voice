"""連続音声の評価用。make4(split, src, cond, seed) -> (音声, こんにちはの終了時刻)。frames_db は streams4/<split>_<src>_<cond>.npz に保存
src: or=OpenRouterの声(testは学習に無い提供元) / vv=VOICEVOX。cond: quiet(静かな部屋) far(小さい声-36dB) s<環境音番号>_<SNR dB>"""
import json, sys; from scene import *; from concurrent.futures import ProcessPoolExecutor
def conds(split): n = {'val': 4, 'test': 8}[split]; return ['quiet', 'far'] + [f's{i}_{q}' for q in (20, 10) for i in range(n)]
def make4(split, src, cond, seed=1):
    os.chdir(V); A = [m for m in json.load(open(OR + '/items.json')) if m['split'] == split and (m['prov'] == 'voicevox') == (src == 'vv')]; h = {'quiet': 1, 'far': 2}.get(cond) or 10 + int(cond[1:].split('_')[0]) * 100 + int(cond.split('_')[1])
    r = np.random.default_rng([seed, h, len(A), split == 'test']); B = rirs(split); xs, e, p = [np.zeros(3 * SR, np.float32)], [], 3 * SR; rm = []
    for i in r.permutation(len(A)):
        m = A[i]; x = resample(*load(m['path'])); x = np.r_[x / np.abs(x).max(), np.zeros(SR // 3, np.float32)]; x = conv(x, B[r.integers(len(B))][0]); x = mic(x, r) if r.random() < .5 else x; x = x / np.abs(x).max() * 10 ** (r.uniform(-5, 5) / 20)
        if m['pos']: e.append(p / SR + m['end'])
        g = np.zeros(int(r.uniform(.05, 1.) * SR), np.float32); xs += [x, g]; p += len(x) + len(g); a = np.abs(x); rm.append(np.sqrt(np.mean(x[a > .1 * a.max()] ** 2)))
    x = np.concatenate(xs); rms = np.median(rm)
    if cond in ('quiet', 'far'): x = x * 10 ** ((-10 if cond == 'quiet' else -31) / 20) + color(len(x), r, 1) * 10 ** (-60 / 20)
    else: i, q = cond[1:].split('_'); x = (x + ambient(len(x), r, split, int(i)) * rms * 10 ** (-int(q) / 20)) * 10 ** (-12 / 20) + color(len(x), r, 0) * 10 ** (-65 / 20)
    return pcm(x), np.array(e)
def job(a):
    x, e = make4(*a); D = frames_db(x); D2 = frames_db(x); assert np.array_equal(D, D2); np.savez(f'{OR}/streams4/{a[0]}_{a[1]}_{a[2]}.npz', db=D, ev=e); return a, len(x) / SR / 60, len(e)
if __name__ == '__main__':
    os.makedirs(OR + '/streams4', exist_ok=True); J = [(s, c, k) for s in ('val', 'test') for c in ('or', 'vv') for k in conds(s)]; J = [j for j in J if not os.path.exists(f'{OR}/streams4/{"_".join(j)}.npz')]
    with ProcessPoolExecutor(6) as ex: [print(*r, flush=True) for r in ex.map(job, J)]
