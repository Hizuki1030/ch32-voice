"""計算の照合に使う試験音を作る(声は使わない)。b0..b2 = 60秒、b3 = 10秒、16kHz int16。追加ライブラリ不要"""
import array, math, os, random, sys
H = os.path.dirname(os.path.abspath(__file__))
for k, sec in enumerate((60, 60, 60, 10)):
    p = f'{H}/b{k}.s16'
    if os.path.exists(p): continue
    r = random.Random(k); o = array.array('h'); ph = [0.] * 6
    while len(o) < sec * 16000:                                   # 0.05〜0.4秒ごとに高さと大きさが変わる倍音 + 雑音
        n = int(r.uniform(.05, .4) * 16000); f0 = r.uniform(80, 400); a = 10 ** r.uniform(1, 4.2) * (r.random() < .7); g = [r.random() ** 2 for _ in ph]; nz = 10 ** r.uniform(0, 3.5)
        for _ in range(n):
            v = r.gauss(0, nz)
            for i in range(6): ph[i] += 2 * math.pi * f0 * (1 + i * 3) / 16000; v += a * g[i] * math.sin(ph[i])
            o.append(max(-32768, min(32767, int(v))))
    o = o[:sec * 16000]
    if sys.byteorder == 'big': o.byteswap()
    open(p, 'wb').write(o.tobytes())
