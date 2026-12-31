"""FFTを使わない前処理(整数計算そのまま)。生の音 int16 -> 帯域ごとの対数の強さ(1 = 0.75dB)  (B, フレーム, 帯域)
oct: 半分に間引きながら同じ短いFIRを使い回す / iir: 2次の帯域フィルタ / fft: 今のFFT(基準、同じ単位にするだけ)
フレームtは 1024+640t サンプル目で終わる(今のFFT版と同じ時刻)。40ms分をまとめる"""
import os, sys, numpy as np, torch, torch.nn.functional as F
A = os.path.dirname(os.path.abspath(__file__)); DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
HB = np.array([-1, 0, 9, 16, 9, 0, -1]); HBS = 5                                     # 半帯域FIR(7タップ、和32、係数は1,8+1,16だけ = 乗算なし)
HB11 = np.array([3, 0, -25, 0, 150, 256, 150, 0, -25, 0, 3]); 
def bank(cs, bw, taps):                                                             # 中心(サンプリング周波数比)、帯域幅係数 -> 8bit係数
    n = np.arange(taps) - (taps - 1) / 2; w = np.hanning(taps + 2)[1:-1]; h = np.stack([w * np.cos(2 * np.pi * c * n) for c in cs]); h -= w[None] * (h.sum(1, keepdims=True) / w.sum()); return np.round(h / np.abs(h).max() * 127 ).astype(int)
class Oct:
    """per: オクターブごとの帯域数(上から)。taps: FIRの長さ。outs: 40msあたり何回FIRを計算するか"""
    def __init__(s, per=(5, 6, 5, 4, 3, 2), taps=48, outs=40, top=.95, hb=HB, inbits=16):
        s.per, s.taps, s.outs, s.hb = per, taps, outs, hb; s.h = [bank([.25 * 2 ** ((j + .5) / p) * top for j in range(p)], 1, taps) for p in per]; s.nb = sum(per); s.shift = 7; s.hs = int(np.log2(hb.sum())); s.inb = inbits
    def info(s): r = [min(s.outs, 640 >> o) for o in range(len(s.per))]; return dict(帯域=s.nb, 係数=len({tuple(np.round(q)) for h in s.h for q in h.tolist()}) * s.taps // 2, 積和毎フレーム=int(sum(p * s.taps * n for p, n in zip(s.per, r)) + sum((640 >> o) // 2 * 5 for o in range(len(s.per) - 1))))
    def __call__(s, x):
        """x: (B, N) int16 -> (B, T, 帯域) 対数(整数)"""
        x = x.to(DEV).double(); T = (x.shape[1] - 1024) // 640 + 1; out = []; end = 1024 + 640 * np.arange(T)
        for o, h in enumerate(s.h):
            st = max(1, (640 >> o) // s.outs); L = s.taps; f = torch.tensor(h[:, ::-1].copy(), device=DEV, dtype=torch.float64)[:, None]; m = (640 >> o) // st            # 1フレームの計算回数
            y = F.conv1d(F.pad(x[:, None], (L - 1, 0)), f)                                      # y[n] は サンプルnまでを使った値
            n0 = (1024 >> o) - 1; idx = torch.tensor(n0 + (np.arange(T)[:, None] * (640 >> o)) - np.arange(m)[None, ::-1] * st, device=DEV).clamp(min=0)
            v = torch.floor(y[:, :, idx.reshape(-1)] / 2 ** s.shift).abs().reshape(len(x), len(h), T, m).sum(3) * (s.outs // m if m < s.outs else 1); out.append(v.flip(1))
            if o < len(s.h) - 1: k = torch.tensor(s.hb[::-1].copy(), device=DEV, dtype=torch.float64)[None, None]; z = F.conv1d(F.pad(x[:, None], (len(s.hb) - 1, 0)), k)[:, 0]; x = torch.floor(z / 2 ** s.hs + .5).clamp(-32768, 32767)[:, 1::2]
        return ilog(torch.cat(out, 1)).transpose(1, 2).flip(2)                       # 低い帯域から並べる
def ilog(v):                                                                       # 8*log2 の近似: 最上位bitの位置と、続く3bit
    v = v.clamp(min=1); e = torch.floor(torch.log2(v + 1e-9) + 1e-12); e = torch.where(v < 2 ** e, e - 1, e); return (e * 8 + torch.floor(v / 2 ** e * 8) - 8)
class Oct2(Oct):
    """回路を小さくした版: 間引きFIRは和128・絶対値の和も128(あふれない)で四捨五入なし、強さは >>9 と符号反転のみ"""
    def __init__(s, n=5, octs=5, taps=48, outs=40): super().__init__((n,) * octs, taps, outs, hb=np.array([-4, 0, 32, 56, 32, 0, -4])); s.shift = 9
    def __call__(s, x):
        x = x.to(DEV).double(); T = (x.shape[1] - 1024) // 640 + 1; out = []; c = lambda h: torch.tensor(np.ascontiguousarray(h), device=DEV, dtype=torch.float64)
        for o, h in enumerate(s.h):
            m = s.outs; st = (640 >> o) // m; L = s.taps; n0 = (1024 >> o) - 1; idx = torch.tensor(n0 + (np.arange(T)[:, None] * (640 >> o)) - np.arange(m)[None, ::-1] * st, device=DEV).clamp(min=0).reshape(-1); a = int(n0 + 1) % st                       # 必要な所だけ計算(st飛ばし)
            y = F.conv1d(F.pad(x[:, None], (L - 1 - (st - 1) if L >= st else 0, 0)), c(h)[:, None], stride=st) if L >= st else None; v = torch.floor(y[:, :, (idx + 1) // st - 1] / 512); v = torch.where(v < 0, -v - 1, v).reshape(len(x), len(h), T, m).sum(3); out.append(v.flip(1))
            if o < len(s.h) - 1: x = torch.floor(F.conv1d(F.pad(x[:, None], (5, 0)), c(s.hb)[None, None], stride=2)[:, 0] / 128)
        return ilog(torch.cat(out, 1)).transpose(1, 2).flip(2)
class IIR:
    """2次の帯域フィルタ1段(または2段)。係数は12bit。状態は倍精度で近似(桁の影響は別途)"""
    def __init__(s, nb=24, lo=125, hi=7200, stages=1, q=1.):
        mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); e = inv(np.linspace(mel(lo), mel(hi), nb + 1)); s.c, s.bw, s.st, s.nb = np.sqrt(e[1:] * e[:-1]), np.diff(e) * q, stages, nb
    def __call__(s, x):
        x = x.to(DEV).float(); n = x.shape[1]; T = (n - 1024) // 640 + 1; X = torch.fft.rfft(x, n + 8192); w = torch.arange(X.shape[1], device=DEV) * 2 * np.pi / (n + 8192); z1 = torch.exp(-1j * w); out = []
        for c, b in zip(s.c, s.bw):
            w0 = 2 * np.pi * c / 16000; al = np.tan(np.pi * b / 16000); r = lambda v: np.round(v * 2048) / 2048; a0 = 1 + al; B, a1, a2 = al / a0, r(-2 * np.cos(w0) / a0), r((1 - al) / a0); H = B * (1 - z1 ** 2) / (1 + a1 * z1 + a2 * z1 ** 2); y = torch.fft.irfft(X * H ** s.st, n + 8192)[:, :n].abs()
            cs = F.pad(y.double().cumsum(1), (1, 0)); en = 1024 + 640 * torch.arange(T, device=DEV); out.append((cs[:, en] - cs[:, en - 640]))
        return ilog(torch.floor(torch.stack(out, 1) / 4)).transpose(1, 2)
class FFT:
    nb = 28
    def __init__(s, sm=1):
        sys.path.insert(0, A + '/..'); from feat import EDGE, WIN; s.E, s.W = EDGE, torch.tensor(WIN, device=DEV)
    def __call__(s, x):
        P = torch.fft.rfft(x.to(DEV).float().unfold(1, 1024, 640) / 32768 * s.W).abs() ** 2; c = F.pad(P.double().cumsum(2), (1, 0)); e = torch.tensor(s.E, device=DEV); m = (c[:, :, e[1:]] - c[:, :, e[:-1]]) / (e[1:] - e[:-1]); return torch.floor((10 * torch.log10(m + 1e-9) + 90) / .75275 + .5).clamp(min=0)
FR = dict(v55=lambda: Oct2(), v65=lambda: Oct2(6), v55s=lambda: Oct2(outs=20), v55t=lambda: Oct2(taps=32), v55st=lambda: Oct2(taps=32, outs=20), v45st=lambda: Oct2(4, 5, 32, 20), u55=lambda: Oct((5,)*5), u55s=lambda: Oct((5,)*5, 48, 20), u55t=lambda: Oct((5,)*5, 32), u65=lambda: Oct((6,)*5), u46=lambda: Oct((6,)*4), u45=lambda: Oct((4,)*5, 32), fft=lambda: FFT(), oct25=lambda: Oct(), oct28=lambda: Oct((6, 7, 6, 4, 3, 2)), oct16=lambda: Oct((3, 4, 4, 3, 2), 32), oct20=lambda: Oct((4, 5, 5, 4, 2), 48), oct25s=lambda: Oct(outs=20), oct25l=lambda: Oct(taps=64), oct19=lambda: Oct((4, 5, 4, 3, 2, 1), 32, 20), iir24=lambda: IIR(24), iir16=lambda: IIR(16), iir24b=lambda: IIR(24, stages=2, q=1.5))
if __name__ == '__main__':
    import glob; SET = '4' if sys.argv[1] in ('4', '4e') else ''; EO = sys.argv[1] == '4e'
    for k in sys.argv[1 + bool(SET):]:
        f = FR[k](); print(k, f.info() if hasattr(f, 'info') else f.nb, flush=True); B = 64; o = []
        if not EO:
            X = np.load(A + f'/audio{SET}_train.npy', mmap_mode='r')
            for i in range(0, len(X), B): o.append(f(torch.tensor(np.array(X[i:i + B]))).to(torch.uint8).cpu().numpy())
            q = np.concatenate(o)
        if SET and not EO: np.save(f'{A}/fr4_{k}_tr.npy', q); continue
        if SET: e = {os.path.basename(p)[:-4]: f(torch.tensor(np.load(p)['x'])[None])[0].to(torch.uint8).cpu().numpy() for p in sorted(glob.glob(A + f'/audio4_eval/{os.environ.get("SP", "val")}_*.npz'))}; q = np.load(f'{A}/fr4_{k}_tr.npy')
        else: z = np.load(A + '/audio_eval.npz'); e = {f'd{i}': f(torch.tensor(z[f'x{i}'])[None])[0].to(torch.uint8).cpu().numpy() for i in range(46)}
        np.savez(f'{A}/fr{SET}_{k}.npz', train=q, **e) if os.environ.get('SP') != 'test' else np.savez(f'{A}/frt_{k}.npz', **e); print(k, q.shape, '最大', q.max(), flush=True)
