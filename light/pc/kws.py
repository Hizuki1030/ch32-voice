#!/usr/bin/env python3
"""基板(CH32V003)とUSBで話す。追加ライブラリ不要(testだけ numpy と torch が必要)
  kws.py watch            「つけて/消して」に反応したら表示。5秒ごとにマイクの様子も出す(Ctrl-Cで終了)
  kws.py mic [秒]         マイクの直流の中心、振れ、音の大きさを測る
  kws.py stat             状態を1回表示
  kws.py test 音.npz 開始秒 秒 [--break]   録音を基板へ送り、点がPythonと同じか確かめる(--break: 音を1か所壊す = 不合格になるはず)
  kws.py boot             書き込み待ちにする"""
import sys, os, glob, time, fcntl, struct
IOC = lambda nr, n: 3 << 30 | n << 16 | ord('H') << 8 | nr
class Bd:
    def __init__(s, wait=0):
        t = time.time()
        while True:
            for p in glob.glob('/sys/class/hidraw/hidraw*'):
                u = open(p + '/device/uevent').read().upper()
                if '1209' in u and 'D003' in u:
                    try: s.f = os.open('/dev/' + os.path.basename(p), os.O_RDWR); return
                    except PermissionError: sys.exit(f'/dev/{os.path.basename(p)} を開く権限がありません。README の udev の手順をお願いします')
            if time.time() - t > wait: sys.exit('検出プログラムの入った基板(USB 1209:d003)が見つかりません')
            time.sleep(.3)
    def tx(s, b):
        for i in range(5):
            try: return fcntl.ioctl(s.f, IOC(6, len(b)), bytes(b))
            except OSError:
                if i == 4: raise
                time.sleep(.02)
    def cmd(s, c, pay=b'', n=0): s.tx((bytes([0xaa, ord(c), n, 0]) + pay).ljust(128 if c == 'A' else 8, b'\0'))
    def st(s):
        for i in range(8):
            try: b = fcntl.ioctl(s.f, IOC(7, 48), bytes([0xab]) + bytes(47))
            except OSError: time.sleep(.02); continue
            if b[0] == 0xab and b[44:] == b'KMS3': break
        else: raise IOError('状態を読めません')
        d = s.head(b); d['score'] = struct.unpack('<4i', b[16:32]); d.update(zip('dc lo hi stack tnet tblk'.split(), struct.unpack('<6H', b[32:44]))); return d
    def head(s, b=None):
        b = b or s.get(0xab, 16); return dict(zip('id mode frames det over rxn done avg last'.split(), struct.unpack('<BBHHHBBHi', b[:16])))
    def get(s, r, n):
        for i in range(8):
            try: return fcntl.ioctl(s.f, IOC(7, n), bytes([r]) + bytes(n - 1))
            except OSError: time.sleep(.02)
        raise IOError('読めません')
    def cap(s):                                                    # 生の音 512サンプル(16kHz)
        import array; s.cmd('C'); t = time.time()
        while s.head()['mode'] != 2: time.sleep(.03); assert time.time() - t < 3, '取り込めません'
        o = b''
        for i in range(16): s.cmd('P', n=i); time.sleep(.004); o += s.get(0xac, 64)
        return array.array('h', o)
def show(d): print(f"コマ {d['frames']} 検出 {d['det']} 取りこぼし {d['over']} | A0の中心 {d['dc']/8:.1f}/1023 最小 {d['lo']/8:.0f} 最大 {d['hi']/8:.0f} 平均振れ {d['avg']/128:.2f} | 網の最長 {d['tnet']/1000:.2f}ms 音の処理の最長 {d['tblk']}us 空きRAM {d['stack']}バイト")
def main():
    a = sys.argv[1:] or ['watch']
    if a[0] == 'stat': show(Bd().st())
    elif a[0] == 'boot': os.write(1, '書き込み待ちへ切り替えます\n'.encode()); b = Bd(); b.cmd('B')
    elif a[0] == 'watch':
        b = Bd(10); n = b.st()['det']; t = time.time(); print('待っています', flush=True)
        while True:
            d = b.head()
            if d['det'] != n: n = d['det']; q = b.st()['score']; print(time.strftime('%H:%M:%S'), {1: 'light on  (つけて)', 2: 'light off (消して)'}.get(q[2], q[2]), f'つけて{q[3] & 65535}回 消して{q[3] >> 16 & 65535}回', '振れ %.1f' % (d['avg'] / 128), flush=True)
            if time.time() - t > 5: t = time.time(); show(b.st()); sys.stdout.flush()
            time.sleep(.1)
    elif a[0] == 'mic':
        b = Bd(); T = float(a[1]) if len(a) > 1 else 10; b.cmd('Z'); t = time.time(); f0 = b.st()['frames']; R = []
        while time.time() - t < T: R.append(b.st()); time.sleep(.064)
        el = time.time() - t; av = sorted(r['avg'] / 128 for r in R); show(R[-1]); print(f"{el:.1f}秒: 中心 {sum(r['dc'] for r in R)/len(R)/8:.1f}/1023  静かな所の平均振れ {av[len(av)//20]:.2f}  中央 {av[len(av)//2]:.2f}  最大 {av[-1]:.2f}  山から谷 最大 {max(r['hi']-r['lo'] for r in R)/8:.0f} (単位: ADCの1目盛り)"); print(f"コマの速さ {((R[-1]['frames']-f0)&65535)/el:.2f}/秒 (25なら正常)")
    elif a[0] == 'test':
        import numpy as np, subprocess; H = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sys.path[:0] = [H + 'export', H + 'light/pc']; sys.dont_write_bytecode = True
        x = np.load(a[1])['x'][int(float(a[2]) * 16000):int((float(a[2]) + float(a[3])) * 16000)]; fn = os.path.abspath(a[1]); from lmodel import load, setthr, gold
        A, L = load('b1'); setthr(L, (1.0256996988766218, 1.23828125)); g = gold(x, A, L)[0][:, 0]; y = x.copy()
        if '--break' in a: y[len(y) // 2:len(y) // 2 + 2000] ^= 0x700
        b = Bd(); b.cmd('T'); time.sleep(.1); S = []; f = 0; t = time.time()
        for i in range(0, len(y), 62):
            p = y[i:i + 62]; b.cmd('A', p.astype('<i2').tobytes(), len(p)); m = 0
            while True:
                d = b.head()
                if d['done'] == d['rxn'] and d['frames'] == (i + len(p) + 256) // 640 & 65535: break
                m += 1
                if m > 200: b.cmd('M'); sys.exit(f'基板が進みません {d}')
            while f != d['frames']: S.append(d['last']); f += 1     # 1コマ=640 > 62 なので必ず1つずつ
        k = min(len(S), len(g)); bad = int((np.array(S[:k]) != g[:k]).sum()); show(b.st()); b.cmd('M'); print(f'{time.time()-t:.0f}秒 フレーム {k}/{len(g)} 点の不一致 {bad} ->', '合格' if bad == 0 and k == len(g) and k else '不合格'); sys.exit(bad > 0 or k != len(g))
if __name__ == '__main__': main()
