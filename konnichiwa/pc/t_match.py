"""C版(kws.h)とPython(gold)の点を、検証用の音で比べる。t_match.py [秒]"""
import sys, os, subprocess, numpy as np; H = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sec = float(sys.argv[1]) if len(sys.argv) > 1 else 30; sys.path[:0] = [H + 'export']; sys.dont_write_bytecode = True; from export import *
a, L = load('r_c27k8_L1'); setthr(L, 3.08203125); T = B = 0; R = np.random.default_rng(1)
S = [(k, np.load(H + f'voice/arch/audio4_eval/{k}.npz')['x'][:int(sec * 16000)]) for k in ('val_or_quiet', 'val_or_far', 'val_vv_s1_10', 'val_or_s3_20') if os.path.exists(H + f'voice/arch/audio4_eval/{k}.npz')]; S += [(f'testdata/b{i}.s16', np.fromfile(H + f'testdata/b{i}.s16', '<i2')) for i in range(4)]; S += [('最大振幅の雑音', R.choice([-32768, 32767], 160000).astype(np.int16)), ('白色雑音', R.integers(-32768, 32768, 160000).astype(np.int16)), ('無音', np.zeros(32000, np.int16))]
for k, x in S:
    g, _ = gold(x, a, L); c = np.frombuffer(subprocess.run([H + 'konnichiwa/pc/' + os.environ.get('BIN', 'run')], input=x.tobytes(), stdout=subprocess.PIPE, check=True).stdout, np.int32); m = min(len(g), len(c)); bad = int((g[:m] != c[:m]).sum()); T += m; B += bad; print(k, 'フレーム', len(g), len(c), '不一致', bad, '点>0', int((g > 0).sum()))
print('合計', T, '不一致', B); sys.exit(B > 0)
