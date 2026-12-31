"""C版とPythonの点と判定を比べる。t_match.py モデル しきい値1 しきい値2 連続回数 [秒]"""
import sys,os,subprocess; H=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sys.path[:0]=[H+'export',H+'light/pc']; from lmodel import *
name,t1,t2,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); sec=float(sys.argv[5]) if len(sys.argv)>5 else 30; a,L=load(name); setthr(L,(t1,t2)); R=np.random.default_rng(1); D=H+'voice/arch/audio4_eval/'; E=H+'voice/light/ev/'; T=B=0
S=[(k,np.load((E if os.path.exists(E+k+'.npz') else D)+k+'.npz')['x'][:int(sec*16000)]) for k in ('val_or_quiet','val_or_far','val_vv_s1_10','val_or_s3_20') if os.path.exists(E+k+'.npz') or os.path.exists(D+k+'.npz')]+[(f'testdata/b{i}.s16',np.fromfile(H+f'testdata/b{i}.s16','<i2')) for i in range(4)]+[('最大振幅の雑音',R.choice([-32768,32767],160000).astype(np.int16)),('無音',np.zeros(32000,np.int16))]
for k,x in S:
    g,_=gold(x,a,L); run=lambda *q: subprocess.run([H+'light/pc/run',*q],input=x.tobytes(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True).stdout; c=np.frombuffer(run(),np.int32).reshape(-1,2); m=min(len(g),len(c)); bad=int((g[:m]!=c[:m]).any(1).sum()); jc=[tuple(map(int,l.split())) for l in run('j').decode().splitlines()]; jb=jc!=judge(g[:m],n); T+=m; B+=bad+jb; print(k,'フレーム',len(g),len(c),'点の不一致',bad,'判定の不一致',int(jb),'検出',len(jc))
print('合計',T,'不一致',B); sys.exit(B>0)
