"""検証の声の1発話ごとに反応を調べ、間違えた言葉を数える。words.py モデル しきい値1 しきい値2 連続回数"""
import sys,os,json,collections; H=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sys.path[:0]=[H+'export',H+'light/pc',H+'voice/or',H+'voice']; import lmodel; from lmodel import *; from scene import *
name,t1,t2,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); a,L=lmodel.load(name); setthr(L,(t1,t2)); os.chdir(H+'voice'); r=np.random.default_rng(3); f=FR[a['front']](); C=collections.Counter(); T=collections.Counter(); W=collections.defaultdict(lambda:[0,0,0]); B=rirs('val')
A=[m for m in json.load(open('light/items.json')) if m['split']=='val' and (m['new'] or r.random()<.7)]; X=[]
for m in A:
    from feat import load as wl
    x=resample(*wl(m['path'])); x=x/(np.abs(x).max()+1e-6); x=conv(np.r_[x,np.zeros(SR//2,np.float32)],B[r.integers(len(B))][0]); y=np.zeros(16000*5,np.float32); x=x[:16000*4]; y[-len(x)-3000:-3000]=x*.3; X.append((y+color(len(y),r,1)*.0008)*32767)
X=np.array(X).round().astype(np.int16)
for i in range(0,len(X),64):
    G=f(torch.tensor(X[i:i+64])).cpu().numpy().astype(int)
    for m,g in zip(A[i:i+64],G):
        D={k for _,k in lmodel.judge(net(feats(g,a),L),n)}; w=W[m['text'].rstrip('。！')]; w[0]+=1; w[1]+=1 in D; w[2]+=2 in D
print('言葉: 数, つけて反応, 消して反応'); [print(' ',k,v) for k,v in sorted(W.items(),key=lambda q:-max(q[1][1:])/q[1][0]) if v[1]+v[2]]
