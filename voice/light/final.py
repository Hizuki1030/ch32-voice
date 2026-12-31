"""整数モデル(CH32と同じ計算)での採点。final.py <val|test> モデル しきい値1 しきい値2 連続回数 [--det 詳細]"""
import sys,os; H=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sys.path[:0]=[H+'export',H+'light/pc']; import lmodel; from lmodel import *
sp,name,t1,t2,n=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); a,L=load(name); setthr(L,(t1,t2)); z=np.load(f'{H}voice/light/fe_{sp}.npz'); g={}; tot=[]
for k in z.files:
    q=np.load(f'{H}voice/light/ev/{k}.npz'); e,c=q['e'],q['c']; s=net(feats(z[k],a),L); D=[(i*.04+.064,r) for i,r in lmodel.judge(s,n)]; ok=np.zeros(len(e),bool); wr=fa=0
    for t,r in D:
        m=np.flatnonzero((t>e-.3)&(t<e+.8))
        if not len(m): fa+=1
        elif (c[m]==r).any(): ok[m[c[m]==r]]=True
        else: wr+=1
    p=k.split('_'); g.setdefault(p[1]+('静' if p[2]=='quiet' else '小' if p[2]=='far' else '騒'+p[3]),[]).append((ok[c==1].mean(),ok[c==2].mean(),wr/len(e),fa/(len(s)*.04/60)))
R={k:np.mean(v,0) for k,v in g.items()}; [print(f'{k:6s} つけて {v[0]:.3f} 消して {v[1]:.3f} 取り違え {v[2]:.3f} 誤反応/分 {v[3]:.2f}') for k,v in R.items()]; m=np.mean(list(R.values()),0); print(sp,name,f'平均 つけて {m[0]:.3f} 消して {m[1]:.3f} 取り違え {m[2]:.3f} 誤反応/分 {m[3]:.2f}')
