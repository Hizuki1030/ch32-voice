"""話し声のない音(無音、静かな雑音、環境音)での反応と、起動直後の反応。quiet.py モデル しきい値1 しきい値2 連続回数"""
import sys,os; H=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; sys.path[:0]=[H+'export',H+'light/pc',H+'voice/or',H+'voice']; import lmodel; from lmodel import *; from scene import *
name,t1,t2,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); a,L=lmodel.load(name); setthr(L,(t1,t2)); r=np.random.default_rng(5); f=FR[a['front']](); os.chdir(H+'voice'); N_=16000*60; S={}
S['無音']=np.zeros(N_); 
for lv in (.0005,.002,.01):
    for k,nm in enumerate(('白','桃','茶')): S[f'{nm}色雑音{lv}']=color(N_,r,k)*lv
for i in range(4): S[f'環境音{i}']=ambient(N_,r,'val',i)*.02
S['10bitのADC']=np.round(color(N_,r,1)*.0008*512)/512
for k,x in S.items():
    x=(np.clip(x,-1,1)*32767).round().astype(np.int16); s=net(feats(f(torch.tensor(np.r_[np.zeros(640,np.int16),x])[None])[0].cpu().numpy().astype(int),a),L); D=lmodel.judge(s,n); print(f'{k:14s} 起動2.5秒以内 {[(i,c) for i,c in D if i<63]} それ以降 {len([1 for i,_ in D if i>=63])}回/分  点の平均 {s[50:].mean(0).round().astype(int)} 最大 {s[50:].max(0)}')
