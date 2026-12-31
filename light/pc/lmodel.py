"""voice/light のモデルを整数で読む。gold(x) -> 点 (コマ,2)"""
from export import *
import export
def load(name):
    z=torch.load(H+f'voice/light/m/{name}.pt',map_location='cpu',weights_only=False); a,s=z['a'],z['st']; assert a['wb']==4 and a['ko']==1 and a['ws']==.125 and a['fv']==2; L=[]
    for k in ['i']+[f'{q}.{i}' for i in range(3) for q in ('dw','pw')]+['o']:
        W=np.round(s[k+'.w'].numpy().astype(float).clip(-.875,.875)*8).astype(int); b=np.round(s[k+'.b'].numpy().astype(float).clip(-4,3.9)*32).astype(int); L.append(dict(k=k,w=W,b=b)); assert abs(W).max()<=7
    L[0]['d']=[int(v) for v in a['d'].split(',')][1:]; return a,L
def net(q,L):
    act=lambda v: np.clip(v>>3,0,255); x=act(q@L[0]['w'][:,:,0].T+16*L[0]['b'])
    for i,d in enumerate(L[0]['d']):
        D,P=L[1+2*i],L[2+2*i]; K=D['w'].shape[2]; v=np.zeros_like(x); z=(K-1)*d; pad=np.concatenate([np.zeros((z,x.shape[1]),int),x])
        for k in range(K): v+=D['w'][:,0,K-1-k]*pad[z-k*d:len(pad)-k*d]
        x=act(act(v)@P['w'][:,:,0].T+16*P['b'])
    return x@L[7]['w'][:,:,0].T+16*L[7]['b']
def setthr(L,t):
    for c in (0,1): L[7]['b'][c]-=int(round(t[c]*32)); assert -128<=L[7]['b'][c]<128
def gold(x,a,L):
    f=FR[a['front']](); y=np.concatenate([np.zeros(640,np.int16),x]); g=[f(torch.tensor(y)[None])[0].cpu().numpy().astype(int) for _ in (0,1)]; assert (g[0]==g[1]).all(); q=feats(g[0],a); s=net(q,L); assert (s==net(q,L)).all(); return s,q
def judge(s,n):
    h=[0,0]; hold=0; o=[]
    for i,v in enumerate(s):
        w=int(v[1]>v[0]); hold-=hold>0; r=0
        if i<50: continue
        for c in (0,1):
            h[c]=min(h[c]+1,n) if v[c]>0 and w==c else 0
            if h[c]>=n and not hold: r=c+1
        if r: hold=25; o.append((i,r))
    return o
