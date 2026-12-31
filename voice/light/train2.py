"""2出力(つけて/消して)の学習。train2.py <名前> --c 24,24,24 --k 1,4,8,8 --d 1,1,1,3 ...  前処理 v55st、4bit重み。CH32の kws.h と同じ計算になる形だけ"""
import sys,os,json,time,glob,numpy as np; A_=os.path.dirname(os.path.abspath(__file__)); V=os.path.dirname(A_); sys.path[:0]=[V+'/arch',V]; ARGV=sys.argv[1:]; from nets import *; from tr import pfeat,pargs
class Net2(DSTCN):
    def __init__(s,ni,a): super().__init__(ni,a); s.o=Conv(int(a.c.split(',')[-1]),2,a.ko,a.do)
    def forward(s,x):
        x=act(s.i(x))
        for d,p in zip(s.dw,s.pw): x=act(p(act(d(x))))
        return s.o(x)
def feats(sp):
    z=np.load(f'{A_}/fe_{sp}.npz'); return {k:z[k] for k in z.files}
def dets(S,b,n):
    """S (2,T)。同じ命令がn回続けて基準超え、かつもう一方より大きい -> (時刻,命令)。1秒は数え直さない"""
    w=np.where(S[0]-b[0]>=S[1]-b[1],0,1); o=[]; last=-9
    on=np.stack([(S[c]>b[c])&(w==c) for c in (0,1)]); h=np.stack([np.lib.stride_tricks.sliding_window_view(on[c],n).all(1) for c in (0,1)])
    for i in np.flatnonzero(h.any(0)):
        t=(i+n-1)*.04+.064
        if t-last>=1: last=t; o.append((t,1 if h[0,i] else 2))
    return o
def judge(S,e,c,b,n):
    ok=np.zeros(len(e),bool); wr=fa=0
    for t,k in dets(S,b,n):
        m=np.flatnonzero((t>e-.3)&(t<e+.8))
        if not len(m): fa+=1
        elif (c[m]==k).any(): ok[m[c[m]==k]]=True
        else: wr+=1
    return ok[c==1].mean(),ok[c==2].mean(),wr,fa
def table(SS,ev,b,n):
    g={}
    for k,S in SS.items():
        p=k.split('_'); r=judge(S,ev[k][0],ev[k][1],b,n); m=S.shape[1]*.04/60; g.setdefault(p[1]+('静' if p[2]=='quiet' else '小' if p[2]=='far' else '騒'+p[3]),[]).append((r[0],r[1],r[2]/len(ev[k][0]),r[3]/m))
    return {k:np.mean(v,0) for k,v in g.items()}
def best(SS,ev):
    R=[]; al=np.concatenate([S for S in SS.values()],1); Q=[np.quantile(al[c],1-np.geomspace(.002,.08,14)) for c in (0,1)]
    for i in range(14):
        for j in range(max(0,i-2),min(14,i+3)):
            for n in (1,2,3): b=(float(Q[0][i]),float(Q[1][j])); m=np.mean(list(table(SS,ev,b,n).values()),0); R.append(((m[0]+m[1])/2-m[2],m[3],b,n))
    at=lambda f: max([r for r in R if r[1]<=f] or [(0,9,(0,0),1)]); return float(np.mean([at(f)[0] for f in (.5,1.,2.)])),at(1.)
def main():
    a=pargs([ARGV[0],'dstcn','v55st']+ARGV[1:]); torch.manual_seed(a.seed); torch.set_num_threads(2); a.fv=2; a.ws=.125; a.dwb=0; a.res=0; a.gate=a.gate or 0
    L=torch.tensor(np.load(A_+'/fe_tr.npy')).to(DEV); Y=torch.tensor(np.load(A_+'/tr_y.npy')).to(DEV); F_=feats('val'); ev={k:(lambda z:(z['e'],z['c']))(np.load(f'{A_}/ev/{k}.npz')) for k in F_}
    Q.wb=a.wb; Q.ws=a.ws; Q.on=False; net=Net2(25,a).to(DEV); fs=2.**(1-a.fb); opt=torch.optim.AdamW(net.parameters(),a.lr,weight_decay=a.wd); X={k:(pfeat(torch.tensor(v.astype(np.float32))[None].to(DEV),a)*fs).transpose(1,2) for k,v in F_.items()}; t0=time.time(); bs=-9
    def sc():
        net.eval()
        with torch.no_grad(): r={k:net(x)[0].cpu().numpy() for k,x in X.items()}
        net.train(); return r
    P=[(Y==c).any(1).nonzero()[:,0] for c in (1,2)]; ne=(~(Y>0).any(1)).nonzero()[:,0]; K=np.load(A_+'/tr_k.npy'); hard=torch.tensor(K==2).to(DEV).nonzero()[:,0]; pick=lambda I,n: I[torch.randint(len(I),(n,),device=DEV)]
    for u in range(a.steps):
        Q.on=u>=a.steps*.35
        for g in opt.param_groups: g['lr']=a.lr*min(1,u/200)*(.5*(1+np.cos(np.pi*u/a.steps))+.01)
        i=torch.cat([pick(P[0],80),pick(P[1],80),pick(ne,120),pick(hard,60)]); x=pfeat(L[i].float(),a,a.jit)*fs; y=Y[i]; o=net(x.transpose(1,2)); tg=torch.stack([(y==1),(y==2)],1).float(); l=F.binary_cross_entropy_with_logits(o,tg,reduction='none'); w=torch.where(tg>0,a.pw,1.)*(y>=0)[:,None]; loss=(l*w).sum()/w.sum()*3+1e-4*o.pow(2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        if u>a.steps*.7 and (u%(a.steps//12)==0 or u==a.steps-1):
            v,r=best(sc(),ev)
            if v>bs: bs=v; br=r; st={k:q.detach().cpu().clone() for k,q in net.state_dict().items()}
    net.load_state_dict(st); hist=sum((int(k)-1)*int(d) for k,d in zip(a.k.split(',')[1:],a.d.split(',')[1:])); C=int(a.c.split(',')[0]); r=dict(name=a.name,c=C,k=a.k,d=a.d,秒=round((1+hist)*.04,2),履歴B=hist*C,重み=cost(net),sec=round(time.time()-t0),val=round(bs,4),基準=br[2],n=br[3],表={k:[round(float(q),3) for q in v] for k,v in table(sc(),ev,br[2],br[3]).items()})
    torch.save(dict(a=vars(a),st=st,r=r),f'{A_}/m/{a.name}.pt'); open(A_+'/r.jsonl','a').write(json.dumps(r,ensure_ascii=False)+'\n'); print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__': os.makedirs(A_+'/m',exist_ok=True); main()
