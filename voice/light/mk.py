"""学習・評価の音を作る。mk.py items | train <並列> | eval。目印 y: 0=何もない 1=つけて 2=消して -1=数えない
items.json: 新しい声 + 前回の声の「正例でない」もの(聞き流すべき言葉)。学習/検証/テストの声・部屋・環境音はすべて別"""
import sys,os,json,numpy as np; sys.dont_write_bytecode=True; V=(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice'); sys.path[:0]=[V,V+'/or']; from scene import *; from endpt import span; from concurrent.futures import ProcessPoolExecutor
A_=V+'/light'; TL=136; LS=(TL-1)*HOP+N; i16=lambda x: np.round(x*32768).clip(-32768,32767).astype(np.int16)
def norm(s): return ''.join(c for c in s if c not in '「」。、!！?？ 　~〜ー…・.,')
def said(t):
    t=norm(t); q=any(w in t for w in ('ライト','らいと','ナイト','ライド','らいど')) or 'light' in t.lower(); return 1 if q and t.endswith(('つけて','付けて','点けて','着けて')) else 2 if q and t.endswith(('消して','けして')) else 0
def prep(m):
    x=resample(*load(A_+'/wav/'+m['f'])); return span(x,26) if len(x)>4000 else (0,0)
def items():
    T={j['f']:j['text'] for j in map(json.loads,open(A_+'/asr.jsonl'))}; M=[m for m in map(json.loads,open(A_+'/meta.jsonl'))]; A=[]; st={}
    with ProcessPoolExecutor(6) as ex: S=list(ex.map(prep,M,chunksize=64))
    for m,(s,e) in zip(M,S):
        k=(m['prov'],m['split'],m['cls']); st.setdefault(k,[0,0])
        ok=(m['f'] in T and said(T[m['f']])==m['cls'] and .5<e-s<2.4) if m['cls'] else m['dur']>.15
        st[k][int(ok)]+=1
        if ok: A.append(dict(path='light/wav/'+m['f'],split=m['split'],cls=m['cls'],end=e,prov=m['prov'],spk=m['spk'],text=m['text'],new=1))
    for m in map(json.loads,open(A_+'/vv.jsonl')): A.append(dict(path='light/vv/'+m['f'],split=m['split'],cls=m['cls'],end=m['end'],prov='voicevox',spk=m['spk'],text=m['text'],new=1))
    for m in json.load(open(V+'/or/items.json')): A.append(dict(path=m['path'],split=m['split'],cls=0,end=None,prov=m['prov'],spk=m['spk'],text=m['text'],new=0))
    json.dump(A,open(A_+'/items.json','w'),ensure_ascii=False); import collections
    [print(k,'除外',a,'採用',b) for k,(a,b) in sorted(st.items()) if a>.15*(a+b)]; print(len(A),sorted(collections.Counter((m['split'],m['cls'],m['new']) for m in A).items()))
def snd(m): x=resample(*load(V+'/'+m['path'])); return x/(np.abs(x).max()+1e-6)
G={}
def job(a):
    k,seed=a; r=np.random.default_rng(seed); A,OTH=G['A'],G['O']; n=LS
    if k<0:
        x=ambient(n,r,'train') if r.random()<.8 else color(n,r,r.integers(3)); lev=np.interp(np.arange(n),np.linspace(0,n,6),10**(r.uniform(-8,8,6)/20)); x=mic(x*lev,r); y=np.zeros(TL,np.int8); y[:27]=-1; return i16(pcm(x/np.abs(x).max()*10**(r.uniform(-45,-2)/20))),y
    m=A[k]; x=snd(m); s=1. if r.random()<.3 else r.uniform(.84,1.2); x=resample(x,SR*s) if s!=1 else x; tail=int(r.uniform(.75,1.2)*SR); x=x[:n-tail-SR]; a0=n-tail-len(x); z=np.zeros(n,np.float32); z[a0:a0+len(x)]=x; q=a0
    def other(): return snd(A[OTH[r.integers(len(OTH))]])*10**(r.uniform(-18,8)/20)
    while r.random()<.6:
        q-=int(r.uniform(.1,1.)*SR)
        if q<SR//2: break
        o=other()[-q:]; z[q-len(o):q]=o; q-=len(o)
    if r.random()<.35: g=a0+len(x)+int(r.uniform(.15,.6)*SR); o=other()[:max(0,n-g)]; z[g:g+len(o)]=o
    x0=len(x); x=z
    if r.random()<.75: B=rirs('train'); x=conv(x,B[r.integers(len(B))][0])
    x=mic(x,r) if r.random()<.8 else x; rms=np.sqrt(np.mean(x[a0:a0+x0]**2))+1e-9
    if r.random()<.55: x=x+ambient(n,r,'train')*rms*10**(-r.uniform(3,35)/20)
    x=x+color(n,r,r.integers(3))*rms*10**(-r.uniform(6,45)/20); x=x*10**(r.uniform(-45,0)/20)/np.abs(x).max()
    if r.random()<.06: x=x*3
    if r.random()<.35: st=2.**-r.integers(8,12); x=np.round((x+r.standard_normal(n)*st*r.uniform(.3,1.))/st)*st      # 粗いADC(CH32の10bit)のまね
    t=(np.arange(TL)*HOP+N-a0)/SR; y=np.zeros(TL,np.int8)
    if m['cls']: e=m['end']/s; y[(t>e-.22)&(t<e+.62)]=-1; y[(t>=e+.02)&(t<=e+.30)]=m['cls']
    y[:27]=-1; return i16(pcm(x)),y
def conds(sp): k={'val':4,'test':8}[sp]; return ['quiet','far']+[f's{i}_{q}' for q in (20,10) for i in range(k)]
def stream(a):
    sp,src,cond=a; A=[m for m in json.load(open(A_+'/items.json')) if m['split']==sp and (m['prov']=='voicevox')==(src=='vv')]; h={'quiet':1,'far':2}.get(cond) or 10+int(cond[1:].split('_')[0])*100+int(cond.split('_')[1]); r=np.random.default_rng([9,h,len(A),sp=='test',src=='vv']); B=rirs(sp)
    pk=lambda L,k: [L[i] for i in r.permutation(len(L))[:k]]; S=pk([m for m in A if m['cls']==1],45)+pk([m for m in A if m['cls']==2],45)+pk([m for m in A if not m['cls'] and m['new']],60)+pk([m for m in A if not m['new']],90); S=pk(S,999); xs,e,c,p,rm=[np.zeros(3*SR,np.float32)],[],[],3*SR,[]
    for m in S:
        x=snd(m); x=conv(np.r_[x,np.zeros(SR//3,np.float32)],B[r.integers(len(B))][0]); x=mic(x,r) if r.random()<.5 else x; x=x/np.abs(x).max()*10**(r.uniform(-5,5)/20)
        if m['cls']: e.append(p/SR+m['end']); c.append(m['cls'])
        g=np.zeros(int(r.uniform(.05,1.)*SR),np.float32); xs+=[x,g]; p+=len(x)+len(g); q=np.abs(x); rm.append(np.sqrt(np.mean(x[q>.1*q.max()]**2)))
    x=np.concatenate(xs); rms=np.median(rm)
    if cond in ('quiet','far'): x=x*10**((-10 if cond=='quiet' else -31)/20)+color(len(x),r,1)*10**(-60/20)
    else: i,q=cond[1:].split('_'); x=(x+ambient(len(x),r,sp,int(i))*rms*10**(-int(q)/20))*10**(-12/20)+color(len(x),r,0)*10**(-65/20)
    np.savez(f'{A_}/ev/{"_".join(a)}.npz',x=i16(pcm(x)),e=np.array(e),c=np.array(c)); return a,round(len(x)/SR/60,1),len(e)
if __name__=='__main__':
    if sys.argv[1]=='items': items()
    elif sys.argv[1]=='eval':
        os.makedirs(A_+'/ev',exist_ok=True); [rirs(s) for s in ('val','test')]
        with ProcessPoolExecutor(8) as ex: R=list(ex.map(stream,[(s,c,k) for s in ('val','test') for c in ('or','vv') for k in conds(s)])); print(len(R),R[0],R[-1])
    else:
        A=json.load(open(A_+'/items.json')); ix=[i for i,m in enumerate(A) if m['split']=='train']; G.update(A=A,O=[i for i in ix if not A[i]['cls']]); rirs('train'); envs('train')
        rep=lambda m: (5 if m['prov']=='voicevox' else 4) if m['cls'] else 4 if m['new'] else 1; J=[(i,i*100+c) for i in ix for c in range(rep(A[i]))]+[(-1,(1<<27)+c) for c in range(2500)]; J=[J[i] for i in np.random.default_rng(0).permutation(len(J))]
        HW=('をつけて','を消して','ライトを'); np.save(A_+'/tr_k.npy',np.array([0 if k<0 else 1 if A[k]['cls'] else 2 if A[k]['new'] and any(w in A[k]['text'] for w in HW) else 0 for k,_ in J])); X=np.lib.format.open_memmap(A_+'/tr.npy','w+',np.int16,(len(J),LS)); Y=np.zeros((len(J),TL),np.int8); print(len(J),X.nbytes/1e9,'GB',flush=True)
        with ProcessPoolExecutor(int(sys.argv[2])) as ex:
            for i,(x,y) in enumerate(ex.map(job,J,chunksize=16)): X[i],Y[i]=x,y
        X.flush(); np.save(A_+'/tr_y.npy',Y); print('完了',[(Y==v).any(1).sum() for v in (1,2)],flush=True)
