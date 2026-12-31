"""VOICEVOX(PC内、無料)でライト命令を合成 -> vv/ と vv.jsonl。話者の分けは従来の SPLIT。end/start は音素の長さから正確に出る"""
import json,random,os,sys,threading,time,urllib.request as u,urllib.parse as p; from concurrent.futures import ThreadPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); V=(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice'); sys.path.insert(0,V); os.chdir(V); from data import SPLIT; os.chdir(HERE); os.makedirs('vv',exist_ok=True); src=open('gen.py').read().split('\n'); exec('\n'.join(l for l in src if l.startswith(('NEAR =',))))
B='http://localhost:50021'; R=random.Random(5); ON=['ライトをつけて']*3+['ライトつけて']; OFF=['ライトを消して']*3+['ライト消して']; J=[]
def post(q,b=None): return u.urlopen(u.Request(B+q,json.dumps(b).encode() if b is not None else b'',{'Content-Type':'application/json'},method='POST'),timeout=60).read()
for s in json.load(u.urlopen(B+'/speakers')):
    if s['name'] not in SPLIT: continue
    for x in s['styles']:
        for c,L,k in ((1,ON,3),(2,OFF,3),(0,NEAR,3)):
            for i,t in enumerate(R.sample(L,k)): J.append(dict(spk=s['name'],split=SPLIT[s['name']],sid=x['id'],text=t,cls=c,f=f"{x['id']}_{c}{i}.wav",speed=round(R.uniform(.8,1.4),2),pitch=round(R.uniform(-.1,.1),3),into=round(R.uniform(.4,1.7),2),prov='voicevox'))
have={json.loads(l)['f'] for l in open('vv.jsonl')} if os.path.exists('vv.jsonl') else set(); J=[j for j in J if j['f'] not in have]; R.shuffle(J); out=open('vv.jsonl','a'); lk=threading.Lock(); n=[0,0]
def run(j):
    time.sleep(.6)
    try:
        q=json.loads(post(f"/audio_query?speaker={j['sid']}&text="+p.quote(j['text']))); q.update(speedScale=j['speed'],pitchScale=j['pitch'],intonationScale=j['into'],outputSamplingRate=24000,outputStereo=False)
        M=[m for a in q['accent_phrases'] for m in a['moras']]; j['start']=q['prePhonemeLength']/j['speed']; j['end']=j['start']+sum((k['consonant_length'] or 0)+k['vowel_length'] for k in M)/j['speed']; j['kana']=q['kana']; open('vv/'+j['f'],'wb').write(post(f"/synthesis?speaker={j['sid']}",q))
        with lk: out.write(json.dumps(j,ensure_ascii=False)+'\n'); out.flush(); n[0]+=1; n[0]%300 or print(n[0],len(J),flush=True)
    except Exception as e: n[1]+=1; n[1]<5 and print('失敗',j['text'],e,flush=True)
with ThreadPoolExecutor(1) as ex: list(ex.map(run,J))
print('終了',n,len(J))
