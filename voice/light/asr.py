"""正例の読みをWhisperで確認 -> asr.jsonl(再開可)。合成した音だけを送る。今回ぶん$1で停止"""
import sys,os,json,threading,time; sys.path.insert(0,(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice/or')); from asr_or import stt; from orlib import usage; from concurrent.futures import ThreadPoolExecutor
BASE=usage(); done={json.loads(l)['f'] for l in open('asr.jsonl')} if os.path.exists('asr.jsonl') else set(); L=[j for j in map(json.loads,open('meta.jsonl')) if j['cls'] and j['f'] not in done]; L.sort(key=lambda j:j['split']=='train'); o=open('asr.jsonl','a'); lk=threading.Lock(); stop=[0]; E=[]; n=[0]; t0=time.time()
def go(j):
    if stop[0]: return
    for a in range(4):
        try:
            t=stt('wav/'+j['f'])
            with lk: o.write(json.dumps(dict(f=j['f'],text=t.get('text','')),ensure_ascii=False)+'\n'); o.flush(); n[0]+=1
            return
        except Exception as e: s=str(e)[:120]; time.sleep(3*a+2)
    E.append(s)
def watch():
    while 1:
        time.sleep(12); c=usage()-BASE; print(f'{time.time()-t0:.0f}s ${c:.3f}',n[0],len(L),len(E),flush=True)
        if c>1: stop[0]=1
threading.Thread(target=watch,daemon=True).start()
with ThreadPoolExecutor(20) as ex: list(ex.map(go,L))
print('終了',n[0],len(L),E[:3])
