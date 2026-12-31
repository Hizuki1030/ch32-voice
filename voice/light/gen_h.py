"""「ライトをつけて/消して」の合成。gen.py plan | run [件数]。meta.jsonl に追記(再開可)。声の学習/検証/テスト分けは前回(or/meta.jsonl)と同じ。累計がCAPドルで停止"""
import sys, os, json, random, threading, time, collections; sys.path.insert(0, (os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice/or')); from orlib import *; from concurrent.futures import ThreadPoolExecutor
BASE, CAP = usage(), 3.8      # 今回ぶんの料金がCAPドルを超えたら止まる
R = random.Random(20261231); O = [json.loads(l) for l in open((os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/voice/or/meta.jsonl'))]
ON = ['ライトをつけて', 'ライトをつけて。', 'ライトをつけて！', 'ライトをつけて', 'ライトつけて', 'ライトつけて。', 'ねえ、ライトをつけて。']
OFF = ['ライトを消して', 'ライトを消して。', 'ライトを消して！', 'ライトを消して', 'ライト消して', 'ライト消して。', 'ねえ、ライトを消して。']
NEAR = ['マイクをつけて', 'ライスをつけて', 'ラジオをつけて', 'テレビをつけて', 'エアコンをつけて', '名前をつけて', 'タイトルをつけて', '味をつけて', '音楽をつけて', 'パソコンをつけて', '暖房をつけて', 'サイトをつけて', 'ラジオを消して', 'テレビを消して', 'エアコンを消して', 'マイクを消して', 'サイトを消して', 'データを消して', '音を消して', 'パソコンを消して', '暖房を消して', 'メールを消して', 'フライトを決めて', 'ライトを見て', 'ライトを貸して', 'ライトを探して', 'ライトを決めて', 'ライトを持って', 'ライトを買って', 'ライトを']
GS = ['', '[whispering] ', '[shouting] ', '[sleepy] ', '[excited] ', '[fast] ', '[slow] ', '[mumbling] ', '[tired] ', '[angry] ']; DS = ['', '(whispering) ', '(shouting) ', '(sad) ', '(excited) ', '(in a hurry tone) ', '(soft tone) ']
V = {}
for m in O: V.setdefault((m['split'], m['prov'], m['model'], m['voice'], m['spk']), 0); V[(m['split'], m['prov'], m['model'], m['voice'], m['spk'])] += m['pos']
NV = collections.Counter(k[1] for k in V); JA = {k for k, n in V.items() if k[1] == 'inworld' and n > 8}; J = []
def num(k):                                            # 1つの声あたりの (つけて, 消して, 似た言葉)
    p = k[1]
    if p == 'inworld': return (12, 12, 14) if k in JA else (3, 3, 3)
    return dict(seed=(3, 3, 3), qwen=(3, 3, 3), gemini=(12, 12, 13), voxtral=(3, 3, 3), kokoro=(12, 12, 14), drama=(70, 70, 60), fish=(50, 50, 50), eleven=(4, 4, 5), deepgram=(9, 9, 10), grok=(6, 6, 8), assembly=(2, 2, 3), step=(5, 5, 6))[p]
for k in sorted(V, key=str):
    sp, prov, model, voice, spk = k; st = GS if prov == 'gemini' else DS if prov == 'drama' else ['']; speed = prov in ('inworld', 'seed', 'kokoro', 'step')
    for c, (n, L) in enumerate(zip([0, 0, (round(num(k)[2] * 1.7) if sp == 'train' else 0)], (ON, OFF, NEAR))):
        T = [L[(i + R.randrange(len(L))) % len(L)] for i in range(n)] if c < 2 else [R.choice(L) for _ in range(n)]
        for i, t in enumerate(T): J.append(dict(split=sp, prov=prov, model=model, voice=voice, spk=spk, style=st[(i + R.randrange(2)) % len(st)].strip(), text=t, cls=(1, 2, 0)[c], speed=round(R.uniform(.8, 1.35), 2) if speed and i else 1., f=f'{spk.replace(":", "_").replace("/", "_")[:60]}_{model.split("/")[-1][:12]}_h{i}{sp[:2]}.wav'.replace(' ', '')))
assert len({j['f'] for j in J}) == len(J), 'ファイル名の重複'
if sys.argv[1] == 'plan': print(len(J), collections.Counter((j['split'], j['cls']) for j in J)); print(NV, 'JA', len(JA)); sys.exit()
P = 'meta.jsonl'; have = {json.loads(l)['f'] for l in open(P)} if os.path.exists(P) else set(); J = [j for j in J if j['f'] not in have]; R.shuffle(J); J.sort(key=lambda j: j['split'] == 'train')
if len(sys.argv) > 2: J = J[:int(sys.argv[2])]
out = open(P, 'a'); lk = threading.Lock(); n = [0]; stop = [False]; err = collections.Counter(); bad = collections.Counter(); ng = set(); t0 = time.time()
def run(j):
    if stop[0] or (j['prov'], j['voice']) in ng or bad[j['prov']] > 300: return
    kw = {'speed': j['speed']} if j['speed'] != 1 else {}
    for a in range(8):
        if stop[0]: return
        try:
            d, _ = tts(j['model'], j['voice'], (j['style'] + ' ' + j['text']).strip(), 'wav/' + j['f'], **kw)
            with lk: out.write(json.dumps(dict(j, dur=round(d, 3)), ensure_ascii=False) + '\n'); out.flush(); n[0] += 1
            return
        except Exception as e:
            s = str(e)
            if s[:3] == '402' and a < 7: time.sleep(6 + 2 * a); continue
            if a >= 2 or s[:3] in ('400', '402', '404'):
                with lk:
                    err[(j['prov'], s[:90])] += 1; bad[j['prov']] += 1
                    if s[:3] == '404': ng.add((j['prov'], j['voice']))
                return
            time.sleep(3 * (a + 1) if s[:3] == '429' else 1)
def watch():
    while not stop[0]:
        time.sleep(12)
        try: c = usage() - BASE
        except Exception: continue
        print(f'{time.time()-t0:.0f}s {n[0]}/{len(J)} ${c:.3f} 失敗{sum(err.values())}', flush=True)
        if c > CAP: stop[0] = True; print('上限で停止', flush=True)
threading.Thread(target=watch, daemon=True).start()
with ThreadPoolExecutor(20) as ex, ThreadPoolExecutor(3) as eg:
    q = [(eg if j['prov'] == 'gemini' else ex).submit(run, j) for j in J]; [f.result() for f in q]
print('終了', n[0], len(J)); [print(v, k) for k, v in err.most_common(12)]
