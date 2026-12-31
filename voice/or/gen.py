"""本番の合成。meta.jsonl に1行ずつ追記(途中から再開できる)。累計が上限を超えたら止まる"""
from orlib import *; import random, threading, time, sys, pathlib; from concurrent.futures import ThreadPoolExecutor
BASE, CAP = usage(), 2.45      # 今回ぶんの料金がCAPドルを超えたら止まる
V = {m['id']: m.get('supported_voices') or [] for m in json.load(u.urlopen('https://openrouter.ai/api/v1/models?output_modalities=speech'))['data']}
R = random.Random(20261230)
POS = ['こんにちは', 'こんにちは。', 'こんにちは！', 'こんにちは？', 'こんにちはー', 'こんにちは〜。', 'こんにちは…']
NEAR = ['こんばんは','こんにゃく','こんにち','こんなに','にちようび','こちらは','おはよう','ありがとう','さようなら','すみません','もしもし','今日は','昆虫','ただいま','こにし','金曜日は','何時は','本日は','一日は','半日は','三日は','混沌','根気','こんど','コンビニは','今月は','今年は','国際は','婚約は','困難は','二、三日は','どんな日は','こんな日は','公認は','根気よく','ちは','にちは','こん','日は','こんちくしょう','店員さんは','お元気ですか','はい','いいえ','ちょっと待って']
SENT = ['今日はとても天気がいいですね。','明日の会議は何時からですか。','電気を消してください。','この道をまっすぐ行くと駅があります。','コンビニに寄ってから帰ります。','今度の日曜日に映画を見に行こう。','音楽の音量を少し下げて。','混んでいる電車は苦手です。','今夜は冷えるので暖かくしてね。','タイマーを三分にセットして。','今月は本を二冊読みました。','こんな日は家でのんびりしたい。','近所の公園に猫がいた。','Hello, how are you today?','Could you turn off the light, please?','你好，今天天气很好。','안녕하세요, 반갑습니다.','Bonjour, comment allez-vous ?','The kitchen is on the second floor.','それは根本的に違うと思う。','ニンニクとこんにゃくを買ってきて。','何日に行けばいいですか。','そんなにたくさんは食べられないよ。','全員に地図は渡しましたか。']
GS = ['', '[whispering] ', '[shouting] ', '[sleepy] ', '[excited] ', '[sad] ', '[fast] ', '[slow] ', '[mumbling] ', '[laughing] ', '[angry] ', '[tired] ']
DS = ['', '(whispering) ', '(shouting) ', '(sad) ', '(excited) ', '(angry) ', '(in a hurry tone) ', '(soft tone) ', '(laughing) ']
J = []
def add(split, prov, model, v, npos, nnear, nsent, styles=('',), speed=True, spk=None):
    for k, (n, L, pos) in enumerate(((npos, POS, 1), (nnear, NEAR, 0), (nsent, SENT, 0))):
        T = [R.choice(L) for _ in range(n)] if pos else R.sample(L, n)
        for i, t in enumerate(T): J.append(dict(split=split, prov=prov, model=model, voice=v, spk=spk or f'{prov}:{v}', style=styles[i % len(styles)].strip(), text=t, pos=pos, near=int(k == 1), speed=round(R.uniform(.8, 1.35), 2) if speed and i else 1., f=f'{prov}_{(v or "x").split(":")[0]}_{k}{i}{split[:2]}.wav'))
def many(prov, model, vs, *a, frac=.12, **k):
    vs = list(vs); R.shuffle(vs)
    for i, v in enumerate(vs): add('val' if i < round(frac * len(vs)) else 'train', prov, model, v, *a, **k)
JA = ['Aoi', 'Asuka', 'Haruto', 'Hina', 'Kenji', 'Ren', 'Satoshi', 'Yui']; I = 'inworld/inworld-tts-2-flash'
many('inworld', I, [v for v in V[I] if v not in JA], 3, 2, 1)
for i, v in enumerate(JA): add('val' if i < 2 else 'train', 'inworld', I, v, 16, 12, 6)
many('seed', 'bytedance-seed/seed-tts-3-0', V['bytedance-seed/seed-tts-3-0'], 3, 2, 1)
many('qwen', 'qwen/qwen-audio-3.1-tts-flash', V['qwen/qwen-audio-3.1-tts-flash'], 4, 3, 1, speed=False)
many('gemini', 'google/gemini-3.8-flash-lite-tts', V['google/gemini-3.8-flash-lite-tts'], 14, 9, 5, frac=.15, styles=GS, speed=False)
many('voxtral', 'mistralai/voxtral-mini-tts-3-1', V['mistralai/voxtral-mini-tts-3-1'], 3, 2, 1, speed=False)
many('kokoro', 'hexgrad/kokoro-82m', [v for v in V['hexgrad/kokoro-82m'] if v[0] == 'j'], 12, 10, 5, frac=.2)
add('train', 'drama', 'fish-audio/drama-3', None, 90, 40, 20, styles=DS, speed=False); add('train', 'fish', 'fish-audio/s3-pro:free', None, 60, 40, 20, speed=False)
# テスト専用(学習・検証に使わない提供元)
for v in V['elevenlabs/eleven-flash-v2.5']: add('test', 'eleven', 'elevenlabs/eleven-flash-v2.5', v, 5, 5, 3, speed=False)
for m in ('deepgram/flux-tts', 'deepgram/aura-2'):
    for v in V[m]:
        if v.endswith('-ja'): add('test', 'deepgram', m, v, 12, 10, 5, speed=False)
for v in V['x-ai/grok-voice-tts-1.0']: add('test', 'grok', 'x-ai/grok-voice-tts-1.0', v, 8, 8, 4, speed=False)
for v in V['assemblyai/assemblyai-tts-1-1']: add('test', 'assembly', 'assemblyai/assemblyai-tts-1-1', v, 3, 3, 1, speed=False)
for v in V['stepfun/stepaudio-3-tts']: add('test', 'step', 'stepfun/stepaudio-3-tts', v, 6, 6, 3)
if __name__ == '__main__':
    import collections; C = collections.Counter(); [C.update({(j['prov'], j['split'], j['pos']): 1}) for j in J]; ch = collections.Counter(); [ch.update({j['prov']: len(j['style'] + j['text'])}) for j in J]; print(len(J), dict(ch))
    if len(sys.argv) > 1 and sys.argv[1] == 'plan': print(C); sys.exit()
    P = pathlib.Path('meta.jsonl'); have = {json.loads(l)['f'] for l in open(P)} if P.exists() else set(); J = [j for j in J if j['f'] not in have]; R.shuffle(J); J.sort(key=lambda j: j['split'] != 'test')
    if len(sys.argv) > 1: J = J[:int(sys.argv[1])]
    ng = set(); out = open(P, 'a'); lk = threading.Lock(); n = [0, 0]; stop = [False]; err = collections.Counter(); bad = collections.Counter(); t0 = time.time()
    def run(j):
        if stop[0] or bad[j['prov']] > 900 or (j['prov'], j['voice']) in ng: return
        kw = {'speed': j['speed']} if j['speed'] != 1 else {}
        for a in range(3):
            try:
                d, _ = tts(j['model'], j['voice'], (j['style'] + ' ' + j['text']).strip(), 'wav/' + j['f'], **kw)
                with lk: out.write(json.dumps(dict(j, dur=round(d, 3)), ensure_ascii=False) + '\n'); out.flush(); n[0] += 1
                return
            except Exception as e:
                s = str(e)
                if s[:3] == '402': time.sleep(10); continue
                if a == 2 or s[:3] in ('400', '404'):
                    with lk: ng.add((j['prov'], j['voice'])); err[(j['prov'], s[:90])] += 1; bad[j['prov']] += 1
                    return
                time.sleep(3 * (a + 1) if s[:3] == '429' else 1)
    def watch():
        while not stop[0]:
            time.sleep(15)
            try: c = usage() - BASE
            except Exception: continue
            print(f'{time.time()-t0:.0f}s {n[0]}/{len(J)} 累計${c:.3f} 失敗{sum(err.values())}', flush=True)
            if c > CAP: stop[0] = True; print('上限で停止')
    threading.Thread(target=watch, daemon=True).start()
    with ThreadPoolExecutor(14) as ex: list(ex.map(run, J))
    print('終了', n[0], len(J)); [print(v, k) for k, v in err.most_common(15)]
