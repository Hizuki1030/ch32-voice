"""VOICEVOXで学習用音声を合成。wav/<話者>_<style>_<番号>.wav と meta.jsonl(文・こんにちはの終了時刻)"""
import json, random, sys, urllib.request as u, urllib.parse as p, pathlib, threading
from concurrent.futures import ThreadPoolExecutor
B = 'http://localhost:50021'; W = pathlib.Path('wav'); R = random.Random(0)
WORDS = ['こんばんは','こんにゃく','こんにち','こんど','こんなに','にちようび','こちらは','おはよう','ありがとう','さようなら','おやすみ','すみません','もしもし','はい','いいえ','こんぶ','今日は','こんにちまで','昆虫','ただいま','こにし','金曜日は','何時は','電気','ちょっと待って','本日は','一日は','ほんに血は']
SENT = ['今日はとても天気がいいですね。','明日の会議は何時からですか。','電気を消してください。','昨日の晩ご飯はカレーでした。','この道をまっすぐ行くと駅があります。','日曜日はどこに行きましたか。','新しいパソコンを買おうと思っています。','コンビニに寄ってから帰ります。','今度の日曜日に映画を見に行こう。','音楽を流して、音量を少し下げて。','二時半に起こしてください。','本当にちょっとだけ手伝ってくれる？','今日中に終わらせないと間に合わない。','混んでいる電車は苦手です。','猫がソファの上で寝ています。','困難に打ち勝つ力が欲しい。','今夜は冷えるので暖かくしてね。','この本に地図は載っていますか。','タイマーを三分にセットして。','根気に自信はありますが、体力はありません。']
def post(path, body=None): return u.urlopen(u.Request(B + path, json.dumps(body).encode() if body is not None else b'', {'Content-Type': 'application/json'}, method='POST'), timeout=60).read()
import sys; sys.argv = ['x']
from data import SPLIT                              # 学習話者だけ追加する
R = random.Random(99); jobs = []
NEAR = ['ほんに血は','何時は','金曜日は','昆虫','こんにちまで','こんにゃく','一日は','本日は','こんばんは','こんなに','こにし','こんにち','こちらは','半日は','混沌','根気','三日は','こんにちわら','店員さんは','みんなに血は']
SENT += ['その道をまっすぐ進んでください。','地図はこの本に載っています。','何時に家を出ますか。','洗濯物を取り込んでおいて。','三日後に連絡します。','今年は雪が多いらしいよ。','こんなに混んでいるとは思わなかった。','昆虫図鑑を買ってもらった。','忘れ物はありませんか。','すみません、少しお時間いいですか。']
for s in json.load(u.urlopen(B + '/speakers')):
    if SPLIT.get(s['name']) != 'train': continue
    for x in s['styles']:
        t = [('こんにちは', 1)] * 5 + [(w, 0) for w in R.sample(NEAR, 5)] + [(w, 0) for w in R.sample(SENT, 2)] + [('こんにちは、' + R.choice(SENT), 1)]
        for i, (txt, pos) in enumerate(t):
            jobs.append(dict(spk=s['name'], sid=x['id'], text=txt, pos=pos, f=f"{x['id']}_e{i}.wav", speed=round(R.uniform(.8, 1.4), 2), pitch=round(R.uniform(-.1, .1), 3), into=round(R.uniform(.4, 1.7), 2)))
R.shuffle(jobs); lock = threading.Lock(); out = open('meta.jsonl', 'a'); n = [0]
def run(j):
    q = json.loads(post(f"/audio_query?speaker={j['sid']}&text=" + p.quote(j['text'])))
    q.update(speedScale=j['speed'], pitchScale=j['pitch'], intonationScale=j['into'], outputSamplingRate=24000, outputStereo=False)
    m = [m for a in q['accent_phrases'] for m in a['moras']][:5]
    j['end'] = (q['prePhonemeLength'] + sum((k['consonant_length'] or 0) + k['vowel_length'] for k in m)) / j['speed'] if j['pos'] else None
    j['start'] = q['prePhonemeLength'] / j['speed']; j['kana'] = q['kana']
    (W / j['f']).write_bytes(post(f"/synthesis?speaker={j['sid']}", q))
    with lock: out.write(json.dumps(j, ensure_ascii=False) + '\n'); out.flush(); n[0] += 1; n[0] % 200 or print(n[0], len(jobs), flush=True)
def safe(j):
    try: run(j)
    except Exception as e: print('fail', j['sid'], j['text'], e, flush=True)
with ThreadPoolExecutor(2) as ex: list(ex.map(safe, jobs))
print('done', n[0], len(jobs))
