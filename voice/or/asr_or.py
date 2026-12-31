"""正例の読みをOpenRouterのWhisperで確認 -> asr_or.jsonl。合成した音だけを送る"""
from orlib import *; import base64, sys, threading, time; from concurrent.futures import ThreadPoolExecutor; import numpy as np
MODEL = 'openai/whisper-large-v3-turbo'
def wavb(p):
    w = wave.open(p); sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32); x = np.r_[np.zeros(sr // 4), x / (np.abs(x).max() + 1) * 16000, np.zeros(sr // 3)].astype(np.int16)
    b = io.BytesIO(); o = wave.open(b, 'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr); o.writeframes(x.tobytes()); o.close(); return b.getvalue()
def stt(p, model=MODEL):
    b = json.dumps({'model': model, 'input_audio': {'data': base64.b64encode(wavb(p)).decode(), 'format': 'wav'}, 'language': 'ja', 'temperature': 0}).encode()
    try: return json.load(u.urlopen(u.Request('https://openrouter.ai/api/v1/audio/transcriptions', b, H), timeout=60))
    except urllib.error.HTTPError as e: raise RuntimeError(f'{e.code} {e.read()[:300].decode(errors="replace")}')
if __name__ == '__main__':
    if len(sys.argv) > 1: [print(stt(p)) for p in sys.argv[1:]]; sys.exit()
    L = [j for j in map(json.loads, open('meta.jsonl')) if j['pos'] or j['near']]
    try: done = {json.loads(l)['f'] for l in open('asr_or.jsonl')}
    except FileNotFoundError: done = set()
    L = [j for j in L if j['f'] not in done]; L.sort(key=lambda j: -j['pos']); o = open('asr_or.jsonl', 'a'); lk = threading.Lock(); stop = [0]; E = []
    def go(j):
        if stop[0]: return
        for a in range(4):
            try:
                t = stt('wav/' + j['f'])
                with lk: o.write(json.dumps(dict(f=j['f'], text=t.get('text', '')), ensure_ascii=False) + '\n'); o.flush()
                return
            except Exception as e: s = str(e)[:120]; time.sleep(4 * a + 2)
        E.append(s)
    def watch():
        while 1:
            time.sleep(15); c = usage() - BASE; print(f'累計${c:.3f}', sum(1 for _ in open('asr_or.jsonl')), len(E), flush=True)
            if c > 2.7: stop[0] = 1
    BASE = usage(); threading.Thread(target=watch, daemon=True).start()
    with ThreadPoolExecutor(20) as ex: list(ex.map(go, L))
    print('終了', len(L), len(E), E[:3])
