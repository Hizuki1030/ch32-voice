"""OpenRouterの音声合成。鍵は環境変数 OPENROUTER_API_KEY から読む"""
import json, re, io, wave, os, subprocess, urllib.request as u, urllib.error
KEY = os.environ['OPENROUTER_API_KEY']
H = {'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json'}
def usage(): return json.load(u.urlopen(u.Request('https://openrouter.ai/api/v1/key', headers=H), timeout=20))['data']['usage']
FF = 'ffmpeg'
def tts(model, voice, text, path, fmt='pcm', **kw):
    b = {'model': model, 'input': text, 'response_format': fmt, **kw}
    if voice: b['voice'] = voice
    try:
        with u.urlopen(u.Request('https://openrouter.ai/api/v1/audio/speech', json.dumps(b).encode(), H), timeout=60) as r: ct, d = r.headers.get('Content-Type', ''), r.read()
    except urllib.error.HTTPError as e: raise RuntimeError(f'{e.code} {e.read()[:300].decode(errors="replace")}')
    if fmt == 'pcm' and d[:4] != b'RIFF' and d[:3] != b'ID3':
        m = re.search(r'rate=(\d+)', ct); a = ['-f', 's16le', '-ar', m.group(1) if m else '24000', '-ac', (re.search(r'channels=(\d+)', ct) or [0, '1'])[1]]
    else: a = []
    p = subprocess.run([FF, '-v', 'error', '-y', *a, '-i', 'pipe:0', '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le', path], input=d, capture_output=True)
    if p.returncode: raise RuntimeError('ffmpeg ' + p.stderr[:200].decode() + ct)
    w = wave.open(path); return w.getnframes() / w.getframerate(), ct
