"""環境音。seed-audioに文章で頼む。env/<split>_<n>.wav"""
from orlib import *; from concurrent.futures import ThreadPoolExecutor; import os
S={'train':['賑やかなカフェ。食器の音と遠くの大勢の話し声','雨の日の車通りの多い道路','エアコンの動作音がする静かな部屋','台所で換気扇が回り、水を流して皿を洗う音','掃除機をかけている部屋','隣の部屋のテレビからニュース番組が聞こえる','ポップスの音楽が流れている店内','駅のホーム。電車が到着する音','走行中の車の中','キーボードを打つ音がするオフィス','公園で遊ぶ子どもたちの声と鳥の声','扇風機が近くで回っている','ピアノの曲が部屋で流れている','洗濯機が回っている音','工事現場の機械の音','強い風の吹く屋外','レストランの厨房','パソコンのファンの音','ロック音楽が流れる部屋','足音とドアの開け閉めがする廊下','猫の鳴き声と物音がする居間','スーパーの店内放送とレジの音'],
'val':['ラジオの音楽番組が流れる部屋','バスの車内','電子レンジとやかんの音がする台所','混んだ食堂のざわめき'],
'test':['居酒屋の騒がしい店内','テレビのバラエティ番組が流れる居間','セミが鳴く夏の庭','サーバー室の大きなファンの音','ジャズが流れる喫茶店','ドライヤーを使っている洗面所','子どもがおもちゃで遊んでいる部屋','交差点の雑踏と救急車のサイレン']}
T=[(k,i,t) for k,L in S.items() for i,t in enumerate(L)]
def go(a):
    k,i,t=a; p=f'env/{k}_{i:02d}.wav'
    if os.path.exists(p): return p,'済'
    try: return p,round(tts('bytedance-seed/seed-audio-1-5',None,f'{t}の環境音。録音機で録った現実の音。ナレーションやせりふの読み上げはなし。10秒。',p)[0],1)
    except Exception as e: return p,str(e)[:150]
if __name__=='__main__':
    with ThreadPoolExecutor(6) as e: [print(*r,flush=True) for r in e.map(go,T)]
