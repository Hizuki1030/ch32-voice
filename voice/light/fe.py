"""音 -> 25帯域の対数(整数)。fe.py tr|val|test"""
import sys,os,glob,numpy as np; A_=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(A_)+'/arch'); k=sys.argv[1]; sys.argv=['x']; from front import *; f=FR['v55st']()
if k=='tr': X=np.load(A_+'/tr.npy',mmap_mode='r'); np.save(A_+'/fe_tr.npy',np.concatenate([f(torch.tensor(np.array(X[i:i+64]))).to(torch.uint8).cpu().numpy() for i in range(0,len(X),64)]))
else: np.savez(f'{A_}/fe_{k}.npz',**{os.path.basename(p)[:-4]:f(torch.tensor(np.load(p)['x'])[None])[0].to(torch.uint8).cpu().numpy() for p in sorted(glob.glob(f'{A_}/ev/{k}_*.npz'))})
print(k,'完了')
