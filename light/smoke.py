"""重みが乱数のモデルで、C(PC)とPythonの点・判定が一致するか"""
import sys,os; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; sys.path[:0]=[H+'voice/light',H+'export',H+'light/pc']; A=sys.argv[1:]; sys.argv=['x','smoke']; import torch; from train2 import Net2,pargs,Q
os.makedirs(H+'voice/light/m',exist_ok=True); a=pargs(['smoke','dstcn','v55st']+A); a.fv=2;a.ws=.125;a.dwb=0;a.res=0;a.gate=0; torch.manual_seed(1); n=Net2(25,a); st=n.state_dict(); st={k:(v*1.3 if k.endswith('.w') else v) for k,v in st.items()}; torch.save(dict(a=vars(a),st=st,r={}),H+'voice/light/m/smoke.pt')
