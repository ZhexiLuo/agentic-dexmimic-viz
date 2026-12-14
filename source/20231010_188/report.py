from stage import *
import json,sys
def read(run):
 path=Path(Path('agent/log/'+run).read_text().splitlines()[0])
 out=[]
 for seed in range(100,105):
  p=path/f'rollouts/tracking-sim-dr/seed-{seed}/physical.npz'
  v=np.load(p)
  s=np.c_[v['object_tool_pose'],v['object_target_pose'],v['robot_q']]
  out.append(np.repeat(s,10,axis=0))
 return out
def show(run):
 data=read(run)
 errors=[]
 for j,s in enumerate(data):
  a=diagnose(s,verbose=False)
  b=analyze(s[::10],np.load('base11.npz')['obj'][:len(a)])
  print(j+100,len(a),a.max(0).round(1),a.argmax(0),'drift',b[np.minimum([25,42,90,122,138],len(a)-1)].round().astype(int).tolist())
  errors.append(a)
 if min(map(len,errors))==161:
  e=np.max(errors,axis=0)
  for k in range(4):
   mask=e[:,k]>[40,30,50,30][k]
   print(k,np.where(np.diff(np.r_[0,mask,0]))[0].reshape(-1,2).tolist())
  print('peak',[(i,e[i].round(1).tolist()) for i in [14,20,26,30,38,52,92,120,125,130,135,140,145]])
if __name__=='__main__': show(sys.argv[1])
