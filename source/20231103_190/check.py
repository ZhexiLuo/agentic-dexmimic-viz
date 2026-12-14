from plan import *
def forward(qpos,out):
 d.qpos[:]=qpos[0]
 d.qvel[:]=0
 d.qfrc_applied[:]=0
 logs=[]
 for i,u in enumerate(out):
  if i%10==0:logs.append(d.qpos.copy())
  for h,(a,b) in enumerate([(14,12),(43,40)]):
   d.qfrc_applied[b:b+3]=300*(u[h,:3]-d.qpos[a:a+3])-62.42*d.qvel[b:b+3]
   e=np.empty(3)
   mj.mju_subQuat(e,u[h,3:7],d.qpos[a+3:a+7])
   d.qfrc_applied[b+3:b+6]=20*e-4.065*d.qvel[b+3:b+6]
  d.ctrl[:]=u[:,7:].ravel()
  mj.mj_step(m,d)
 return np.array(logs)
def norm(v):return np.linalg.norm(v,axis=-1)
def rd(y):return Rot.from_quat(y[...,3:7],scalar_first=True)
def errors(log,verbose=True,qp=None):
 hand=[]
 for row in log:
  d.qpos[:]=row
  mj.mj_kinematics(m,d)
  hand.append(d.xpos[np.array([ids,ids+34])]*1000)
 dif=norm(hand-ref.transpose(1,0,2,3))
 pp,qq=demo.part_pose('target')
 pos=log[:,:3]*1000-p
 ang=(rd(log)*r.inv()).as_rotvec(degrees=True)
 target=(rd(log[:,7:])*Rot.from_quat(qq,scalar_first=True).inv()).as_rotvec(degrees=True)
 err=np.c_[dif.mean(-1),dif[:,:,tips].mean(-1),norm(pos),norm(ang),norm(log[:,7:10]-pp)*1000,norm(target)]
 if verbose:
  tip=np.array(hand)[:,1,tips]-ref[1,:,tips,:].transpose(1,0,2)
  for i in range(105):
   if i%4==0 or err[i,3]>29:
    print(i,err[i].round().astype(int),pos[i].round().astype(int),ang[i].round().astype(int),tip[i].mean(0).round().astype(int),'' if qp is None else ((log[i,43:46]-qp[i*10,43:46])*1000).round().astype(int))
 print('max',err.max(0).round(1),err.argmax(0))
 return err
def build(index=0,**kwargs):
 path=plan(np.load(f'g{index}.npy'),**kwargs)
 qp,v,f=dynamics(path)
 out=command(qp,v,f)
 return qp,out
if __name__=='__main__':
 qp,out=build()
 errors(qp[::10],False)
 logs=forward(qp,out)
 errors(logs,True,qp)
 print(m.dof_armature,m.dof_frictionloss)
