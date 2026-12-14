from motion import *
def waypoints():
 g=setpose(gr)
 w=np.ones(21)
 w[tips]=2.4
 close=g.copy()
 close[tips]=np.array([[-53,12,117],[-51,-19,55],[-68,-20,42],[-73,-22,24],[-77,-27,6]])*.001
 close[tips[1:]-1,1]-=.012
 close[0]=[-.164,.051,.022]
 a=ik(close,gr,w,.012,pen=5,margin=.0015,n=90)
 show(a)
 far=local[24].copy()
 far[4]=[-.084,.014,.104]
 far[8:21:4]=np.array([[-94,-37,65],[-97,-40,50],[-104,-37,30],[-112,-34,10]])*.001
 b=ik(far,a,w,.013,pen=4,margin=.002,n=85)
 show(b)
 A={24:b,26.5:a,30:gr,117:gr,121:a,123.6:b}
 for frames in [[22,20,18,16,14,12,9,0],[125.5,127,129,131,133,135]]:
  x=b
  for i in frames:
   target=local[round(i)].copy()
   if i<=14 or i>=131:
    target[:,2]=np.maximum(target[:,2],-.11)
   if i in [22,20,125.5,127]:
    target[tips[1:],0]=np.minimum(target[tips[1:],0],-.124)
   x=ik(target,x,w,.011,pen=3,margin=.001,n=65)
   A[i]=x
   pts=setpose(x)
   e=np.linalg.norm(pts-local[round(i)],axis=1)
   print(i,int(np.mean(e)*1000),int(np.mean(e[tips])*1000),x[:6],[(c.geom.tolist(),round(1000*c.dist,2)) for c in d.contact if max(c.geom)>105][:4])
 return A
def generate(A,off=delta,debug=False):
 keys=sorted(A)
 xx=smooth(wave(keys,[A[k] for k in keys]),10)
 pp,rr=objpath()
 pose=world(xx,pp,rr)
 load=wave([33,40,99,107],[0,1,1,0])
 u=inv(pose,load,pp)
 v=vel(pose[:,7:])
 a=vel(v)
 u[:,7:]+=(v*(-m.actuator_biasprm[-22:,2])+a*m.dof_armature[-22:]+m.dof_frictionloss[-22:]*np.tanh(v*3))/m.actuator_gainprm[-22:,0]
 u[:,7:]+=wave([28,33,114,118],[0,1,1,0])[:,None]*off
 u[:,7:]=np.clip(u[:,7:],*lim)
 u[0]=pose[0]
 if debug:
  print('max step',np.max(np.linalg.norm(twist(rot(pose[:,3:7])),axis=1)))
  print('peak force',np.max(np.linalg.norm(pose[:,:3]-u[:,:3],axis=1)*300))
 return u,pose
if __name__=='__main__':
 A=waypoints()
 np.save('points.npy',A)
 u,pose=generate(A,debug=True)
 path,kp=simulate(u,detail=[260,300,400,1100,1220])
 diag(path,kp,0,34,1)
 diag(path,kp,35,110,5)
 diag(path,kp,111,135,1)
 np.savez('right.npz',u=u,path=path,kp=kp,pose=pose)
