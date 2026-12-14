from sim import *
import sys
tt=np.arange(1081)/10
def blend(a,b,t=tt):
 v=np.clip((t-a)/(b-a),0,1)
 return (v*v*(3-2*v))[:,None]
def approach(x):
 X=np.tile(x,(109,1))
 for seq in (range(28,8,-1),range(103,109)):
  y=x.copy()
  for i in seq:
   goal=(h[i]-p[0])@r[0].as_matrix()
   goal[:,2]=np.maximum(goal[:,2],-.033)
   goal[4,2]=max(goal[4,2],np.interp(i,[20,22,24,26,28,30,101,103,106],[.069,.078,.065,.04,.012,-.01,0,.04,.07]))
   if i<20:goal[4,2]=max(.065-(20-i)*.021,goal[4,2]-.09)
   y=solve(y,goal,2.6,False,.019,.003,19)
   X[i]=y
   a=fk(y)
   print(i,'err',np.linalg.norm(a[tips]-local[i,tips],axis=-1).mean()*1000,'thumb',np.round(a[4]*1000),'coll',min([c.dist for c in d.contact if max(c.geom)>106]+[0]))
 X[:9]=X[9]
 return X
def plan(X,u):
 x=X[30]
 v=smooth(CubicSpline(np.arange(109),X)(tt),4.5,axis=0,mode='nearest')
 q=pathq(x)
 q[:,:3]+=r[0].apply(v[:,:3]-x[:3])
 q[:,3:7]=(Rot.from_quat(q[:,3:7],scalar_first=True)*Rot.from_rotvec(x[3:6]).inv()*Rot.from_rotvec(v[:,3:6])).as_quat(scalar_first=True)
 q[:,7:]=np.clip(v[:,6:],lo,hi)
 vel=np.gradient(q[:,7:],axis=0)*300
 acc=np.gradient(vel,axis=0)*300
 cmd=q[:,7:]+(-m.actuator_biasprm[-22:,2]*vel+m.dof_armature[-22:]*acc+m.dof_frictionloss[-22:]*np.tanh(vel/.4))/m.actuator_gainprm[-22:,0]
 cmd+=blend(26,32)*blend(104,100)*(u-x[6:])
 return q,np.clip(smooth(cmd,1.8,axis=0),lo,hi)
if __name__=='__main__':
 name=sys.argv[1]
 data=np.load(name+'.npz')
 x=data['x']
 info(x)
 X=approach(x)
 np.save(name+'X',X)
 q,u=plan(X,data['u'])
 np.savez('right',q=q,u=u)
 E,S=sim(q,u,start=0)
 print('max',E.max(0),E.argmax(0))
