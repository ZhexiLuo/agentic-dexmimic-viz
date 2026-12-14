from observed import *
batch=Path(Path('agent/log/combo').read_text().splitlines()[0])
data=observed(batch)
u=np.load('comb.npy')
v=u.copy()
avg=data[0][0]
ids=np.arange(129)
r=R.from_quat(avg[:,10:14],scalar_first=True)
a=np.mean([(rr*R.from_quat(o[0][:,3:7],scalar_first=True).inv()).as_rotvec() for o in data[:2]],axis=0)
a=a/np.linalg.norm(a,axis=1)[:,None]
amp=np.interp(ids,[0,29,34,47,53,55,60,65,70,128],[0,0,4.5,4.5,0,0,4.3,4.3,0,0])
rot=R.from_rotvec(smooth(a*amp[:,None],1.2,axis=0),degrees=True)
center=data[0][1][:,tips].mean(1)*.7+data[0][1][:,0]*.3
arm=avg[:,7:10]-center
shift=rot.apply(arm)-arm
ti=np.arange(len(v))*.1
spline=CubicSpline(ids,shift)
sp=RotationSpline(ids,r)
sp2=RotationSpline(ids,rot*r)
du=spline(ti)+spline(ti,1)*6.3+spline(ti,2)*9.5
c=sp(ti)*R.from_rotvec(sp(ti,1)*6.1+sp(ti,2)*1.2)
b=sp2(ti)*R.from_rotvec(sp2(ti,1)*6.1+sp2(ti,2)*1.2)
v[:,:3]+=du
v[:,3:7]=(b*c.inv()*R.from_quat(v[:,3:7],scalar_first=True)).as_quat(scalar_first=True)
v[:270]=u[:270]
v[730:]=u[730:]
np.save('trim',v)
