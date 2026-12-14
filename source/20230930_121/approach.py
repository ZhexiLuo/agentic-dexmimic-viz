from trial import *
def reach(x,finish):
 i=142 if finish else 30
 d.qpos[:3]=p[i] if finish else p[0]
 d.qpos[3:7]=q[i] if finish else q[0]
 hand=path(x)[i]
 sign=1 if finish else -1
 data={i:hand}
 for j in range(1,56 if finish else 31):
  k=i+sign*j
  if j>15 and j%3!=0 and k not in (0,197):continue
  gap=.006*smoothstep(j/7)
  w=np.ones(21)
  w[tips]=6
  anchor=np.clip(1-(j-1)/7,0,1)
  target=h[k]*(1-anchor)+fk(data[i])*anchor
  hand=optimize(hand,target,w,margin=max(.002,gap+.001),reg=.023,steps=40,table=.002,open_gap=gap)
  data[k]=hand
  pts=fk(hand)
  he=np.linalg.norm(pts-h[k],axis=1)*1e3
  print(k,'h',he.mean().round(2),he[tips].mean().round(2),'gap',np.round(min([c.dist for c,b1,b2 in cons() if b1==1]+[.02])*1e3,2),hand[7:12].round(2))
 ks=sorted(data)
 return CubicSpline(ks,[data[k] for k in ks])(np.arange(ks[0],ks[-1]+1))
if __name__=='__main__':
 x=np.load('hold.npy')
 a=reach(x,False)
 b=reach(x,True)
 np.savez('reach.npz',a=a,b=b)
