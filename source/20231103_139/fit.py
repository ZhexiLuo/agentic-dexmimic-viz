from grasp import *
handgeom=np.where((m.geom_bodyid>=bodies[0])&(m.geom_contype!=0))[0]
table=m.geom('table').id
def avoid(A,B,it,margin=0.25,wt=14,tool=True):
 mj.mj_camlight(m,d)
 mj.mj_fwdPosition(m,d)
 for i in handgeom:
  if d.geom_xpos[i,2]-m.geom_rbound[i]>.82:continue
  for j in ([table]+list(range(3,20)) if tool else [table]):
   if j!=table and np.linalg.norm(d.geom_xpos[i]-d.geom_xpos[j])>m.geom_rbound[i]+m.geom_rbound[j]+.004:continue
   segment=np.empty(6)
   if j==table:
    v=geom(i)
    a=v[v[:,2].argmin()]
    dist=a[2]-.75
    segment[3:]=a
    segment[:3]=a-[0,0,dist]
   else:dist=mj.mj_geomDistance(m,d,j,i,.005,segment)
   lim=margin*.001
   if dist<lim and abs(dist)>1e-9:
    n=(segment[3:]-segment[:3])/dist
    jac=np.empty((3,m.nv))
    mj.mj_jac(m,d,jac,None,segment[3:],m.geom_bodyid[i])
    g=(n@jac)[-28:]*10
    g[:3]*=.1
    A.append(g[None]*wt)
    B.append(np.array([(lim-dist)*1e3*wt]))
def getgrasp():
 goal[fingers]=[[-5,5,5],[9,1,-21],[-13,-3,-22],[-40,-26,-19],[-65,-26,-18]]
 goal[[3,7,11,15,19]]=[[-29,15,13],[10,-24,-21],[-12,-28,-18],[-37,-49,-11],[-60,-48,-10]]
 W[fingers]=[4,7,6,3,3]
 W[1:4]=1.5
 def solve1(x,col,its):
  return solve(x,r[0].apply(goal*.001)+p[0],W,6,its,col,world(x0))
 x=solve1(world(x0),None,25)
 x=solve1(x,avoid,40)
 return x
if __name__=='__main__':
 x=getgrasp()
 np.save('grasp1',x)
 show(x)
 print('distances')
 for i in handgeom:
  for j in [table]+list(range(3,18)):
   vec=np.empty(6)
   dist=mj.mj_geomDistance(m,d,j,i,.004,vec)
   if dist<.004:print(i,j,round(dist*1e3,2),local(vec[:3]).round(1),r[0].inv().apply((vec[3:]-vec[:3])/dist).round(2))
 print('min errors')
 def errors(i):
  e=np.linalg.norm(local(fk(x))-local(h[i],p[i],r[i]),axis=1)
  return np.rint([e.mean(),e[fingers].mean()]).astype(int)
 print(np.array([errors(i) for i in range(25,112,2)]).T)
