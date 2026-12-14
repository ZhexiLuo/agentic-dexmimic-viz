from opt import *
def check(name):
 plan=np.load(name+'.npz')
 start,base=plan['initial'],plan['targets']
 def sim(e):
  e.reset(start)
  return e.forward(base)
 out=np.array(list(pool.map(sim,envs)))
 M,tip=assess(out,0)
 for i in range(5):
  print('max',i,M[i].max(0).round(1),M[i].argmax(0))
 print('fail',[(i,m.round(1)) for i,m in enumerate(M.max(0)) if np.max(m/[40,40,30,30,50,30,50,30])>1][:12])
 report(out[:,55:130],55)
if __name__=='__main__':
 optimize('s1','tmpbest',56,99,66,98,111,[0,0,0,1,0,0,2,-3,-5,2,0,0],[3,3,3,2,1.5,2]*2,8,16,83)
 optimize('s2','s1',88,114,101,111,125,[7,-12,5,0,0,0,-11,3,5,-2,1,0],[8,10,8,4,4,4]*2,12,20,191)
 optimize('s3','s2',103,145,114,121,134,[6,-11,1,0,0,0,-4,-5,5,-2,1,0],[8,9,8,5,4,4]*2,10,20,89)
 check('s3')
