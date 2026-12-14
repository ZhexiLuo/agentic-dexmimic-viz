from sim import *
x=np.load('grasp.npz')['x']
target=ref.copy()
target[4]=[.049,-.044,-.012]
target[tips[1:]]=[[.086,-.018,-.015],[.073,-.036,-.024],[.049,-.054,-.03],[.029,-.077,-.021]]
target[3]=[.058,-.055,.012]
target[2]=[.055,-.075,.055]
z=solve(x,target,wt=2.0,margin=.00005)
info(z)
u=wrench(z)
np.savez('deep.npz',x=z,u=u)
trial(z,u)
