import numpy as np
import sys,json
from pathlib import Path
def stats(run):
 batch=Path(Path('agent/log/'+run).read_text().splitlines()[0])
 errs=[]
 for name in sorted((batch/'reports/scores').glob('seed-*')):
  v=np.load(name/'frame_metrics.npz')
  j=json.loads((name/'metrics.json').read_text())
  err=np.c_[v['hand_keypoint_error_m']*1000,v['fingertip_error_m']*1000,v['object_surface_error_m']*1000,v['orientation_error_rad']*180/np.pi]
  print(name.name,j['success'],len(err),err.max(0).round(2),err.argmax(0),v['tracking_pass'].sum())
  errs.append(err)
 e=np.max(errs,axis=0)
 for k,threshold in enumerate([40,40,30,30,50,50,30,30]):
  mask=e[:,k]>threshold
  if mask.any():print(k,np.where(np.diff(np.r_[0,mask,0]))[0].reshape(-1,2).tolist())
if __name__=='__main__':stats(sys.argv[1])
