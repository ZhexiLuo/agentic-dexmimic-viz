import json, sys, glob, numpy as np
b=sys.argv[1]
for f in sorted(glob.glob(b+'/reports/*/seed-*/metrics.json')):
    d=json.load(open(f))['metrics']
    v=lambda k: None if d[k].get('value') is None else round(d[k]['value'],2)
    fm=np.load(f.replace('metrics.json','frame_metrics.npz'))
    se=fm['object_surface_error_m'][:,0]; first=int(np.argmax(se>0.05)) if (se>0.05).any() else -1
    print(f.split('/')[-2], 'SR',v('success_rate_pct'),'objSR',v('object_success_rate_pct'),'surf',v('surface_position_error_cm'),'kp',v('hand_keypoint_error_cm'),'tip',v('fingertip_error_cm'),'auc',v('add_auc_10_pct'),
      'maxkp',fm['hand_keypoint_error_m'].max(0).round(3).tolist(),'maxtip',fm['fingertip_error_m'].max(0).round(3).tolist(),'first_obj_fail',first, 'frac_obj_ok', float((fm['object_tracking_pass']>0).mean().round(3)))
