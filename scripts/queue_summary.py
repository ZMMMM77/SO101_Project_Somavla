import json,numpy as np,sys
d=json.load(open(sys.argv[1]))
rows=d['queue']['rows'];print('rounds',d['rounds'],'state',d['state_spread'],'queue',len(rows),d['queue']['status_counts'])
def summary(key,v):
 x=np.array(v)
 if len(x):print(key,'avg/p50/p95/max',np.round([np.mean(x),*np.percentile(x,[50,95,100])],3))
for k in ['all_ages_ms','gpu_ms','transport_and_codec_ms']:summary(k,d[k])
st=np.array(d['all_stamps_ns']);print('input hz',1e9/np.mean(np.diff(st)))
for name in ['tick','end','accepted']:
 t=[r['end' if name=='accepted' else name] for r in rows if (r['status']=='accepted' if name=='accepted' else name in r)]
 if len(t)>1:
  x=np.diff(t)/1e6
  print(name, len(t),1000/np.mean(x))
  summary('interval',x)
summary('tick jitter',[(r['tick']-r['due'])/1e6 for r in rows if 'tick' in r])
summary('validation',[(r['end']-r['tick'])/1e6 for r in rows if 'end' in r])
summary('observation to validated', [r['final_age_ms'] for r in rows if r['status']=='accepted'])
print('raw',sum(r.get('raw_ok',False) for r in rows))
for k in ['raw','ensemble']:
 for stage in ['first','overlap']:
  v=d[k][stage];print(k,stage,v['predicted_steps'],v['raw_targets_in_range'],v['adjusted_targets_in_range'])
print(d['ensemble']['first']['start_issues'])
print('example errors', [r['reason'] for r in rows if r['status']=='rejected'][:3])
