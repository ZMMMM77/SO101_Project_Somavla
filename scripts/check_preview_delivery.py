import json,sys
from collections import Counter
from pathlib import Path
from statistics import mean
d=json.loads(Path(sys.argv[1]).read_text())
r=d["queue"]["rows"]
out=Counter((x['stamp'],tuple(x['preview_target'])) for x in r if 'preview_target' in x)
keys=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
ack=Counter((x['stamp_ns'],tuple(x['positions'][k+'.pos'] for k in keys)) for x in d['preview_replies'] if x['accepted'])
print("Queued",len(r),d['queue']['status_counts'],"matched",sum((out&ack).values()),"missing",sum((out-ack).values()),"extra",sum((ack-out).values()))
print("Start", d['states'][0],"variation",d['state_spread'],"mean latency",mean(d['all_ages_ms']))
print("First candidate",next(iter(out),None))
if not out or out!=ack or len(d['preview_replies'])!=sum(out.values()):sys.exit("Incomplete preview acknowledgements")
