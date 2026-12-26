"""Follower-only base ramp with a fixed absolute endpoint for the current test."""
import time
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import base_response_check as b

ORIGIN, END = 2045, 1988

def trace(bus,start,pause=time.sleep):
    if start != ORIGIN:
        raise RuntimeError("Start changed. No further movement.")
    t=time.monotonic()
    errors=[]
    for goal in range(start-1,END-1,-1):
        bus.write("Goal_Position",b.BASE,goal,normalize=False)
        for j in range(6):
            pause(.1)
            actual=bus.read("Present_Position",b.BASE,normalize=False)
            errors.append(abs(actual-goal)*b.DEG)
            print("sample",round(time.monotonic()-t,3),goal,actual,round((actual-goal)*b.DEG,4))
            if actual>start+3 or actual<goal-4 or actual>goal+9:
                raise RuntimeError("Excess tracking error")
            if actual-goal<9:
                break
            if j==0:
                for k in ("Goal_Position","Torque_Enable","Present_Load","Present_Current","Status","Present_Voltage"):
                    print(k,bus.read(k,b.BASE,normalize=False))
        else:
            raise RuntimeError("No catch-up at fixed goal; stopped.")
    pause(.4)
    end=bus.read("Present_Position",b.BASE,normalize=False)
    confirmed=bus.read("Goal_Position",b.BASE,normalize=False)
    print("start",start,"end",end,"goal",confirmed,"change",(end-start)*b.DEG,"error",(end-END)*b.DEG)
    print("MAE",sum(errors)/len(errors),"RMSE",math.sqrt(sum(x*x for x in errors)/len(errors)),"max",max(errors))
    if confirmed!=END or abs(end-END)>4:
        raise RuntimeError("Base did not settle at target")

if __name__=="__main__":
    b.TICKS=ORIGIN-END
    b.ramp=trace
    b.run(sys.argv[1:]==["--execute"])
