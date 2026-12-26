"""One limited follower base test. No motion without --execute."""
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3E088809-if00"
BASE = "shoulder_pan"
DEG = 360 / 4095
TICKS = round(2 / DEG)


def ramp(bus, start, pause=time.sleep):
    samples = []
    for i in range(1, TICKS + 1):
        goal = start - i
        bus.write("Goal_Position", BASE, goal, normalize=False)
        pause(0.1)
        actual = bus.read("Present_Position", BASE, normalize=False)
        samples.append(actual)
        if actual > start + 3 or actual < goal - 4 or actual > goal + 9:
            raise RuntimeError(f"Tracking error at {goal}, observed {actual}")
    pause(.4)
    end = bus.read("Present_Position", BASE, normalize=False)
    print("Ticks", start, "to", end, "angle change", round((end-start)*DEG,3), "deg", flush=True)
    print("Readback", samples, flush=True)
    if abs(end-goal) > 4:
        raise RuntimeError("Base did not settle at target")


def run(execute):
    from so101_shared_bus import SharedBusBaseFollower, positions_outside_calibration
    if not Path(PORT).is_char_device():
        raise RuntimeError("Expected USB controller is not attached")
    if subprocess.run(["fuser", PORT],capture_output=True).returncode != 1:
        raise RuntimeError("Serial port not free")
    c = SharedBusBaseFollower(PORT,"my_follower",ROOT/"config",execute,10)
    try:
        c.connect()
        raw = c.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        errors = positions_outside_calibration(c.follower,raw)
        if errors:
            raise RuntimeError(str(errors))
        state,_ = c.feedback()
        start = raw[BASE]
        cal = c.follower.calibration[BASE]
        if cal.id != 1 or start-TICKS < cal.range_min:
            raise RuntimeError("Unexpected base calibration")
        start_deg = (start-(cal.range_min+cal.range_max)/2)*DEG
        print("State",state,"base plan",start_deg,"to",start_deg-TICKS*DEG,flush=True)
        if abs(start_deg-state[c.base_key]) > .25:
            raise RuntimeError("Unstable starting pose")
        for i in range(TICKS+1):
            q = c.joint_angles({**state,c.base_key:start_deg-i*DEG})
            if not c.kin.lower[0] <= q[0] <= c.kin.upper[0]:
                raise RuntimeError("Base limit")
            c.kin.check_workspace(c.kin.fk(q).xyz_m)
        if not execute:
            print("Read-only preflight OK")
            return
        c.enable_hold(raw,{BASE:start},stability_ticks=2)
        if c.bus.read("Torque_Enable",BASE,normalize=False)!=1:
            raise RuntimeError("Base torque not enabled")
        ramp(c.bus,start)
    finally:
        c.close()
        if c.torque_requested:
            print("Base torque off verified",flush=True)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute",action="store_true")
    run(p.parse_args().execute)

