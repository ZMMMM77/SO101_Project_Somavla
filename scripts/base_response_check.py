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


def move_at_servo_speed(bus, start, goal):
    # Use the vendor's position packet (speed and acceleration with the goal).
    # Bound every intermediate goal in case the device ignores the speed field.
    direction = 1 if goal > start else -1
    speed = round(2.0 / DEG)
    max_segment = 13
    settle_tolerance = 4
    registers = ("Acceleration", "Goal_Time", "Goal_Velocity")
    previous = {name: bus.read(name, BASE, normalize=False) for name in registers}
    actual = start
    samples = []
    started = time.monotonic()
    try:
        for distance in range(0, abs(goal-start), max_segment):
            target = start + direction*min(distance+max_segment, abs(goal-start))
            if abs(target-actual) > max_segment+settle_tolerance:
                raise RuntimeError("Base did not settle enough for the next segment")
            payload = list(bytes([1]) + target.to_bytes(2,"little") + bytes(2)
                           + speed.to_bytes(2,"little"))
            result, error = bus.packet_handler.writeTxRx(bus.port_handler,1,41,len(payload),payload)
            if result or error:
                raise RuntimeError(f"Base position packet failed: communication {result}, servo {error}")
            if any(bus.read(name,BASE,normalize=False)!=value for name,value in
                   (("Goal_Position",target),("Goal_Velocity",speed),("Acceleration",1))):
                raise RuntimeError("Base position packet did not read back")
            sent = time.monotonic()
            duration = abs(target-actual)/speed
            while True:
                time.sleep(.05)
                now = time.monotonic()
                actual = bus.read("Present_Position",BASE,normalize=False)
                elapsed = now-started
                ideal = start + direction*min(abs(goal-start), elapsed*speed)
                samples.append((elapsed,actual,(actual-ideal)*DEG))
                if not min(start,goal)-4 <= actual <= max(start,goal)+4:
                    raise RuntimeError("Base crossed the checked path")
                if bus.read("Status",BASE,normalize=False):
                    raise RuntimeError("Base servo reported a fault")
                if now-sent >= duration and abs(target-actual) <= settle_tolerance:
                    break
                if now-sent >= duration+.85:
                    raise RuntimeError(f"Base did not track segment target {target}, measured {actual}")
        time.sleep(.25)
        actual = bus.read("Present_Position",BASE,normalize=False)
    finally:
        try:
            if samples:
                errors = [row[2] for row in samples]
                print(f"Start {start}, goal {goal}, measured {actual} counts")
                print(f"Delta {(actual-start)*DEG:+.3f} deg, final error {abs(actual-goal)*DEG:.3f} deg")
                print(f"Tracking MAE {sum(map(abs,errors))/len(errors):.3f} deg, "
                      f"max {max(map(abs,errors)):.3f} deg, {len(samples)} samples")
                print("Samples (seconds, counts, tracking error deg)",
                      [(round(t,3), a, round(e,3)) for t,a,e in samples], flush=True)
        finally:
            bus.disable_torque(BASE, num_retry=2)
            if bus.read("Torque_Enable",BASE,normalize=False,num_retry=2):
                raise RuntimeError("Could not verify base torque off")
            for name,value in previous.items():
                bus.write(name, BASE, value, normalize=False)
                if bus.read(name,BASE,normalize=False) != value:
                    raise RuntimeError(f"Could not restore {name}")
    if abs(actual-goal) > settle_tolerance:
        raise RuntimeError("Base responded but did not settle at target")


def run(execute, degrees=None, target_count=None):
    from so101_shared_bus import SharedBusBaseFollower, positions_outside_calibration
    if not Path(PORT).is_char_device():
        raise RuntimeError("Expected USB controller is not attached")
    if subprocess.run(["fuser", PORT],capture_output=True).returncode != 1:
        raise RuntimeError("Serial port not free")
    if degrees is not None and not 0.1 <= degrees <= 5:
        raise ValueError("Travel must be between 0.1 and 5 degrees")
    ticks = TICKS if degrees is None else round(degrees/DEG)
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
        goal = start-ticks if target_count is None else target_count
        if not 0 < abs(goal-start) <= round(5/DEG):
            raise RuntimeError("Target must be within 5 degrees of the measured start")
        if cal.id != 1 or not cal.range_min <= goal <= cal.range_max:
            raise RuntimeError("Unexpected base calibration")
        start_deg = (start-(cal.range_min+cal.range_max)/2)*DEG
        print("State",state,"base plan",start_deg,"to",start_deg+(goal-start)*DEG,flush=True)
        if abs(start_deg-state[c.base_key]) > .25:
            raise RuntimeError("Unstable starting pose")
        for i in range(abs(goal-start)+1):
            q = c.joint_angles({**state,c.base_key:start_deg+math.copysign(i*DEG,goal-start)})
            if not c.kin.lower[0] <= q[0] <= c.kin.upper[0]:
                raise RuntimeError("Base limit")
            c.kin.check_workspace(c.kin.fk(q).xyz_m)
        if not execute:
            print("Read-only preflight OK")
            return
        c.enable_hold(raw,{BASE:start},stability_ticks=2)
        if c.bus.read("Torque_Enable",BASE,normalize=False)!=1:
            raise RuntimeError("Base torque not enabled")
        if degrees is None and target_count is None:
            ramp(c.bus,start)
        else:
            move_at_servo_speed(c.bus,start,goal)
    finally:
        c.close()
        if c.torque_requested:
            print("Base torque off verified",flush=True)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    import signal
    def interrupt(signum, frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, interrupt)
    p.add_argument("--execute",action="store_true")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--degrees",type=float,help="Travel in degrees along the negative direction")
    target.add_argument("--target-count",type=int,help="Absolute base target within 5 degrees")
    args=p.parse_args()
    run(args.execute,args.degrees,args.target_count)

