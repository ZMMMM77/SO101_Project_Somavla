"""Joint range for policy targets. It matches the range that teleoperation gives the demonstrations."""

import math

import numpy as np

COUNT_RAD = math.radians(360 / 4095)  # One encoder count of rounding.
MAX_OVERSHOOT_RAD = math.radians(5.0)
MAX_GRIP_OVERSHOOT = 10.0


def fit_target(kin, action):
    """Clamp a predicted target to the calibrated ends, as teleoperation does with the leader.

    Return (joints in radians, gripper opening, None), or (None, None, reason) for an implausible target.
    """
    from so101_cartesian_control import ARM_JOINTS, CartesianControlError, lerobot_deg_to_model_rad

    action = np.asarray(action, dtype=float)
    if action.shape != (6,) or not np.isfinite(action).all():
        return None, None, "Expected six finite positions"
    q = lerobot_deg_to_model_rad(action[:-1])
    fitted = np.clip(q, kin.hard_lower, kin.hard_upper)
    overshoot = np.abs(q - fitted)
    worst = int(overshoot.argmax())
    if overshoot[worst] > MAX_OVERSHOOT_RAD:
        return None, None, (f"{ARM_JOINTS[worst]}: target is {math.degrees(overshoot[worst]):.1f} deg "
                            "beyond the calibrated range")
    grip = float(np.clip(action[-1], 0.0, 100.0))
    if abs(grip - action[-1]) > MAX_GRIP_OVERSHOOT:
        return None, None, f"gripper: target {action[-1]:.1f} is far outside 0-100"
    try:
        kin.check_workspace(kin.fk(fitted).xyz_m)
    except CartesianControlError as error:
        return None, None, str(error)
    return fitted, grip, None
