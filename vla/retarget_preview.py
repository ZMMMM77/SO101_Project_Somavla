"""Try to bring a preview action inside limits while preserving its tool pose."""

import math

import numpy as np


def retarget_actions(actions, project):
    from scipy.optimize import minimize
    import pinocchio as pin
    from so101_cartesian_control import (
        DEFAULT_URDF, SO101Kinematics, lerobot_deg_to_model_rad, model_rad_to_lerobot_deg,
    )

    limits = SO101Kinematics(DEFAULT_URDF, project / "config/my_follower.json", joint_margin_deg=3.0)
    max_position_error = 0.002
    max_orientation_error = math.radians(3.0)
    # Stay just inside the bounds through degrees/radians conversion.
    lower = limits.lower + 1e-6
    upper = limits.upper - 1e-6
    bounds = [*zip(lower, upper, strict=True), (0.0, None)]
    candidates = []
    for action in actions:
        opening = float(np.clip(action[-1], 0.0, 100.0))
        q = lerobot_deg_to_model_rad(action[:-1])
        if not limits.joint_limit_violations(q, tolerance_deg=0.0):
            candidates.append(np.r_[action[:-1], opening])
            continue

        target = limits.fk(q)

        def relative_errors(proposed):
            pose = limits.fk(proposed)
            return np.array([
                np.linalg.norm(pose.xyz_m - target.xyz_m) / max_position_error,
                np.linalg.norm(pin.log3(pose.rotation @ target.rotation.T)) / max_orientation_error,
            ])

        def satisfy_error_bound(proposal):
            return proposal[-1] - relative_errors(proposal[:-1])

        # Minimize the larger fraction of the two allowed pose errors.
        seed = np.clip(q, lower, upper)
        fit = minimize(
            lambda proposal: proposal[-1],
            np.r_[seed, np.max(relative_errors(seed))],
            method="SLSQP", bounds=bounds,
            constraints={"type": "ineq", "fun": satisfy_error_bound},
            options={"maxiter": 50, "ftol": 1e-7},
        )
        corrected = np.clip(fit.x[:-1], lower, upper)
        position, orientation = relative_errors(corrected)
        if not np.isfinite([position, orientation]).all() or max(position, orientation) > 1.0:
            candidates.append(
                f"Could not preserve tool pose within the calibrated limits "
                f"({position*max_position_error*1000:.1f} mm, "
                f"{math.degrees(orientation*max_orientation_error):.1f} deg)."
            )
        else:
            candidates.append(np.r_[model_rad_to_lerobot_deg(corrected), opening])
    return candidates
