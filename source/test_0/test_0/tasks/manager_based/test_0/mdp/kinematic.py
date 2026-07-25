from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, pi, sin, sqrt


@dataclass(frozen=True)
class SerialLegKinematicParams:
    """Geometric parameters for the planar five-bar leg solver.

    The notation follows the C++ snippet that was previously stored in this
    file and the attached mechanism figure:

    - ``l1``: length A-B, driven by ``phi_1`` / rear joint.
    - ``l2``: length B-C.
    - ``l3``: length C-D.
    - ``l4``: length E-D, driven by ``phi_4`` / front joint.
    - ``l5``: distance A-E between the two motor pivots.
    - ``horizontal_offset``: same zero-angle offset as the original C++ code.

    The defaults are estimated from the supplied COD MJCF joint/site positions
    so the debug tool can run immediately.  For accurate physical debugging,
    pass your CAD/design dimensions through the script command-line arguments.
    """

    l1: float = 0.2150
    l2: float = 0.2540
    l3: float = 0.2540
    l4: float = 0.2150
    l5: float = 0.0
    horizontal_offset: float = 0.0


@dataclass(frozen=True)
class LegKinematicResult:
    """Output of one planar serial/five-bar leg solve."""

    phi_0: float
    phi_1: float
    phi_2: float
    phi_3: float
    phi_4: float
    l0: float
    xc: float
    yc: float


def solve_serial_leg(
    phi_1: float,
    phi_4: float,
    params: SerialLegKinematicParams = SerialLegKinematicParams(),
    *,
    clamp_unreachable: bool = True,
) -> LegKinematicResult:
    """Solve one leg using the original C++ equations.

    Args:
        phi_1: Rear active joint angle in radians.  This corresponds to the
            original ``phi_1`` and to ``*_rear_joint`` in the COD model.
        phi_4: Front active joint angle in radians.  This corresponds to the
            original ``phi_4`` and to ``*_front_joint`` in the COD model.
        params: Link lengths and horizontal offset.
        clamp_unreachable: If True, numerical/unreachable round-off in the
            square-root term is clamped to zero.  If False, a ValueError is
            raised when the linkage cannot close.

    Returns:
        LegKinematicResult containing ``l0`` leg length and ``phi_0`` leg tilt.
    """
    l1 = params.l1
    l2 = params.l2
    l3 = params.l3
    l4 = params.l4
    l5 = params.l5

    yd = l4 * sin(phi_4)
    yb = l1 * sin(phi_1)
    xd = l5 + l4 * cos(phi_4)
    xb = l1 * cos(phi_1)

    lbd = sqrt((xd - xb) ** 2 + (yd - yb) ** 2)
    a0 = 2.0 * l2 * (xd - xb)
    b0 = 2.0 * l2 * (yd - yb)
    c0 = l2**2 + lbd**2 - l3**2
    discriminant = a0**2 + b0**2 - c0**2

    if discriminant < 0.0:
        if not clamp_unreachable:
            raise ValueError(
                "Leg linkage cannot close for the given joint angles and link lengths: "
                f"phi_1={phi_1:.6f}, phi_4={phi_4:.6f}, discriminant={discriminant:.6e}."
            )
        discriminant = 0.0

    phi_2 = 2.0 * atan2(b0 + sqrt(discriminant), a0 + c0)
    phi_3 = atan2(yb - yd + l2 * sin(phi_2), xb - xd + l2 * cos(phi_2))

    xc = l1 * cos(phi_1) + l2 * cos(phi_2)
    yc = l1 * sin(phi_1) + l2 * sin(phi_2)
    l0 = sqrt((xc - l5 / 2.0) ** 2 + yc**2)
    phi_0 = atan2(yc, xc - l5 / 2.0)

    return LegKinematicResult(phi_0=phi_0, phi_1=phi_1, phi_2=phi_2, phi_3=phi_3, phi_4=phi_4, l0=l0, xc=xc, yc=yc)


def motor_angles_to_leg_angles(
    rear_joint: float,
    front_joint: float,
    *,
    rear_zero: float = 0.0,
    front_zero: float = 0.0,
    params: SerialLegKinematicParams = SerialLegKinematicParams(),
) -> tuple[float, float]:
    """Convert COD rear/front joint readings to the original ``phi_1``/``phi_4`` convention.

    The user requirement is that ``phi_1`` and ``phi_4`` correspond to the leg
    joint ``rear`` and ``front`` values.  This helper keeps the same zero-offset
    structure as the original C++ code while defaulting to direct joint values
    for Isaac Sim debugging.
    """
    phi_1 = rear_joint - (rear_zero - pi - params.horizontal_offset)
    phi_4 = front_joint - (front_zero + params.horizontal_offset)
    return phi_1, phi_4


def solve_cod_leg_from_joints(
    rear_joint: float,
    front_joint: float,
    params: SerialLegKinematicParams = SerialLegKinematicParams(),
    *,
    rear_zero: float = pi,
    front_zero: float = 0.0,
    clamp_unreachable: bool = True,
) -> LegKinematicResult:
    """Solve a COD leg from Isaac Sim joint positions.

    By default ``rear_zero=pi`` and ``front_zero=0`` make ``phi_1 == rear_joint``
    and ``phi_4 == front_joint``.  Change these values if you want to reproduce
    firmware encoder-zero conventions exactly.
    """
    phi_1, phi_4 = motor_angles_to_leg_angles(
        rear_joint, front_joint, rear_zero=rear_zero, front_zero=front_zero, params=params
    )
    return solve_serial_leg(phi_1, phi_4, params=params, clamp_unreachable=clamp_unreachable)


def leg_length_and_tilt_observation(
    env,
    asset_cfg,
    params: SerialLegKinematicParams = SerialLegKinematicParams(),
):
    """Isaac Lab observation term returning [left_l0, left_phi0, right_l0, right_phi0].

    This term is optional and is not automatically enabled in the environment.
    It is useful if later you want the solved leg length/tilt inside an MDP
    observation group.
    """
    import torch

    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    if joint_pos.shape[1] != 4:
        raise ValueError("asset_cfg must select joints in order: left_front, left_rear, right_front, right_rear")

    output = torch.zeros((joint_pos.shape[0], 4), device=joint_pos.device, dtype=joint_pos.dtype)
    for env_id in range(joint_pos.shape[0]):
        left = solve_cod_leg_from_joints(float(joint_pos[env_id, 1]), float(joint_pos[env_id, 0]), params=params)
        right = solve_cod_leg_from_joints(float(joint_pos[env_id, 3]), float(joint_pos[env_id, 2]), params=params)
        output[env_id, 0] = left.l0
        output[env_id, 1] = left.phi_0
        output[env_id, 2] = right.l0
        output[env_id, 3] = right.phi_0
    return output