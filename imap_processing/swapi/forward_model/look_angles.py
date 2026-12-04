"""
Conversions for SWAPI-frame velocities between spherical and Cartesian coordinates.

Convention: the spherical angles (azimuth ``phi``, elevation ``theta``) give the look
direction, which is opposite to the flow, while the Cartesian vector is the flow
velocity itself. Look angles (0 deg, 0 deg) imply a velocity vector straight into the
instrument's boresight along the -y direction.

Unit flow direction (see instrument paper for details)::

    X = -cos theta sin phi
    Y = -cos theta cos phi
    Z = -sin theta
"""

from __future__ import annotations

import numba
import numpy as np


@numba.njit
def spherical_look_to_cartesian_flow(
    speed: float, azimuth: float, elevation: float
) -> tuple[float, float, float]:
    """
    Convert from spherical look direction and speed to Cartesian flow velocity.

    Parameters
    ----------
    speed : float
        Speed [km/s].
    azimuth : float
        Look azimuth angle [degrees].
    elevation : float
        Look elevation angle [degrees].

    Returns
    -------
    tuple[float, float, float]
        Flow velocity (vx, vy, vz) in Cartesian coordinates [km/s].
    """
    azimuth_rad = np.radians(azimuth)
    elevation_rad = np.radians(elevation)
    cos_el = np.cos(elevation_rad)
    vx = -speed * cos_el * np.sin(azimuth_rad)
    vy = -speed * cos_el * np.cos(azimuth_rad)
    vz = -speed * np.sin(elevation_rad)
    return (vx, vy, vz)


@numba.njit
def cartesian_flow_to_spherical_look(
    vx: float, vy: float, vz: float
) -> tuple[float, float, float]:
    """
    Convert from Cartesian flow velocity to speed and spherical look direction.

    Parameters
    ----------
    vx : float
        The x component of the flow velocity [km/s].
    vy : float
        The y component of the flow velocity [km/s].
    vz : float
        The z component of the flow velocity [km/s].

    Returns
    -------
    speed : float
        Speed [km/s].
    azimuth : float
        Look azimuth angle [degrees].
    elevation : float
        Look elevation angle [degrees].
    """
    speed = np.sqrt(vx * vx + vy * vy + vz * vz)
    azimuth = np.degrees(np.arctan2(-vx, -vy))
    elevation = np.degrees(np.arctan2(-vz, np.sqrt(vx * vx + vy * vy)))
    return (speed, azimuth, elevation)
