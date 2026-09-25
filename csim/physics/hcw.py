"""Implementation of Hill's equations for spacecraft motion.
"""
import scipy
import jax
import jax.numpy as jnp

from ..world import MU_EARTH, R_EARTH

def hillsr(r_rel_hcw: jnp.ndarray, v_rel_hcw: jnp.ndarray, alt_target: float, dts: float, r_cb: float = R_EARTH) -> jnp.ndarray:
    """Hill's equations for spacecraft motion from Vallado 4e Algorithm 47

    Parameters:
    -----------
    r_rel_hcw : jnp.ndarray
        Initial relative position vector in HCW frame [m]
    v_rel_hcw : jnp.ndarray
        Initial relative velocity vector in HCW frame[m/s]
    alt_target : float
        Altitude of target [m]
    delta_t : float
        Time step size [s]
    r_cb : float
        Radius of central body [m]
        Defaults to R_EARTH.

    Returns
    -------
    r_rel_hcw_final : jnp.ndarray
        Final relative position vector in HCW frame [km]
    v_rel_hcw_final : jnp.ndarray
        Final relative velocity vector in HCW frame [km/s]
    """

    radius = R_EARTH + alt_target
    omega = jnp.sqrt(MU_EARTH / (radius**3))
    nt = omega * dt
    cosnt = jnp.cos(nt)
    sinnt = jnp.sin(nt)

    r_rel_hcw_final = (v_rel_hcw[0] / omega) * sinnt - ((2 * v_rel_hcw[1] / omega) + 3 * r_rel_hcw[0]) * cosnt + ((2 * v_rel_hcw[1] / omega) + 4 * r_rel_hcw[0])
    r_rel_hcw_final = (2 * v_rel_hcw[0] / omega) * cosnt + ((4 * v_rel_hcw[1] / omega) + 6 * r_rel_hcw[0]) * sinnt + (r_rel_hcw[1] - (2 * v_rel_hcw[0] / omega)) - ((3 * v_rel_hcw[1] + 6 * omega * r_rel_hcw[0]) * dts)
    r_rel_hcw_final = r_rel_hcw[2] * cosnt + (v_rel_hcw[2] / omega) * sinnt

    v_rel_hcw_final = v_rel_hcw[0] * cosnt + (2 * v_rel_hcw[1] + 3 * omega * r_rel_hcw[0]) * sinnt
    v_rel_hcw_final = -2 * v_rel_hcw[0] * sinnt + (4 * v_rel_hcw[1] + 6 * omega * r_rel_hcw[0]) * cosnt - (3 * v_rel_hcw[1] + 6 * omega * r_rel_hcw[0])
    v_rel_hcw_final = -r_rel_hcw[2] * omega * sinnt + v_rel_hcw[2] * cosnt





    currnetly testing this and making sure eci and ecef work 