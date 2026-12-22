"""Update tabletop point clouds using only commanded motion and optional pad readings."""

import numpy as np
from .reprojection import predict


def carry(tcp, jaws, force=None):
    """Fixed geometry rule for a single lift and release over a table at z=0.

    tcp and jaws are commanded, not observed, Cartesian points and per-finger
    aperture. In feedback mode the past bilateral force trace is also available.
    """
    active = np.flatnonzero(np.max(jaws, axis=1) < 0.030)
    if len(active) < 2:
        return None
    first, last = active[0], active[-1]
    src = tcp[first]
    dst = tcp[last]
    shift = dst - src
    if force is not None:
        # Is there still sustained two-pad contact during the transport?
        transit = active[tcp[active, 2] > src[2] + 0.075]
        if not len(transit) or np.mean(np.min(force[transit], axis=1) > 0.5) < 0.75:
            return None
    # Allow three millimetres of clearance for the final release.
    shift[2] = max(0, shift[2] - 0.003)

    def motion(xyz):
        local = xyz - src
        selected = (
            (local[:, 0] ** 2 + local[:, 1] ** 2 < 0.062**2)
            & (xyz[:, 2] > 0.0015)
            & (xyz[:, 2] < 0.105)
        )
        xyz[selected] += shift
        return xyz

    return motion


def forecast(views, target, tcp, jaws, force=None):
    return predict(views, target, transport=carry(tcp, jaws, force))
