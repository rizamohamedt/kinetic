"""Local rigid-body episode generation with an articulated Franka Panda."""

from .scene import COLORS, DEFAULTS, LINKS, PHASES, describe

__all__ = ["COLORS", "DEFAULTS", "LINKS", "PHASES", "describe", "export_robot_glb", "simulate"]


def simulate(config, path, *, render=True):
    """Write an HDF5 episode and return its summary."""
    from .engine import simulate as run

    return run(config, path, render=render)


def export_robot_glb(path):
    """Build a Three.js-compatible, link-local robot model from the bundled assets."""
    from .robot_glb import export_robot_glb as export

    return export(path)
