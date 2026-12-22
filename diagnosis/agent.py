"""Read-only MCP over stdio. Only accepts inline numeric samples."""

from mcp.server.fastmcp import FastMCP

from .core import alternatives, check, diagnose

server = FastMCP("Kinetic")


@server.tool()
def inspect_motion(
    seconds: list[float],
    reference: list[list[float]],
    observed: list[list[float]],
    scale: list[float],
) -> dict:
    """Find sustained deviations and rank lag, bias, gain and delay hypotheses."""
    t, x, y, s = check(seconds, reference, observed, scale)
    if x.size > 100000:
        raise ValueError("Limit requests to 100000 channel samples")
    return diagnose(t, x, y, s, dict(alternatives(t, x, s)))


if __name__ == "__main__":
    server.run()
