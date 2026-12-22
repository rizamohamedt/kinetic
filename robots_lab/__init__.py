"""Local MuJoCo robotics demonstrations."""

KINDS = ("arm", "mobile", "humanoid")


def generate(kind, seed, path):
    """Simulate and record one 20 Hz episode, then return measured metrics."""
    from .capture import generate as run

    return run(kind, seed, path)


def verify(path):
    """Check locally generated recordings against the dynamics and sensor metadata."""
    from .verification import verify as check

    return check(path)
