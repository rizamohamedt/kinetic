"""Generate native reference checks for the WASM tests, without writing recordings."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio_engine.engine import _rollout
from studio_engine.scene import describe, normalize
from studio_engine.world import build


def reference(config):
    c = normalize({"wrist": True, **config})
    layout = describe(c)
    model, nsub = build(c, layout, False)
    layout["physics_hz"] = nsub * c["fps"]
    arr, summary = _rollout(model, nsub, c, layout, True)
    return dict(scene=layout, summary=summary, controls=arr["sim_ctrl"][1:].tolist(),
                positions=arr["objects"][:, 0, :3].tolist(), forces=arr["force"].tolist(),
                links=arr["links"][::50].tolist(), phase=arr["phase"].tolist())


if __name__ == "__main__":
    print(json.dumps([reference(c) for c in json.load(sys.stdin)], allow_nan=False))
