"""Prepare the browser edition directly from the checked HDF5 release."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import server
import service

SOURCE = ROOT / ".derived/episodes"
OUT = ROOT / ".derived/site"


def data(name, record):
    (OUT/name).write_text(json.dumps(record, allow_nan=False, separators=(",",":")))


def main():
    hashes = json.loads((SOURCE/"manifest.json").read_text())
    rows = []
    (OUT/"episodes").mkdir(exist_ok=True, parents=True)
    recordings = sorted((SOURCE/"data").glob("*.h5"))
    if len(recordings) != 12:
        raise ValueError("Rebuild the 12 recordings before packaging the site")
    for index, path in enumerate(recordings):
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes["data/"+path.name]:
            raise ValueError(f"Recording checksum mismatch for {path.name}")
        record = server.episode(path)
        key = record["summary"].get("kind") or {0:"example",1:"open"}.get(index, f"sample-{index}")
        record.update(id=key, file=path.name)
        record.pop("created",None)
        rows.append({k:record[k] for k in ["summary","config","size","id","file"]})
        data(f"episodes/{key}.json",record)
        for stream in ("rgb","wrist_rgb","robot_rgb","depth","segmentation"):
            if stream in record["channels"]:
                (OUT/f"episodes/{key}-{stream}.jpg").write_bytes(server.sheet(path,stream))
    assert len({r["id"] for r in rows}) == 12
    data("catalog.json",rows)
    data("benchmarks.json",{**service.evidence(),"films":False})
    data("validation.json", {k:json.loads((ROOT/"tests"/(k+".json")).read_text()) for k in
          ["standard","stress"]} | {"example":json.loads((ROOT/"demo/comparison.json").read_text())})
    for source,name in [("control_lab/results/precision/fresh.csv","fresh"),
                        ("tests/standard.csv","standard"),("tests/stress.csv","stress"),
                        ("control_lab/results/stress.csv","firm-stress"),("memory_lab/results/trials.csv","memory")]:
        shutil.copyfile(ROOT/source,OUT/(name+".csv"))
    print(len(recordings), "episodes prepared from the checked recordings")


if __name__ == "__main__":
    main()
