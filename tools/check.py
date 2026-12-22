"""Verify local references, suite totals and model inputs without any network access."""
import csv
import json
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def documents():
    for path in ROOT.rglob("*.md"):
        if not any(p.startswith(".") or p == "node_modules" for p in path.relative_to(ROOT).parts):
            yield path


def main():
    issues = []
    count = 0
    for path in documents():
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.DOTALL)
        for link in re.findall(r"\]\(([^\s)]+)\)|(?:href|src)=\"([^\"]+)\"", text):
            dest = (link[0] or link[1]).split("#")[0]
            if not dest or "://" in dest or dest.startswith("mailto:"):
                continue
            count += 1
            target = (path.parent / dest).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                issues.append((str(path.relative_to(ROOT)), dest))
    if issues:
        raise ValueError(issues)
    with (ROOT / "robots_lab/tests/seed-sweep.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert Counter(r["kind"] for r in trials) == {"arm":100, "mobile":100, "humanoid":100}
    assert all(r["success"] == "True" for r in trials)
    with (ROOT / "benchmark/research/scores/clips.csv").open() as f:
        clips = list(csv.DictReader(f))
    assert len(clips) == 360 and sum(int(row["revisit_count"]) for row in clips) == 3777
    assert sum(float(row["real3_psnr"]) > 15.24 and float(row["real3_ssim"]) > .544 for row in clips) == 211
    assert all((ROOT/path).is_file() for recipe in (ROOT/"hub").glob("kinetic-*/files.txt")
               for path in recipe.read_text().splitlines() if path)
    assert len(json.loads((ROOT/"web/openapi.json").read_text())["paths"]) == 5
    print(f"Checked {count} document links, model sources, API routes and result counts.")


if __name__ == "__main__":
    main()
