"""Draw the README's paired score figure directly from the public clip table."""
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "benchmark/research/scores/clips.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 360
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 445">',
       '<title>Parallax against a repeated first frame, one point per clip</title>',
       '<rect width="1040" height="445" rx="18" fill="#f6f8fc"/>',
       '<g font-family="Inter, Arial, sans-serif" fill="#17202e">']
out.append('<text x="36" y="43" font-size="22" font-weight="bold">One prediction per camera path</text>')
for i, (label, color) in enumerate([("Real · 164", "#2657ee"), ("Synthetic · 196", "#ed702b")]):
    x = 716 + 129 * i
    out.append(f'<circle cx="{x}" cy="36" r="5" fill="{color}"/><text x="{x+13}" y="41" font-size="15">{label}</text>')
for i, (metric, label, low, high, step) in enumerate([
    ("ssim", "SSIM", 0., 1., .2), ("psnr", "PSNR  /  dB", 6., 42., 6.)]):
    data = [(float(r["frozen_"+metric]), float(r["real3_"+metric]),r["split"]) for r in rows]
    x = 72 + i*504
    w, h = 420, 256
    u = lambda a: x + w*(a-low)/(high-low)
    v = lambda a: 360 - h*(a-low)/(high-low)
    assert all(low<=min(a,b) and max(a,b)<=high for a,b,_ in data), (min(data), max(data), max(b for a,b,_ in data))
    mean = statistics.mean(b-a for a,b,_ in data)
    out.append(f'<text x="{x}" y="83" font-size="16" font-weight="bold">{label}</text>')
    out.append(f'<text x="{x+w}" y="83" text-anchor="end" font-size="15">Mean gain  +{mean:.4f}</text>')
    for j in range(round((high-low)/step)+1):
        a = low + j*step
        out.append(f'<path d="M{x} {v(a)}h{w}M{u(a)} 104v{h}" stroke="#dce2ee"/>')
        out.append(f'<g font-size="13" fill="#525f77"><text x="{x-10}" y="{v(a)+4}" text-anchor="end">{a:g}</text><text x="{u(a)}" y="383" text-anchor="middle">{a:g}</text></g>')
    out.append(f'<path d="M{x} 360l{w} -{h}" stroke="#808ba1" stroke-width="1.3" stroke-dasharray="4 4"/>')
    for a,b,family in reversed(data):
        color = "#2657ee" if family=="real" else "#ed702b"
        out.append(f'<circle cx="{u(a):.2f}" cy="{v(b):.2f}" r="3.2" fill="{color}" opacity="0.68"/>')
    out.append(f'<text x="{x+w/2}" y="418" text-anchor="middle" font-size="15">Repeat first image →</text>')
    out.append(f'<text transform="translate({x-47} 232) rotate(-90)" text-anchor="middle" font-size="15">Parallax →</text>')
out.append("</g></svg>")
(ROOT/"docs/media/paired.svg").write_text("\n".join(out)+"\n")
