"""Regenerate both interactive demo episodes and their matched comparison."""
import json
from pathlib import Path
from prompt import parse, EXAMPLE
from studio_engine import simulate
from studio_engine.predict import predict, compare

def main():
    out=Path(__file__).resolve().parent/'demo'
    out.mkdir(exist_ok=True)
    original=out/'example.h5'
    altered=out/'open.h5'
    replay=out/'replay-temp.h5'
    cfg=parse(EXAMPLE)
    score=simulate(cfg,original)
    assert score['success']
    predict(original,replay)
    failure=predict(original,altered,keep_open=True)
    assert not failure['success']
    report={'success':score,'open':failure,'replay_metrics':compare(original,replay),'open_metrics':compare(original,altered)}
    replay.unlink()
    print(json.dumps(report,indent=2))
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
