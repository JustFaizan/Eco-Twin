"""Bearing-amplitude sensitivity: scales the injected bearing amplitude by 1.0, 0.5, 0.25 (0, -6, -12 dB).
Each scale re-runs the full seeded benchmark body (_sens_body.py). Output: results/bearing_sensitivity.json."""
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("ECOTWIN_OUT", ROOT / "results")); OUT.mkdir(parents=True, exist_ok=True)
from ecotwin import ecosim as E

BASE_BRG_AMP = tuple(E.P['brg_amp'])   # (0.12, 0.30) g, captured once
body = (Path(__file__).parent / '_sens_body.py').read_text()
RES = []
for SC in (1.0, 0.5, 0.25):
    g = {'SC': SC, 'RES': RES, 'BASE_BRG_AMP': BASE_BRG_AMP, '__name__': 'x'}
    exec(compile(body, '_sens_body', 'exec'), g)
E.P['brg_amp'] = BASE_BRG_AMP
(OUT / 'bearing_sensitivity.json').write_text(json.dumps(RES, indent=1))
for r in RES:
    row = r['row']; n = sum(row); pers = n - row[0] - row[4]
    print(f"scale {r['scale']:>4} ({r['db']:>6} dB)  persistent {pers/n:.3f}  typed-as-bearing {row[3]/n:.3f}  unresolved {row[5]}  row {row}")
