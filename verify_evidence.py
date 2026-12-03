from pathlib import Path
import json, hashlib
b=Path(__file__).resolve().parent
m=json.loads((b/'MANIFEST.json').read_text(encoding='utf8'))
assert all(hashlib.sha256((b/n).read_bytes()).hexdigest()==v for n,v in m.items())
for sub in ['feasibility_e2e_12_v1','feasibility_diagnostic_12_attempt2','feasibility_regression_12_v2']:
    rows=[json.loads(x) for x in (b/'results'/sub/'raw_records.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    assert len(rows)==12 and len({r['case_id'] for r in rows})==12
print('Evidence hashes and fixed 12-case batches: PASS')
