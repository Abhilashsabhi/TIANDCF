"""blind_stats.py audit_blind/blind_labels.csv audit_blind/blind_key.csv: agreement of an independent blind choice with the pipeline's lead."""
import sys, csv, math, collections
lab = {int(r['id']): r['label'] for r in csv.DictReader(open(sys.argv[1]))}; key = {int(r['id']): r for r in csv.DictReader(open(sys.argv[2]))}
def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return max(0, (c - h) / d), min(1, (c + h) / d)
agree = dis = und = 0; kinds = collections.Counter(); bad = []
for i, k in key.items():
    l = lab.get(i, '')
    if l in ('', '?'): und += 1; continue
    if l == k['pipeline_letter']: agree += 1
    else:
        dis += 1; bad.append((i, k['session'], 'human', l, 'pipeline', k['pipeline_letter']))
        kinds['human X (lead has no box)' if l == 'X' else 'human N (no lead)' if l == 'N' else 'different box'] += 1
n = agree + dis; lo, hi = wilson(agree, n)
print(f'decidable {n}, undecidable {und}; agree {agree}/{n} = {100*agree/max(n,1):.1f}% (95% Wilson [{100*lo:.0f}, {100*hi:.0f}])')
print('disagreement types:', dict(kinds)); print('disagreeing frames:', bad)
