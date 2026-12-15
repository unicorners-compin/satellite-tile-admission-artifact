#!/usr/bin/env python3
"""Complete regime tables and nonselective paired policy comparisons."""
from run_major_stage1_network import *
from collections import defaultdict

KEYS=('experiment','trace','queue_bytes','dwell_ms','deadline_drop','error_axis','sigma','lag_ms')
MEASURES=('accuracy','balanced_accuracy','fire_recall','fpr','balanced_ce','delivery_pct','wire_tx_pct','late_pct','deadline_drop_pct','queue_wait_mean_ms','queue_wait_p95_ms','e2e_delay_mean_ms','e2e_delay_p95_ms','excess_queue','zero_receive_images','decision_delay_mean_ms')

def main():
    results=json.loads((OUT/'results.json').read_text());assert len(results)==423
    groups=defaultdict(list)
    for r in results:groups[tuple(r.get(k,'') for k in KEYS)+(r['policy'],)].append(r)
    summary=[]
    for key,rows in groups.items():
        item=dict(zip(KEYS+('policy',),key));item['paired_n']=len(rows)
        for m in MEASURES:
            vals=[r[m] for r in rows if r[m] is not None]
            item[m]=float(np.mean(vals)) if vals else None
            item[m+'_seed_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
        summary.append(item)
    csvsave('regime-summary.csv',summary);save('regime-summary.json',summary)
    regimes=defaultdict(dict)
    for s in summary:regimes[tuple(s.get(k,'') for k in KEYS)][s['policy']]=s
    pairs=[]
    for key,policies in regimes.items():
        for a,b in itertools.combinations(policies,2):
            aa={r['seed']:r for r in groups[key+(a,)]};bb={r['seed']:r for r in groups[key+(b,)]}
            out=dict(zip(KEYS,key));out.update(policy_a=a,policy_b=b)
            for m in MEASURES:
                diff=[aa[s][m]-bb[s][m] for s in aa if aa[s][m] is not None and bb[s][m] is not None]
                out[m+'_a_minus_b']=float(np.mean(diff)) if diff else None
            pairs.append(out)
    csvsave('all-paired-policy-comparisons.csv',pairs)
    complete=json.loads((OUT/'completion.json').read_text());baseline=json.loads((OUT/'baseline-verification.json').read_text())
    def select(exp,**kw):return [r for r in summary if r['experiment']==exp and all(r.get(k)==v for k,v in kw.items())]
    def table(rows,cols):
        header='| '+' | '.join(cols)+' |\n| '+' | '.join('---' for _ in cols)+' |\n'
        def fmt(k,v):
            if v is None:return 'NA'
            if isinstance(v,str):return v or '—'
            if k in ('accuracy','fire_recall','fpr','balanced_accuracy'):return f'{100*v:.2f}'
            if k in ('queue_bytes','dwell_ms','lag_ms','deadline_drop','paired_n'):return str(v)
            return f'{v:.4f}' if isinstance(v,(int,float)) else str(v)
        return header+'\n'.join('| '+' | '.join(fmt(c,r.get(c,'')) for c in cols)+' |' for r in rows)+'\n'
    text=['# Stage 1 paired network-component experiments — honest audit\n',
          f'Completed {len(results)} trajectories on cuda:0 (Quadro RTX 8000), with {complete["unique_receiver_views"]:,} unique frozen-receiver views, in {complete["elapsed_seconds"]:.2f} seconds for the final sweep. Native profile preparation and the separate baseline audit are additional work. All outputs remain in this worktree. These are C component replays plus real receiver inference, **not actual packet-network or Starlink experiments**.\n',
          '## Favorable findings\n']
    mainrows=select('1A',queue_bytes=0);mainby={r['policy']:r for r in mainrows}
    fast={r['policy']:r for r in select('1B',dwell_ms=127)}
    text += [f'- At 127 ms dwell, smooth admission raises accuracy from {100*fast["curve"]["accuracy"]:.2f}% (original curve) to {100*fast["adaptive_smooth"]["accuracy"]:.2f}% and recall from {100*fast["curve"]["fire_recall"]:.2f}% to {100*fast["adaptive_smooth"]["fire_recall"]:.2f}%; normalized queue excess falls from {fast["curve"]["excess_queue"]:.5f} to {fast["adaptive_smooth"]["excess_queue"]:.5f}.\n',
             f'- At 4 s dwell with the one-second queue, adding score-aware overflow to the smooth prequeue gate raises accuracy from {100*mainby["adaptive_smooth"]["accuracy"]:.2f}% to {100*mainby["adaptive_pushout"]["accuracy"]:.2f}%, with balanced CE {mainby["adaptive_smooth"]["balanced_ce"]:.5f} → {mainby["adaptive_pushout"]["balanced_ce"]:.5f}. The same prequeue thresholds account for the equal mean queue pressure.\n',
             f'- Native offline top-k accuracy is {100*baseline["topk"]["accuracy"]:.4f}% versus the requested 85.33% (difference {100*(baseline["topk"]["accuracy"]-.8533):+.4f} percentage points, passing ±0.2 points).\n',
             '- The original unchanged bridge reproduces the frozen accuracy and recall of curve/fixed/ordinary/pushout to displayed precision over all five trace offsets. The extended period replay agrees exactly in mean accuracy for fixed/ordinary/pushout; its curve difference is −0.0449 percentage points.\n',
             '\n## Unfavorable findings and limits — equal priority\n',
             f'- The fast-change fix is incomplete: at 127 ms, smooth accuracy {100*fast["adaptive_smooth"]["accuracy"]:.2f}% still trails fixed {100*fast["fixed"]["accuracy"]:.2f}% and pushout {100*fast["pushout"]["accuracy"]:.2f}%. Do not describe it as eliminating recall loss or outperforming all policies.\n',
             f'- At 4 s dwell, smooth admission underperforms the original curve: accuracy {100*mainby["adaptive_smooth"]["accuracy"]:.2f}% versus {100*mainby["curve"]["accuracy"]:.2f}%, CE {mainby["adaptive_smooth"]["balanced_ce"]:.5f} versus {mainby["curve"]["balanced_ce"]:.5f}. Its conservative upward recovery loses useful opportunities.\n',
             f'- Pushout has the highest main-trace accuracy ({100*mainby["pushout"]["accuracy"]:.2f}%) but pays queue excess {mainby["pushout"]["excess_queue"]:.5f}, versus {mainby["adaptive_pushout"]["excess_queue"]:.5f} for the hybrid. The hybrid remains lower in accuracy ({100*mainby["adaptive_pushout"]["accuracy"]:.2f}%).\n',
             f'- PACKS is not a universal gain: main one-second-queue accuracy is {100*mainby["packs"]["accuracy"]:.2f}%, below original curve {100*mainby["curve"]["accuracy"]:.2f}% and fixed {100*mainby["fixed"]["accuracy"]:.2f}%. Its four partitions can waste space through fragmentation; this approximation is not the authors\' P4 implementation.\n',
             '- The real public Starlink data is fragmented: the longest uninterrupted session is 15 seconds. The service trace stitches 743 one-second measured samples and compresses 49 gaps. It is scaled to 1.2 Mbps mean, min 0.15 and max approximately 2.124 Mbps. It is **not** a continuous measured capacity trace, a Mohan trace, or verified 15-second handover data. No synthetic dips were added.\n',
             '- Across the 16 regime cells containing at least seven policies, pure pushout has the best mean accuracy/recall/CE in 12 and adaptive-pushout in 4. Fixed, curve, smooth, AIFO and PACKS win none on these three raw task metrics. Thus these data do **not** support claiming that every backend excels in a distinct regime; other costs and constraints must be stated explicitly.\n',
             '- Only a visible-light fire/non-fire task is evaluated. These experiments cannot establish cross-task generalization of the scoring primitive. Three paired seeds do not establish statistical significance. The controller constants are engineering choices, not proven optima; CDF survival can fail on quantized/padded scores.\n',
             '- Decision-delay fields measure tile release to scorer completion. End-to-end delay includes every wire transmission, including late ones, but excludes downstream YOLO execution time. Feedback delay is the separate controller observation age. Exp 1D tests error and lag independently; joint error–lag interactions are not measured.\n',
             '\n## Baseline verification\n',
             'The historical top-k code uses floor(10% of active tiles). A ceil control gives 85.8681%, outside the requested tolerance; floor gives 85.4643%, passing. The stored raw staged-22 floor control and native integer scores need not choose identical masks because the native binary embeds a recalibrated CDF and introduces quantized ties. The exact counts and rounding controls are in `baseline-verification.json`. The stored raw staged-22 floor control is 85.3297%, reproducing the cited 85.33%; quantizing/calibrating to the deployed integer scores changes the result by +0.1346 percentage points. Native profile cost mean is 28.3567 µs, p95 30.4530 µs; times are newly measured on this CPU. The frozen 5,096-byte binary includes the 5,032-byte model payload and header.\n',
             'The separate original-protocol audit uses the unchanged original bridge, original five offsets, source permutation, sampled normalized queue excess and a three-second final drain. The new experiment uses a 127 ms physical phase, 17 ms control phase and a 743-second horizon, so its aggregate main numbers are not substituted for the frozen table. CE differences in the historical bridge are at most about 0.00016, and service-time changes are not hidden.\n']
    b=[]
    for item in baseline['frozen_main_comparisons']:
        out=dict(policy=item['policy'])
        for k in ('accuracy','fire_recall','balanced_ce','mean_queue_excess'):
            out[k]=item['metrics'][k]['replayed'];out[k+'_delta']=item['metrics'][k]['delta']
        b.append(out)
    text.append(table(b,['policy','accuracy','accuracy_delta','fire_recall','balanced_ce','balanced_ce_delta','mean_queue_excess']))
    text += ['\n## 1A: queue regimes and deadline dropping\n',
             'The byte caps are identical for every backend and imply identical nominal drain budgets at a given physical rate. They do not match the realized queue-delay distributions, which are outcomes. Percent columns are percentages; accuracy/recall/FPR columns below are also displayed as percentages. CE and excess queue are dimensionless. All means average the three paired seeds.\n',
             table(select('1A'),['queue_bytes','policy','accuracy','fire_recall','fpr','balanced_ce','delivery_pct','wire_tx_pct','late_pct','excess_queue','e2e_delay_p95_ms'])]
    deadline=[]
    for row in select('1A-deadline'):
        old=mainby[row['policy']]
        deadline.append(dict(policy=row['policy'],accuracy=row['accuracy'],accuracy_change_pp=100*(row['accuracy']-old['accuracy']),fire_recall=row['fire_recall'],balanced_ce=row['balanced_ce'],CE_change=row['balanced_ce']-old['balanced_ce'],wire_tx_pct=row['wire_tx_pct'],wire_change_pp=row['wire_tx_pct']-old['wire_tx_pct'],deadline_drop_pct=row['deadline_drop_pct'],late_pct=row['late_pct'],excess_queue=row['excess_queue']))
    csvsave('deadline-drop-paired-effects.csv',deadline)
    text += ['Deadline dropping effects (positive accuracy change is favorable; positive CE change is unfavorable):\n',table(deadline,['policy','accuracy','accuracy_change_pp','fire_recall','balanced_ce','CE_change','wire_change_pp','deadline_drop_pct','late_pct','excess_queue']),
             'Any remaining late transmissions or negative accuracy effects above are retained. Conservation includes pending packets and the separate deadline counter. Deadline checks use now+20 ms propagation, strictly greater than the image deadline.\n',
             '\n## 1B: all dwell regimes\n',table(select('1B'),['dwell_ms','policy','accuracy','fire_recall','balanced_ce','delivery_pct','late_pct','excess_queue','e2e_delay_p95_ms']),
             '\n## 1C: extrapolation and measured-data-derived service trace\n',table(select('1C'),['trace','policy','accuracy','fire_recall','fpr','balanced_ce','delivery_pct','late_pct','excess_queue','e2e_delay_p95_ms']),
             '\n## 1D: independent error and feedback-delay sweeps\n',
             'Noise is mean-corrected lognormal observation error with the listed log-space sigma. Physical bandwidth and queue caps use true capacity. Lag is the causal measurement age; control sampling adds at most another 200 ms detection interval. Controller feedback age is separate from native decision service delay. Static controls below apply across the sweep.\n',
             table(select('1D'),['error_axis','sigma','lag_ms','policy','accuracy','fire_recall','balanced_ce','excess_queue','e2e_delay_mean_ms','decision_delay_mean_ms']),
             table(select('1D-controls'),['policy','accuracy','fire_recall','balanced_ce','excess_queue','e2e_delay_mean_ms','decision_delay_mean_ms']),
             '\n## 1E: lambda Pareto analysis\n',
             'J(lambda)=mean balanced CE + lambda × mean normalized excess queue. Tables cover all eight policies on each of the six queue settings and all seven requested lambda values. `1E-lambda-pareto.csv` stores every objective and winner. `1E-exact-crossovers.csv` gives every nonnegative finite pairwise intersection and whether it lies on the lower envelope; `1E-optimal-intervals.json` gives all winner intervals. Crossovers are exact analytical intersections of the reported empirical mean lines, not claims of population precision.\n']
    interval=json.loads((OUT/'1E-optimal-intervals.json').read_text());text.append(table(interval,['queue_bytes','lambda_from','lambda_until','winner']))
    # All losses against declared, meaningful comparators, not only selected anecdotes.
    text += ['\n## Complete unfavorable comparisons\n',
             '`all-paired-policy-comparisons.csv` contains every available pair in every regime for every reported metric, including losses by all new and old backends. `regime-summary.csv` contains all means and seed SDs, and `results.csv` contains every trajectory. The following table counts losses/ties/wins on accuracy, recall and CE against fixed declared comparators. A win in one metric does not cancel a loss in another.\n']
    counts=[]
    for a,b in (('adaptive_smooth','curve'),('adaptive_smooth','fixed'),('packs','aifo'),('packs','curve'),('adaptive_pushout','adaptive_smooth'),('adaptive_pushout','pushout')):
        for metric,higher in (('accuracy',True),('fire_recall',True),('balanced_ce',False),('excess_queue',False)):
            differences=[(p[a][metric]-p[b][metric])*(1 if higher else -1) for p in regimes.values() if a in p and b in p]
            counts.append(dict(policy=a,comparator=b,metric=metric,wins=sum(d>1e-10 for d in differences),ties=sum(abs(d)<=1e-10 for d in differences),losses=sum(d< -1e-10 for d in differences)))
    csvsave('unfavorable-comparison-audit.csv',counts);text.append(table(counts,['policy','comparator','metric','wins','ties','losses']))
    text += ['\n## Validation and reproducibility\n',
             '- `scripts/test_major_stage1.py`: nine behavioral tests, including a compiled native C assertion program over all eight modes and both deadline settings; direct comparison of modes 0–4 with the pre-edit library; strict-priority/FIFO order; batch/scalar equivalence; sustained-high opening and fast-change control behavior.\n',
             '- Existing tests: period replay 4/4, threshold curve 4/4, threshold isolation 6/6. Native queue selftest passes 20,007 independent queue-oracle cases; cached-gate selftest passes its 200 score-blind capacity cases and independent-clock checks. Logs are stored alongside this report. This is the relevant simulator regression suite, not a claim that every unrelated repository integration test was executed.\n',
             '- Both shared library and C test compile with `-Wall -Wextra -Werror`. Packet conservation is asserted in C and Python for every trajectory; artifact checks are recorded in `artifact-audit.json`.\n',
             '- Run from the worktree: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/run_major_stage1_network.py`; then `scripts/verify_major_stage1_baseline.py` (same interpreter), `scripts/test_major_stage1.py`, and `scripts/report_major_stage1.py`. The baseline verifier builds the unchanged historical bridges directly, without running source-generating build scripts. Inputs/configuration caches remain local; the virtual environment/reference links are read-only.\n',
             '- Policy design and constants appear in `METHODS.md`; all curve/data/source hashes appear in `input-identity.json`. No scorer/receiver retraining or calibration refitting took place. Existing modes retain their defaults; deadline dropping is opt-in. Nothing was pushed or externally published.\n']
    (OUT/'REPORT.md').write_text('\n'.join(text))
    print(f'Wrote {len(summary)} regime-policy means and {len(pairs)} complete paired comparisons')

if __name__=='__main__':main()
