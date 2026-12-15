#!/usr/bin/env python3
"""Frozen-model, paired C single-egress experiments. No NIC/network orchestration.
All generated artifacts are local. See stage1_network/METHODS.md for definitions.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/major-revision/stage1_network'
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUT/'config'))
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'config/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,ctypes as C,csv,hashlib,itertools,json,subprocess,time
import numpy as np
import torch
from fire_occlusion_experiment import data,metrics,digest
from fire_occlusion_models import teacher_model,logits
from train_mask_aware_receiver import black_fill,ce
BASE=ROOT/'reference/results/issue-1'
PILOT=BASE/'fire-occlusion-pilot-20261005-v1'
MODEL=BASE/'tile-node-native-bnn-20261006-v2/artifacts/fire-tile-bnn.bin'
CURVES=BASE/'tile-threshold-curve-20261008-v2/artifacts'
POLICIES=('ordinary','fixed','curve','adaptive_smooth','aifo','packs','pushout','adaptive_pushout')
MODES=dict(curve=0,fixed=1,ordinary=2,pushout=3,aifo=4,packs=5,adaptive_smooth=6,adaptive_pushout=7)
RATES=(2500000,1000000,500000,200000,2500000)
STAT_KEYS=('offered','threshold_drops','transmitted','pending','incoming_drops','random_evictions','score_evictions','resize_drops','nonfull_threshold_drops')

def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def csvsave(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

class Replay:
    """Singleton C ABI. pr_reset clears trajectory state, options set per call."""
    def __init__(self,path=ROOT/'build/node_period_replay.so'):
        l=self.l=C.CDLL(str(path));u=C.c_uint64;p=C.c_void_p
        l.pr_reset.argtypes=[C.c_uint,p,u,u,C.c_int,C.c_uint16,p,p]
        l.pr_offer.argtypes=[C.c_uint,C.c_uint,C.c_uint16,u]
        l.pr_physical.argtypes=[u,u];l.pr_control.argtypes=[u]
        l.pr_observe.argtypes=[u,p];l.pr_finish.argtypes=[u,p,p,p,p,p,p]
        if hasattr(l,'pr_run'):
            l.pr_run.argtypes=[C.c_uint,p,p,C.c_uint,p,p,C.c_uint,p,p]
            l.pr_control_observation.argtypes=[u,u];l.pr_queue_override.argtypes=[u]
            l.pr_deadline_drop.argtypes=[C.c_int];l.pr_extra.argtypes=[p]
    def reset(self,n,mode,seed=10001,queue=0,rate=2500000,curve=None,drop=0):
        self.n=n;self.starts=np.arange(n,dtype=np.uint64)*10**9
        curve=curve or dict(capacities=[200000,500000,1000000,2500000],thresholds=[850,750,500,0])
        logs=np.log2(np.asarray(curve['capacities'],np.float64));tau=np.asarray(curve['thresholds'],np.uint16)
        if hasattr(self.l,'pr_deadline_drop'):self.l.pr_deadline_drop(drop)
        self.l.pr_queue_override(queue)
        self.l.pr_reset(n,self.starts.ctypes.data,rate,seed,mode,750,logs.ctypes.data,tau.ctypes.data)
    def finish(self,finish):
        shape=(self.n,256);mask=np.zeros(shape,np.uint8);rx=np.zeros(shape,np.uint64);wait=rx.copy();why=mask.copy()
        stats=np.zeros(9,np.uint64);pressure=C.c_double();extra=np.zeros(1,np.uint64)
        self.l.pr_finish(finish,mask.ctypes.data,rx.ctypes.data,wait.ctypes.data,why.ctypes.data,stats.ctypes.data,C.byref(pressure))
        if hasattr(self.l,'pr_extra'):self.l.pr_extra(extra.ctypes.data)
        assert int(stats[0])==sum(int(stats[i]) for i in range(1,8))+int(extra[0])
        assert np.array_equal(mask,(rx>0)&(rx<=self.starts[:,None]+10**9))
        return dict(masks=mask,rx_ns=rx,queue_wait_ns=wait,reason=why,stats=stats,deadline_drops=extra[0],pressure=pressure.value)
    def run(self,scores,costs,row,physical):
        n=len(scores);mode=MODES[row['policy']];curve=json.loads((CURVES/f'curve-{row["curve_seed"]}.json').read_text())
        self.reset(n,mode,row['seed'],row.get('queue_bytes',0),int(physical[1][0]),curve,row.get('deadline_drop',0))
        releases=self.starts[:,None]+np.arange(256,dtype=np.uint64)*1000000
        cumulative=np.cumsum(np.zeros_like(costs) if mode==2 else costs,dtype=np.uint64).ravel()
        # Single serial scorer: ready_i = max(release_i, ready_(i-1)) + cost_i.
        previous=np.r_[np.uint64(0),cumulative[:-1]]
        ready=cumulative+np.maximum.accumulate(releases.ravel().astype(np.int64)-previous.astype(np.int64)).astype(np.uint64)
        finish=n*10**9;pt,pr=physical
        ct=np.arange(17000000,finish+1,200000000,dtype=np.uint64) if mode in (0,6,7) else np.zeros(0,np.uint64)
        lag=row.get('lag_ms',0)*1000000
        ix=np.searchsorted(pt,np.maximum(0,ct.astype(np.int64)-lag),side='right')-1
        obs=pr[ix].astype(np.float64)
        sigma=row.get('sigma',0.)
        if sigma:obs*=np.exp(np.random.default_rng(row['seed']+941).normal(-sigma*sigma/2,sigma,len(obs)))
        obs=np.maximum(1,np.rint(obs)).astype(np.uint64)
        self.l.pr_run(scores.size,ready.ctypes.data,scores.ctypes.data,len(pt),pt.ctypes.data,pr.ctypes.data,len(ct),ct.ctypes.data,obs.ctypes.data)
        a=self.finish(finish)
        tx=a['rx_ns']>0;on=a['masks'].astype(bool);late=tx&~on;total=scores.size
        def latency(x,mask):
            return (float(x[mask].mean()/1e6),float(np.quantile(x[mask],.95)/1e6)) if mask.any() else (None,None)
        qw=latency(a['queue_wait_ns'],tx)
        # Source tile release -> every transmitted RX (including late), includes scorer queue/service + egress wait + propagation.
        e2e=latency(a['rx_ns'].astype(np.int64)-releases.astype(np.int64),tx)
        decision=latency(ready.reshape(n,256)-releases,np.ones_like(on))
        summary={**dict(zip(STAT_KEYS,map(int,a['stats']))),
            'deadline_drops':int(a['deadline_drops']),'delivery_pct':100*float(on.mean()),'wire_tx_pct':100*float(tx.mean()),
            'late_pct':100*float(late.mean()),'deadline_drop_pct':100*int(a['deadline_drops'])/total,
            'queue_wait_mean_ms':qw[0],'queue_wait_p95_ms':qw[1],
            'e2e_delay_mean_ms':e2e[0],'e2e_delay_p95_ms':e2e[1],
            'decision_delay_mean_ms':decision[0],'decision_delay_p95_ms':decision[1],
            'excess_queue':a['pressure']/.75,'excess_queue_seconds':a['pressure'],
            'zero_receive_images':int((on.sum(1)==0).sum()),'packet_conservation':True}
        return a,summary

def regular_trace(n,dwell=4000,rates=RATES,phase=127):
    finish=n*10**9
    pt=np.r_[np.uint64(0),np.arange(phase*1000000,finish+1,dwell*1000000,dtype=np.uint64)]
    pr=np.asarray([rates[0]]+[rates[i%len(rates)] for i in range(1,len(pt))],np.uint64)
    return pt,pr

def make_profile(images,ids):
    from sdn_gray_flow import encode_rgb_tiles
    from train_node_q import encapsulate
    lib=C.CDLL(str(ROOT/'build/major_native_score.so'));p=C.c_void_p
    lib.nq_score.argtypes=[C.c_char_p,C.c_uint64,p,C.c_uint,C.c_uint,p,p]
    scores=np.empty((len(ids),256),np.uint16);costs=np.empty_like(scores,dtype=np.uint64)
    kernel=None
    for j,i in enumerate(ids):
        frames=np.array([encapsulate(x) for x in encode_rgb_tiles(1,int(i)+1,images[i].tobytes(),256,256)])
        assert frames.shape==(256,974)
        kernel=lib.nq_score(os.fsencode(MODEL),1,frames.ctypes.data,256,974,scores[j].ctypes.data,costs[j].ctypes.data)
        assert kernel in (1,2)
    np.savez_compressed(OUT/'native-test-profile.npz',ids=ids,scores=scores,costs=costs)
    save('native-profile-metadata.json',dict(kernel=kernel,calls=int(scores.size),frames_bytes=974,
        model_sha256=digest(MODEL),mean_ns=float(costs.mean()),p95_ns=float(np.quantile(costs,.95)),
        cost_scope='CLOCK_MONOTONIC around node_tile_score_frame: C frame decode + native infer; Python/frame construction excluded',
        costs_are_new_host_measurements=True))
    return scores,costs

def starlink_trace(n):
    from datetime import datetime
    path=OUT/'starlink-source-iperf.csv'
    if not path.exists():
        import requests
        response=requests.get('https://raw.githubusercontent.com/sys-uos/Starlink-on-the-Road/main/data/iperf.csv',timeout=30)
        response.raise_for_status();path.write_bytes(response.content)
    rows=list(csv.DictReader(path.open()))
    # Longest chronological contiguous one-second run, same protocol/server.
    groups=[];group=[];last=None;config=None
    for r in rows:
        t=datetime.fromisoformat(r['timestamp_start']);key=tuple(r[k] for k in ('server','ip_protocol','transport_protocol','priority'))
        if last is None or (t-last).total_seconds()!=1 or key!=config:
            if group:groups.append(group)
            group=[]
        group.append(r);last=t;config=key
    if group:groups.append(group)
    # Public iperf sessions are short (at most 15 contiguous seconds).
    # Stitch the first n samples of the first protocol configuration; keep
    # original timestamps in exported CSV so every compressed gap is auditable.
    first_key=tuple(rows[0][k] for k in ('server','ip_protocol','transport_protocol','priority'))
    group=[r for r in rows if tuple(r[k] for k in ('server','ip_protocol','transport_protocol','priority'))==first_key][:n]
    assert len(group)==n;raw=np.array([float(r['download_mbps']) for r in group]);assert (raw>=0).all()
    lo,hi=0.,10.
    for _ in range(80):
        mid=(lo+hi)/2
        if np.clip(raw*mid,.15,3.5).mean()<1.2:lo=mid
        else:hi=mid
    factor=(lo+hi)/2;scaled=np.clip(raw*factor,.15,3.5)
    csvsave('starlink-scaled-trace.csv',[dict(second=i,raw_timestamp=r['timestamp_start'],raw_mbps=float(raw[i]),scaled_mbps=float(scaled[i])) for i,r in enumerate(group)])
    save('starlink-provenance.json',dict(kind='scaled, stitched measured throughput; not a continuous measured capacity trace or packet capture',
        source='https://github.com/sys-uos/Starlink-on-the-Road',raw_url='https://raw.githubusercontent.com/sys-uos/Starlink-on-the-Road/main/data/iperf.csv',
        raw_sha256=digest(path),license='CC BY-SA 4.0',citation='Laniewski et al., Starlink on the Road, TMA 2024',
        selection='first n 1-second samples of first server/IP/transport/priority configuration; inter-session gaps compressed',
        available_contiguous_seconds=max(map(len,groups)),start=group[0]['timestamp_start'],end=group[-1]['timestamp_end'],
        scale_factor=factor,scaling='clip(raw_mbps * factor, 0.15, 3.5); bisection factor for mean 1.2 Mbps',
        mean_mbps=float(scaled.mean()),min_mbps=float(scaled.min()),max_mbps=float(scaled.max()),
        added_synthetic_dips=False,claim_of_periodic_handover_identification=False,
        compressed_gaps=sum((datetime.fromisoformat(group[i]['timestamp_start'])-datetime.fromisoformat(group[i-1]['timestamp_start'])).total_seconds()!=1 for i in range(1,n)),
        limitation='Measured throughput is a service-rate proxy; absolute rates rescaled. No artificial 15-second dips. Mohan raw data hosted separately via mediaTUM/rsync.',
        mohan_source='https://github.com/nitindermohan/multifaceted-starlink-performance'))
    return np.arange(n,dtype=np.uint64)*10**9,np.rint(scaled*1e6).astype(np.uint64)

class ReceiverCache:
    """Exact per-image mask memoization; batch unique views on GPU, FP32."""
    def __init__(self,images,ids,device):
        self.images=images;self.ids=ids;self.device=device;self.cache={};self.calls=0
        self.model=teacher_model().to(device).eval()
        self.model.load_state_dict(torch.load(PILOT/'artifacts/teacher.pt',weights_only=True,map_location=device)['state_dict'])
        self.model.fuse(verbose=False)
        self.gpu_images=torch.from_numpy(images[ids].transpose(0,3,1,2).copy()).to(device)
    @torch.inference_mode()
    def evaluate(self,masks):
        keys=[(int(i),np.packbits(m).tobytes()) for i,m in enumerate(masks)]
        missing=list(dict.fromkeys(k for k in keys if k not in self.cache))
        for first in range(0,len(missing),128):
            batch=missing[first:first+128];index=torch.tensor([k[0] for k in batch],device=self.device)
            bits=np.stack([np.unpackbits(np.frombuffer(k[1],np.uint8)) for k in batch])
            mask=torch.from_numpy(bits.reshape(-1,16,16)).to(self.device).repeat_interleave(16,1).repeat_interleave(16,2)
            x=self.gpu_images[index].float().mul_(1/255)*mask[:,None]
            probs=logits(self.model,x).softmax(1)[:,1].cpu().numpy()
            self.cache.update(zip(batch,map(float,probs)));self.calls+=len(batch)
        return np.asarray([self.cache[k] for k in keys],np.float32)

def matrix():
    rows=[]
    def add(exp,policies=POLICIES,**kw):
        for block,seed in enumerate((10001,10002,10003)):
            for policy in policies:rows.append(dict(experiment=exp,policy=policy,seed=seed,curve_seed=(11,22,33)[block],queue_bytes=0,deadline_drop=0,dwell_ms=4000,sigma=0.,lag_ms=0,trace='main',**kw))
    # Avoid duplicate kwargs for varied dimensions.
    def variant(exp,**kw):
        start=len(rows);add(exp)
        for r in rows[start:]:r.update(kw)
    for q in (8192,16384,32768,65536,131072,0):variant('1A',queue_bytes=q)
    variant('1A-deadline',deadline_drop=1)
    for dwell in (127,253,503,1009,2017,4000,8009):
        start=len(rows);add('1B',tuple(x for x in POLICIES if x!='adaptive_pushout'))
        for r in rows[start:]:r['dwell_ms']=dwell
    for name in ('out_of_range','starlink_measured_scaled'):variant('1C',trace=name)
    # Independent one-factor sweeps; error and lag are not conflated.
    for axis,values in (('sigma',(0.,.1,.2,.3)),('lag_ms',(0,50,200,500))):
        for value in values:
            start=len(rows);add('1D',('curve','adaptive_smooth'))
            for r in rows[start:]:r.update({axis:value,'error_axis':axis})
    start=len(rows);add('1D-controls',('fixed','aifo','packs','pushout'))
    assert len(rows)==423,len(rows)
    for i,r in enumerate(rows):r['trajectory_id']=i
    return rows

def pareto(results):
    aggregate=[];cross=[];choices=[]
    rows=[r for r in results if r['experiment']=='1A']
    for q in (0,8192,16384,32768,65536,131072):
        means={p:{k:float(np.mean([r[k] for r in rows if r['queue_bytes']==q and r['policy']==p])) for k in ('balanced_ce','excess_queue')} for p in POLICIES}
        for lam in (.1,.5,1.,2.,5.,10.,20.):
            winner=min(POLICIES,key=lambda p:means[p]['balanced_ce']+lam*means[p]['excess_queue'])
            for p,m in means.items():aggregate.append(dict(queue_bytes=q,policy=p,lambda_value=lam,J=m['balanced_ce']+lam*m['excess_queue'],winner=p==winner,**m))
        for a,b in itertools.combinations(POLICIES,2):
            den=means[a]['excess_queue']-means[b]['excess_queue']
            if abs(den)>1e-14:
                lam=(means[b]['balanced_ce']-means[a]['balanced_ce'])/den
                if lam>=0:cross.append(dict(queue_bytes=q,policy_a=a,policy_b=b,crossover_lambda=lam,on_lower_envelope=all(means[a]['balanced_ce']+lam*means[a]['excess_queue']<=m['balanced_ce']+lam*m['excess_queue']+1e-10 for m in means.values())))
        cuts=sorted({0.,*[r['crossover_lambda'] for r in cross if r['queue_bytes']==q and r['on_lower_envelope']]})
        for lo,hi in zip(cuts,cuts[1:]+[None]):
            mid=(lo+hi)/2 if hi is not None else lo+max(1,lo)
            choices.append(dict(queue_bytes=q,lambda_from=lo,lambda_until=hi,winner=min(POLICIES,key=lambda p:means[p]['balanced_ce']+mid*means[p]['excess_queue'])))
    csvsave('1E-lambda-pareto.csv',aggregate);csvsave('1E-exact-crossovers.csv',cross);save('1E-optimal-intervals.json',choices)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile-only',action='store_true');ap.add_argument('--device',default='cuda:0');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/build_period_replay.py')],cwd=ROOT,check=True)
    subprocess.run(['cc','-Iinclude','-DLF_NODE_COUNT=12','-std=gnu11','-O2','-g','-Wall','-Wextra','-Werror','-shared','-fPIC',
        'src/node_threshold_clock.c','src/node_tile_queue.c','src/node_tile_admission.c','src/node_tile_score.c',
        'src/tile_bnn_native.c','src/tile_filter.c','src/spp.c','-o','build/major_native_score.so','-lm'],cwd=ROOT,check=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    _,images,active,y,splits=data(PILOT);test=splits['test'];assert len(test)==743
    path=OUT/'native-test-profile.npz'
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],test);scores=z['scores'];costs=z['costs']
    else:scores,costs=make_profile(images,test)
    if args.profile_only:return
    receiver=ReceiverCache(images,test,args.device)
    # Native integer scores, stable ties, active-tile budget, historical floor(10%).
    mask=np.zeros_like(scores,np.uint8)
    for i in range(len(test)):
        candidates=np.flatnonzero(active[test[i]])
        chosen=candidates[np.argsort(-scores[i,candidates].astype(np.int32),kind='stable')[:int(np.floor(.1*len(candidates)))]]
        mask[i,chosen]=1
    prob=receiver.evaluate(mask);top=metrics(y[test],prob)
    save('baseline-verification.json',dict(topk=dict(**top,expected_accuracy=.8533,tolerance=.002,passed=abs(top['accuracy']-.8533)<=.002,
        definition='active tiles; floor(10%); stable descending native uint16 scores; frozen YOLO'),
        frozen_main_comparison_status='pending separate original-protocol audit'))
    # Freeze formulas, parameters and source identities before new trajectories.
    rows=matrix();save('plan.json',dict(trajectories=rows,policy_tuning_on_test=False,component_only=True))
    inputs=[PILOT/'artifacts'/x for x in ('canvases.npz','samples.json','teacher.pt')]+[MODEL]+list(CURVES.glob('curve-*.json'))
    inputs+=[BASE/'tile-streaming-bnn-20261006-v1/artifacts/scores.npz',BASE/'tile-threshold-curve-20261008-v2/comparison-main.csv']
    sources=[ROOT/x for x in ('src/node_period_replay.c','src/node_tile_queue.c','src/node_tile_admission.c','include/node_aifo_reference.h','include/node_period_replay.h','scripts/run_major_stage1_network.py','scripts/build_period_replay.py')]
    save('input-identity.json',{str(p.relative_to(ROOT)):digest(p) for p in inputs+sources})
    star=starlink_trace(len(test));order=np.random.default_rng(1730).permutation(len(test));ids=test[order]
    scores=np.ascontiguousarray(scores[order]);costs=np.ascontiguousarray(costs[order])
    # Receiver cache image indices follow trajectory order from this point.
    receiver.ids=ids;receiver.gpu_images=torch.from_numpy(images[ids].transpose(0,3,1,2).copy()).to(args.device);receiver.cache={}
    traces={};replay=Replay();results=[]
    (OUT/'trajectories').mkdir(exist_ok=True)
    for j,row in enumerate(rows):
        key=(row['trace'],row['dwell_ms'])
        if key not in traces:
            traces[key]=star if row['trace']=='starlink_measured_scaled' else regular_trace(len(test),row['dwell_ms'],(100000,150000,500000,1500000,4000000,5000000) if row['trace']=='out_of_range' else RATES)
        dest=OUT/'trajectories'/f'{j:04d}.npz'
        # Every invocation regenerates trajectory outputs using this source manifest.
        a,summary=replay.run(scores,costs,row,traces[key])
        p=receiver.evaluate(a['masks']);m=metrics(y[ids],p)
        result={**row,**summary,**m,'fpr':m['false_positive_rate'],'balanced_ce':ce(y[ids],p)}
        np.savez_compressed(dest,ids=ids,probabilities=p,masks=np.packbits(a['masks'],axis=1),rx_ns=a['rx_ns'],queue_wait_ns=a['queue_wait_ns'],reason=a['reason'],stats=a['stats'],deadline_drops=a['deadline_drops'])
        results.append(result)
        if j%12==0 or j==len(rows)-1:
            save('results.json',results)
            print(json.dumps(dict(done=j+1,total=len(rows),elapsed_s=round(time.monotonic()-started,1),unique_receiver_views=receiver.calls,last=result)),flush=True)
    save('results.json',results);csvsave('results.csv',results)
    for name in sorted({r['experiment'] for r in results}):csvsave(f'{name}.csv',[r for r in results if r['experiment']==name])
    pareto(results)
    save('completion.json',dict(status='completed',trajectories=len(results),elapsed_seconds=time.monotonic()-started,device=args.device,
        gpu=torch.cuda.get_device_name(args.device),unique_receiver_views=receiver.calls,receiver_precision='FP32, fused Conv-BN, TF32 disabled',
        native_cost_source='new C frame decode + native scorer profile',actual_packet_network_run=False))

if __name__=='__main__':main()
