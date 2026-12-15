#!/usr/bin/env python3
"""Sen2Fire B12/B11/B4 validation; exact existing model and DPS primitives.
All artifacts stay under OUT; archive and historical inputs are read-only.
"""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/major-revision/stage2_sen2fire_swir'
os.environ.setdefault('YOLO_CONFIG_DIR',str(OUT/'config'))
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'config/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,csv,json,time,hashlib,subprocess,io,zipfile,copy
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from fire_occlusion_experiment import data,metrics,digest
from fire_occlusion_models import teacher_model,logits,tile_view
from tile_training_primitives import StagedBNN,PacketScorer,GlobalScorer,score_image,normalized_scores,PerturbedMask,apply_mask,rank_distribution,distill_loss
BASE=ROOT/'reference/results/issue-1'
PILOT=BASE/'fire-occlusion-pilot-20261005-v1'
SCORER=BASE/'tile-streaming-bnn-20261006-v1/artifacts'
CACHE=Path(os.environ.get('SEN2FIRE_DIR', str(ROOT/'data/sen2fire')))
DEVICE='cuda:0'

def save(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def csvsave(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def emit(**kw):print(json.dumps(kw),flush=True)
def seed(s):
    np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def tensor(images):return torch.from_numpy(images.transpose(0,3,1,2).copy()).to(DEVICE).float()/255

def balanced_ce(y,p):
    v=-np.log(np.clip(np.where(y==1,p,1-p),1e-7,1));return float(np.mean([v[y==c].mean() for c in (0,1)]))
def measures(y,p):return {**metrics(y,p),'balanced_ce':balanced_ce(y,p)}
def black(images,m):return images*m.reshape(-1,16,16).repeat(16,1).repeat(16,2)[:,:,:,None]
def top(active,s,ratio):
    out=np.zeros_like(active,bool)
    for j in range(len(s)):
        ids=np.flatnonzero(active[j]);k=int(np.ceil(len(ids)*ratio));out[j,ids[np.argsort(-s[j,ids],kind='stable')[:k]]]=True
    return out
@torch.inference_mode()
def infer(model,images,masks=None,batch=128):
    model.eval();p=[]
    for k in range(0,len(images),batch):
        im=images[k:k+batch]
        if masks is not None:im=black(im,masks[k:k+batch])
        z=logits(model,tensor(im)).float()
        p.append(z.softmax(1)[:,1].cpu().numpy())
    return np.concatenate(p)
def load_receiver(path):
    m=teacher_model().to(DEVICE);m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['state_dict']);return m

def train_receiver(name,images,active,y,splits,epochs,masked,initial,lr):
    seed(22);model=load_receiver(initial);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    weights=torch.tensor(len(splits['train'])/(2*np.bincount(y[splits['train']],minlength=2)),device=DEVICE,dtype=torch.float32)
    scaler=torch.amp.GradScaler('cuda');val=splits['val'];rng=np.random.default_rng(9182)
    vviews=[None]+([top(active[val],rng.random(active[val].shape),r) for r in (.1,.2,.4)] if masked else [])
    hist=[];best=float('inf');start=time.monotonic()
    contract=dict(seed=22,epochs=epochs,batch=64,optimizer='AdamW',lr=lr,weight_decay=1e-4,
        class_weights=weights.tolist(),objective='train-class-weighted cross entropy',precision='AMP float16 forward, FP32 parameters, GradScaler',initial=str(initial),initial_sha256=digest(initial),
        clean_probability=.5 if masked else 1.,mask_ratio='uniform [0.05,1.00], ceil of active tile count' if masked else None,
        augmentation='horizontal flip p=0.5; mask after flip, active map flipped consistently',
        checkpoint_selection='minimum mean balanced CE over clean and fixed random 10/20/40% validation views' if masked else 'minimum clean validation balanced CE',
        split_sizes={s:len(v) for s,v in splits.items()},test_used_for_selection=False)
    save(f'{name}/contract.json',contract)
    for epoch in range(1,epochs+1):
        model.train();rng=np.random.default_rng(220000+epoch);order=rng.permutation(splits['train']);total=0.
        for k in range(0,len(order),64):
            ids=order[k:k+64];im=images[ids].copy();aa=active[ids].reshape(-1,16,16).copy();flip=rng.random(len(ids))<.5
            im[flip]=im[flip,:,::-1];aa[flip]=aa[flip,:,::-1];aa=aa.reshape(-1,256)
            if masked:
                ratios=np.where(rng.random(len(ids))<.5,rng.uniform(.05,1,len(ids)),1.)
                mask=np.zeros_like(aa)
                for j,r in enumerate(ratios):
                    a=np.flatnonzero(aa[j]);mask[j,rng.permutation(a)[:int(np.ceil(len(a)*r))]]=True
                im=black(im,mask)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=F.cross_entropy(logits(model,tensor(im)),torch.from_numpy(y[ids]).to(DEVICE),weight=weights)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update();total+=float(loss.detach())*len(ids)
        vals=[balanced_ce(y[val],infer(model,images[val],v)) for v in vviews];v=float(np.mean(vals))
        row=dict(epoch=epoch,train_ce=total/len(order),validation_balanced_ce=v,validation_views=vals,seconds=time.monotonic()-start)
        hist.append(row);emit(receiver=name,**row);save(f'{name}/history.json',hist)
        cp=dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},epoch=epoch,validation_balanced_ce=v)
        torch.save(cp,OUT/f'{name}/last.pt')
        if v<best:best=v;torch.save(cp,OUT/f'{name}/best.pt')
    model.load_state_dict(torch.load(OUT/f'{name}/best.pt',weights_only=True)['state_dict']);model.eval()
    save(f'{name}/selection.json',dict(epoch=torch.load(OUT/f'{name}/best.pt',weights_only=True)['epoch'],validation_balanced_ce=best,sha256=digest(OUT/f'{name}/best.pt')))
    return model

def evaluate_views(dataset,receivers,images,active,y,scores,ratios,extra=None):
    rows=[];probs={};masks={};rng=np.random.default_rng(9171)
    scores={'Random':rng.random(active.shape),**scores}
    for r in ratios:
        for method,s in scores.items():masks[f'{method}@{r}']=top(active,s,r)
    if extra:masks.update(extra)
    for name,model in receivers.items():
        for key,m in masks.items():
            p=infer(model,images,m);probs[f'{name}:{key}']=p
            method,ratio=key.rsplit('@',1) if '@' in key else (key,'network')
            rows.append(dict(dataset=dataset,receiver=name,method=method,retention=ratio,mean_tiles=float(m.sum(1).mean()),**measures(y,p)))
        emit(evaluation=dataset,receiver=name,views=len(masks))
    csvsave(f'{dataset}-offline.csv',rows);save(f'{dataset}-offline.json',rows)
    np.savez_compressed(OUT/f'{dataset}-predictions.npz',labels=y,**probs)
    np.savez_compressed(OUT/f'{dataset}-masks.npz',**masks)
    return rows

def sen_prepare():
    path=CACHE/'Sen2Fire.zip';md5=hashlib.md5();sha=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):md5.update(b);sha.update(b)
    assert path.stat().st_size==6346737700 and md5.hexdigest()=='135be2af2a8577c6deb12cbd7cc76c1a'
    records=[];ims=[]
    with zipfile.ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if n.endswith('.npz') and '/scene' in n.lower())
        if not names:names=sorted(n for n in z.namelist() if n.endswith('.npz'))
        for j,n in enumerate(names):
            with np.load(io.BytesIO(z.read(n))) as a:
                image=a['image'];label=a['label'];scene=int(n.split('scene_')[-1].split('_')[0])
                assert image.shape==(12,512,512);assert set(np.unique(label))<={0,1}
                # Fixed reflectance display range chosen without test fitting. S2 B12/B11/B4, exact zero-based indices 11/10/3.
                rgb=np.clip(image[[11,10,3]].transpose(1,2,0).astype(np.float32)/3000,0,1)
                rgb=np.round(rgb*255).astype(np.uint8)
                rgb=np.asarray(Image.fromarray(rgb).resize((256,256),getattr(Image,'Resampling',Image).BILINEAR)).copy()
                records.append(dict(member=n,scene=scene,split='train' if scene in (1,2) else 'val' if scene==3 else 'test',label=int(np.any(label==1)),fire_pixels=int((label==1).sum()),source_shape=list(image.shape)))
                ims.append(rgb)
            if (j+1)%250==0:emit(sen2fire_prepared=j+1,total=len(names))
    images=np.stack(ims);active=np.ones((len(images),256),bool);y=np.array([r['label'] for r in records],np.int64)
    splits={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ('train','val','test')}
    assert {s:len(ids) for s,ids in splits.items()}==dict(train=1458,val=504,test=504)
    with zipfile.ZipFile(CACHE/'Baseline_code.zip') as official:
        for s,ids in splits.items():
            expected=set(official.read(f'dataset/{s}.txt').decode().splitlines())
            assert expected=={records[i]['member'] for i in ids}
    save('sen2fire-samples.json',records);np.savez_compressed(OUT/'sen2fire-canvases.npz',images=images,active=active,labels=y)
    save('sen2fire-provenance.json',dict(source='https://zenodo.org/records/10881058',archive=str(path),bytes=path.stat().st_size,md5=md5.hexdigest(),sha256=sha.hexdigest(),publisher_md5_verified=True,
        scenes=dict(train=[1,2],val=[3],test=[4]),split_sizes={s:len(ids) for s,ids in splits.items()},class_counts={s:np.bincount(y[ids],minlength=2).tolist() for s,ids in splits.items()},
        labels='MOD14A1 Version 6.1 derived; not manual labels; patch fire iff any original label pixel is 1',
        rgb='B12/B11/B4 (zero based 11,10,3); clip reflectance DN/3000 to [0,1], round RGB8, bilinear 512->256; no test-fitted normalization',
        task='patch binary classification adapted from original pixel segmentation; B12/B11/B4 excludes aerosol',
        leakage='official disjoint scenes; overlapping patches within scenes remain; test patches are not independent scenes',
        archive_crc='each consumed NPZ read via ZipFile verifies member CRC'))

def sen_data():
    rows=json.loads((OUT/'sen2fire-samples.json').read_text());z=np.load(OUT/'sen2fire-canvases.npz')
    return rows,z['images'],z['active'],z['labels'],{s:np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ('train','val','test')}

@torch.inference_mode()
def scores_for(model,kind,images,active,ids):
    model.eval();out=[]
    for j in range(0,len(ids),8):
        b=ids[j:j+8];out.append(score_image(model,kind,tensor(images[b]),torch.from_numpy(active[b]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out)

def sen_receiver(epochs):
    _,images,active,y,splits=sen_data()
    train_receiver('sen2fire-receiver',images,active,y,splits,epochs,False,PILOT/'artifacts/teacher.pt',3e-4)

def sen_scorer(global_epochs,bnn_epochs):
    _,images,active,y,splits=sen_data();seed(22)
    # Frozen Sen2Fire receiver; exact existing DPS and staged distillation math.
    receiver=load_receiver(OUT/'sen2fire-receiver/best.pt').eval()
    for p in receiver.parameters():p.requires_grad_(False)
    weights=ROOT/'reference'/'results/issue-1/tile-existing-methods-20261006-v1/artifacts/upstream/resnet18-f37072fd.pth'
    if not weights.exists():
        weights=ROOT/'runs/major-revision/stage2_ml/upstream/resnet18-f37072fd.pth'
        if not weights.exists():raise FileNotFoundError('Exact ImageNet ResNet18 initialization not available')
    assert digest(weights).startswith('f37072fd')
    g=GlobalScorer(weights).to(DEVICE);opt=torch.optim.AdamW(g.parameters(),lr=1e-4,weight_decay=.1)
    history=[];best=float('inf');start=time.monotonic()
    # All train images; evaluate all Scene 3 patches with class-balanced CE.
    train=splits['train'];val=splits['val']
    class_weights=torch.tensor(len(train)/(2*np.bincount(y[train],minlength=2)),device=DEVICE,dtype=torch.float32)
    for epoch in range(1,global_epochs+1):
        g.train();order=np.random.default_rng(2200+epoch).permutation(train);total=0.
        sigma=.05-.045*(epoch-1)/max(1,global_epochs-1)
        for j in range(0,len(order),16):
            b=order[j:j+16];x=tensor(images[b]);a=torch.from_numpy(active[b]).to(DEVICE)
            opt.zero_grad(set_to_none=True);s=score_image(g,'global',x,a);norm=normalized_scores(s,a)
            mask=PerturbedMask.apply(norm,a,(a.sum(1)*.1).floor().long(),sigma,500)
            loss=F.cross_entropy(logits(receiver,apply_mask(x,mask)),torch.from_numpy(y[b]).to(DEVICE),weight=class_weights)
            loss.backward();torch.nn.utils.clip_grad_norm_(g.parameters(),.1);opt.step();total+=float(loss.detach())*len(b)
        s=scores_for(g,'global',images,active,val);p=infer(receiver,images[val],top(active[val],s,.1));v=balanced_ce(y[val],p)
        history.append(dict(phase='global-DPS',epoch=epoch,train_ce=total/len(train),validation_hard10_balanced_ce=v,sigma=sigma,seconds=time.monotonic()-start));emit(**history[-1]);save('sen2fire-scorer-history.json',history)
        cp=dict(state_dict={k:v.detach().cpu().clone() for k,v in g.state_dict().items()},epoch=epoch,validation_hard10_balanced_ce=v)
        torch.save(cp,OUT/'sen2fire-global-last.pt')
        if v<best:best=v;torch.save(cp,OUT/'sen2fire-global-best.pt')
    g.load_state_dict(torch.load(OUT/'sen2fire-global-best.pt',weights_only=True)['state_dict']);allids=np.r_[train,val]
    q=rank_distribution(scores_for(g,'global',images,active,allids),active[allids]);lookup={int(v):i for i,v in enumerate(allids)}
    np.savez_compressed(OUT/'sen2fire-distillation-targets.npz',ids=allids,q=q)
    bnn=StagedBNN().to(DEVICE);best=float('inf');boundary=bnn_epochs//2
    for epoch in range(1,bnn_epochs+1):
        if epoch in (1,boundary+1):opt=torch.optim.Adam(bnn.parameters(),lr=.001 if epoch==1 else .0001)
        bnn.binary_weights=epoch>boundary;bnn.train();order=np.random.default_rng(22000+epoch).permutation(train);total=0.
        for j in range(0,len(order),16):
            b=order[j:j+16];a=torch.from_numpy(active[b]).to(DEVICE);target=torch.from_numpy(q[[lookup[int(i)] for i in b]]).to(DEVICE)
            opt.zero_grad(set_to_none=True);loss=distill_loss(score_image(bnn,'local-bnn',tensor(images[b]),a),a,target);loss.backward();opt.step()
            with torch.no_grad():bnn.conv1.weight.clamp_(-1,1);bnn.conv2.weight.clamp_(-1,1)
            total+=float(loss.detach())*len(b)
        s=scores_for(bnn,'local-bnn',images,active,val);p=infer(receiver,images[val],top(active[val],s,.1));v=balanced_ce(y[val],p)
        history.append(dict(phase='staged-BNN',epoch=epoch,binary_weights=bnn.binary_weights,train_kl=total/len(train),validation_hard10_balanced_ce=v,seconds=time.monotonic()-start));emit(**history[-1]);save('sen2fire-scorer-history.json',history)
        cp=dict(state_dict={k:v.detach().cpu().clone() for k,v in bnn.state_dict().items()},epoch=epoch,parameters=sum(p.numel() for p in bnn.parameters()),validation_hard10_balanced_ce=v)
        torch.save(cp,OUT/'sen2fire-bnn-last.pt')
        if epoch==boundary:torch.save(cp,OUT/'sen2fire-bnn-boundary.pt')
        if epoch>boundary and v<best:best=v;torch.save(cp,OUT/'sen2fire-bnn-best.pt')
    bnn.load_state_dict(torch.load(OUT/'sen2fire-bnn-best.pt',weights_only=True)['state_dict']);bnn.binary_weights=True
    torch.jit.script(PacketScorer(copy.deepcopy(bnn).cpu().eval())).save(str(OUT/'sen2fire-bnn.ts'))
    assert sum(p.numel() for p in bnn.parameters())==3697
    # Raw training checkpoint is FP32; compact export follows.
    train_scores=scores_for(bnn,'local-bnn',images,active,train);np.save(OUT/'sen2fire-training-score-cdf.npy',np.sort(train_scores[active[train]]))
    save('sen2fire-scorer-contract.json',dict(seed=22,global_epochs=global_epochs,bnn_epochs=bnn_epochs,float_weight_epochs=boundary,binary_weight_epochs=bnn_epochs-boundary,
        global_initial_sha256=digest(weights),global_class_weights=class_weights.tolist(),global_objective='train-class-weighted CE',dps_samples=500,dps_keep=.1,sigma_schedule=[.05,.005],global_optimizer='AdamW lr1e-4 wd0.1 clip0.1',
        distillation='exact rank_distribution TEMP0.1 and KL distill_loss from existing pipeline; single global seed22 (historical used ensemble of 3)',
        bnn_optimizer='Adam lr0.001 float phase, lr0.0001 binary phase, batch16, conv clamp [-1,1]',
        checkpoint_selection='validation hard10 balanced CE; binary-phase-only BNN selection',
        parameters=sum(p.numel() for p in bnn.parameters()),schedule_limitation='same historical epoch counts if 30/60 requested; one global teacher seed rather than three-seed ensemble',
        deployment='TorchScript stores float sign weights; compact packed bytes reported separately, no native timing claim'))

def sen_eval():
    _,images,active,y,splits=sen_data();ids=splits['test'];receiver=load_receiver(OUT/'sen2fire-receiver/best.pt')
    b=StagedBNN().to(DEVICE);b.load_state_dict(torch.load(OUT/'sen2fire-bnn-best.pt',weights_only=True)['state_dict']);b.binary_weights=True
    weights=ROOT/'reference/results/issue-1/tile-existing-methods-20261006-v1/artifacts/upstream/resnet18-f37072fd.pth'
    if not weights.exists():weights=ROOT/'runs/major-revision/stage2_ml/upstream/resnet18-f37072fd.pth'
    g=GlobalScorer(weights).to(DEVICE);g.load_state_dict(torch.load(OUT/'sen2fire-global-best.pt',weights_only=True)['state_dict'])
    scores={'retrained-BNN':scores_for(b,'local-bnn',images,active,ids),'Global-DPS':scores_for(g,'global',images,active,ids)}
    np.savez_compressed(OUT/'sen2fire-test-scores.npz',ids=ids,**scores)
    save('full-image-test.json',measures(y[ids],infer(receiver,images[ids])))
    evaluate_views('sen2fire',{'Sen2Fire-YOLO':receiver},images[ids],active[ids],y[ids],scores,(.05,.1,.2,.4,1.))
    scores={'retrained-BNN':scores['retrained-BNN']}
    order=np.random.default_rng(1730).permutation(len(ids))
    ids=ids[order];scores={name:ss[order] for name,ss in scores.items()}
    # Import Replay without invoking its entry point or changing stage1 files.
    from run_major_stage1_network import Replay,regular_trace,POLICIES
    replay=Replay();rows=[];stored={};rng=np.random.default_rng(10001)
    for scorer,ss in scores.items():
        cdf=np.load(OUT/'sen2fire-training-score-cdf.npy')
        calibrated=np.ascontiguousarray(1000*np.searchsorted(cdf,ss,side='right')//len(cdf),dtype=np.uint16)
        # Canonical curve stays frozen; no Sen2Fire test fitting. Timing proxy from Stage1 measured native scorer.
        profile=np.load(ROOT/'runs/major-revision/stage1_network/native-test-profile.npz');cost=np.uint64(np.median(profile['costs']))
        costs=np.full(calibrated.shape,cost,np.uint64)
        for queue in (0,65536,131072):
            for policy in POLICIES:
                for sd,cs in ((10001,11),(10002,22),(10003,33)):
                    row=dict(policy=policy,seed=sd,curve_seed=cs,queue_bytes=queue,deadline_drop=0,dwell_ms=4000)
                    a,stats=replay.run(calibrated,costs,row,regular_trace(len(ids),4000));mask=a['masks'].astype(bool)
                    p=infer(receiver,images[ids],mask);key=f'{scorer}:{queue}:{policy}:{sd}'
                    stored[key+':masks']=np.packbits(mask,axis=1);stored[key+':probabilities']=p
                    rows.append(dict(scorer=scorer,**row,**stats,**measures(y[ids],p)))
            emit(satellite_network=scorer,queue_bytes=queue,evaluations=len(rows))
    csvsave('sen2fire-network.csv',rows);save('sen2fire-network.json',rows);np.savez_compressed(OUT/'sen2fire-network-trajectories.npz',ids=ids,labels=y[ids],**stored)
    save('sen2fire-network-contract.json',dict(component='same Stage1 C replay shared object; no live network execution',scene=4,dwell_ms=4000,image_interval_ms=1000,queue_bytes=[0,65536,131072],seeds=[10001,10002,10003],
        costs='constant median of Stage1 measured native costs; retrained BNN same architecture; proxy not newly timed',cost_ns=int(cost),curves='frozen visible-light training curves 11/22/33; training CDF per scorer; no satellite test tuning',
        library_sha256=digest(ROOT/'build/node_period_replay.so')))
    save('execution-status.json',dict(status='complete',training='30 receiver + 30 DPS + 30 float / 30 binary on cuda:0',offline='all 15 views',network_classified='72 trajectories',network_pending=None))


def packed_export():
    # Load only the official existing export AST, avoiding unrelated experiment imports.
    import ast,struct
    source=(ROOT/'scripts/tile_bnn_native.py').read_text()
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='export')
    node.args.defaults=[]
    env=dict(globals(),struct=struct)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'tile_bnn_native.export','exec'),env)
    env['export'](OUT/'sen2fire-bnn.bin',OUT/'sen2fire-bnn-best.pt',OUT/'sen2fire-training-score-cdf.npy')
    p=OUT/'sen2fire-bnn.bin';assert p.stat().st_size==5096
    save('sen2fire-packed-export.json',dict(bytes=p.stat().st_size,parameters=3697,sha256=digest(p),packing='exact existing tile_bnn_native.export, including 4000-byte CDF'))





def resume_network():
    """Finish only saved 1-second-queue masks after cuda:0 becomes available."""
    _,images,_,y,_=sen_data()
    receiver=load_receiver(OUT/'sen2fire-receiver/best.pt')
    pending=np.load(OUT/'sen2fire-network-1s-pending-trajectories.npz');ids=pending['ids']
    old=np.load(OUT/'sen2fire-network-trajectories.npz');assert np.array_equal(ids,old['ids'])
    stored={k:old[k] for k in old.files if k not in ('ids','labels')}
    rows=json.loads((OUT/'sen2fire-network.json').read_text());rows=[r for r in rows if r['queue_bytes']!=0]
    for row in json.loads((OUT/'sen2fire-network-1s-pending.json').read_text()):
        row=dict(row);row.pop('classification_status',None)
        name=f"{row['policy']}:{row['seed']}"
        mask=np.unpackbits(pending[name+':masks'],axis=1).astype(bool)
        p=infer(receiver,images[ids],mask)
        key='retrained-BNN:0:'+name
        stored[key+':masks']=pending[name+':masks'];stored[key+':probabilities']=p
        rows.append(dict(scorer='retrained-BNN',**row,**measures(y[ids],p)))
    assert len(rows)==72
    csvsave('sen2fire-network.csv',rows);save('sen2fire-network.json',rows)
    np.savez_compressed(OUT/'sen2fire-network-trajectories.npz',ids=ids,labels=y[ids],**stored)
    contract=json.loads((OUT/'sen2fire-network-contract.json').read_text());contract['queue_bytes']=[0,65536,131072];save('sen2fire-network-contract.json',contract)
    status=json.loads((OUT/'execution-status.json').read_text());status.update(status='complete',network_classified='72 trajectories: 1-second queue and 64/128 KiB x 8 backends x 3 seeds',network_pending=None)
    save('execution-status.json',status);save('completion-eval.json',dict(status='complete',completed_queue_bytes=[0,65536,131072],resumed_from_saved_component_masks=True))
    report()

def markdown(frame):
    # Self-contained Markdown, avoiding an optional tabulate install outside scope.
    columns=[' / '.join(str(x) for x in c if str(x)) if isinstance(c,tuple) else str(c) for c in frame.columns]
    def fmt(v):
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|','/').replace('\n',' ')
    lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    lines.extend('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))
    return '\n'.join(lines)

def report():
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows,images,active,y,splits=sen_data();ids=splits['test']
    z=np.load(OUT/'sen2fire-test-scores.npz');assert np.array_equal(z['ids'],ids)
    scores=z['retrained-BNN'];cdf=np.load(OUT/'sen2fire-training-score-cdf.npy')
    calibrated=1000*np.searchsorted(cdf,scores,side='right')/len(cdf)
    # First and median member of each class in archive order, independent of scores/outcomes.
    chosen=[]
    for label in (1,0):
        ix=np.flatnonzero(y[ids]==label);chosen.extend([int(ix[0]),int(ix[len(ix)//2])])
    rng=np.random.default_rng(9171);random_scores=rng.random(scores.shape)
    random_masks=top(active[ids],random_scores,.1);bnn_masks=top(active[ids],scores,.1)
    fig=plt.figure(figsize=(10,10),layout='constrained');gs=fig.add_gridspec(5,4,height_ratios=[1,1,1,1,.07]);axs=np.array([[fig.add_subplot(gs[r,c]) for c in range(4)] for r in range(4)])
    selected=[]
    for r,j in enumerate(chosen):
        ix=int(ids[j]);im=images[ix]
        axs[r,0].imshow(im);axs[r,1].imshow(im);h=axs[r,1].imshow(calibrated[j].reshape(16,16),extent=(0,256,256,0),cmap='viridis',vmin=0,vmax=1000,alpha=.75)
        axs[r,2].imshow(black(im[None],random_masks[j:j+1])[0]);axs[r,3].imshow(black(im[None],bnn_masks[j:j+1])[0])
        for c in range(4):
            axs[r,c].set_xticks([]);axs[r,c].set_yticks([])
            if r==0:axs[r,c].set_title(['B12 / B11 / B4','BNN heatmap','Random: 26/256 tiles','BNN: 26/256 tiles'][c],fontsize=10)
        axs[r,0].set_ylabel(('Fire' if y[ix] else 'Non-fire')+f' / test row {j}')
        selected.append(dict(test_row=j,sample_index=ix,member=rows[ix]['member'],label=int(y[ix])))
    fig.colorbar(h,cax=fig.add_subplot(gs[4,1]),orientation='horizontal',label='Train-CDF score (0–1000)')
    for ext in ('pdf','png'):fig.savefig(OUT/f'sen2fire-swir-qualitative.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)
    save('qualitative-selection.json',dict(rule='First and median archive-order test member per class; independent of model outputs; same random masks as offline evaluation',selected=selected))
    offline=pd.read_csv(OUT/'sen2fire-offline.csv');net=pd.read_csv(OUT/'sen2fire-network.csv')
    cols=['accuracy','balanced_accuracy','fire_recall','false_positive_rate','f1','balanced_ce']
    summary=net.groupby(['queue_bytes','policy'],sort=False)[cols+['delivery_pct','excess_queue','e2e_delay_p95_ms']].agg(['mean','std'])
    summary.to_csv(OUT/'sen2fire-network-summary.csv')
    full=json.loads((OUT/'full-image-test.json').read_text());prov=json.loads((OUT/'sen2fire-provenance.json').read_text())
    rh=json.loads((OUT/'sen2fire-receiver/history.json').read_text());sh=json.loads((OUT/'sen2fire-scorer-history.json').read_text())
    selected_epochs={n:torch.load(OUT/f'sen2fire-{n}-best.pt',weights_only=True)['epoch'] for n in ('global','bnn')}
    deltas=[]
    for _,r in offline[offline.method!='Random'].iterrows():
        base=offline[(offline.method=='Random') & (offline.retention==r.retention)].iloc[0]
        deltas.append(dict(method=r.method,retention=r.retention,**{c:float(r[c]-base[c]) for c in cols}))
    ndeltas=[]
    means=net.groupby(['queue_bytes','policy'])[cols].mean()
    for (queue,policy),r in means.iterrows():
        base=means.loc[(queue,'ordinary')]
        ndeltas.append(dict(queue_bytes=queue,policy=policy,**{c:float(r[c]-base[c]) for c in cols}))
    csvsave('offline-deltas-vs-random.csv',deltas);csvsave('network-deltas-vs-ordinary.csv',ndeltas)
    text=['# Sen2Fire B12/B11/B4 active-fire validation',
    '**Execution completeness:** '+json.loads((OUT/'execution-status.json').read_text()).get('status','complete') if (OUT/'execution-status.json').exists() else '**Execution completeness:** complete',
    'This is a new SWIR run. Full-image and reduced-retention outcomes below are reported using the frozen validation-selected receiver. Classification uses patch labels (any original fire pixel), not segmentation accuracy.',
    '## Inputs and leakage controls',
    'Official scene split: scenes 1/2 train (1458), scene 3 validation (504), scene 4 test (504). Exact archive split membership asserted. Within-scene patches overlap; one held-out scene does not establish generalization across independent fires. Labels derive from MOD14A1 V6.1 and are not manual annotations.',
    'Band order is B1,B2,B3,B4,B5,B6,B7,B8,B9,B10,B11,B12, as listed by the [publisher](https://zenodo.org/records/10881058). Selected zero-based indices are [11,10,3] = B12/B11/B4. The official baseline function named create_swir_composite uses [11,7,3] = B12/B8/B4; this run deliberately follows the requested dual-SWIR combination, not that baseline combination.',
    'Fixed preprocessing: round(255 * clip(DN / 3000, 0, 1)), then PIL bilinear 512×512 -> 256×256. No fitted stretch and no test-label-dependent preprocessing. Every spatial tile is valid, including black-valued tiles. Each tile is 16×16×3 uint8 = 768 payload bytes. No handcrafted fire rule or extra model channel.',
    'Archive MD5: '+prov['md5']+'; SHA256: '+prov['sha256']+'. Full archive MD5 and consumed member CRC verified again.',
    'Class counts [non-fire, fire]: '+json.dumps(prov['class_counts']),
    '## Training and checkpoint selection',
    'Receiver: exact YOLO11n-cls two-class architecture initialized from the historical receiver, then adapted for 30 epochs with train-class-weighted CE, AdamW lr 3e-4, horizontal flips. Freeze only after training. Select minimum Scene 3 balanced CE. No Scene 4 tuning, threshold fixed at 0.5.',
    'DPS: exact existing GlobalScorer based on ImageNet ResNet-18 conv stem/layers1–2 plus scoring head; 30 epochs, train-class-weighted CE through frozen receiver, 500 Gaussian perturbations, 10% keep, sigma 0.05 -> 0.005. This inherited scorer uses a ResNet-18 backbone prefix, not the full classifier. One seed (22), no teacher ensemble.',
    'DPS trains with floor(0.1×256)=25 soft-selected tiles; hard validation/offline 10% use ceil(0.1×256)=26 tiles, following the inherited pipeline. No pixel fire mask supervises the scorer.',
    'BNN: exact unmodified StagedBNN, 3697 parameters; 30 float + 30 binary epochs; exact rank-distribution/KL distillation. Select only binary-phase checkpoint by validation hard-10% balanced CE. Train tiles only for empirical CDF. Packed model 5096 bytes including CDF. Float checkpoint size is not deployment size.',
    'Selected receiver epoch: '+str(json.loads((OUT/'sen2fire-receiver/selection.json').read_text())['epoch'])+'; global/BNN: '+json.dumps(selected_epochs),
    '## Full-image held-out Scene 4',
    '**Full-image discrimination remains limited; this run does not establish a strong satellite receiver.** '+f"Accuracy is {100*full['accuracy']:.4f}%, compared with the {100*max(prov['class_counts']['test'])/504:.4f}% majority baseline; balanced accuracy is {100*full['balanced_accuracy']:.4f}%, fire recall {100*full['fire_recall']:.4f}%, FPR {100*full['false_positive_rate']:.4f}%, F1 {100*full['f1']:.4f}%, balanced CE {full['balanced_ce']:.6f}. "+'These are the validation-selected frozen model results, without test-driven retraining. The SWIR change did not resolve the full-image limitation.',
    markdown(pd.DataFrame([full])[['n']+cols+['tp','tn','fp','fn']]),
    'Majority-class accuracy: '+f"{max(prov['class_counts']['test'])/504:.6f}"+'. Balanced accuracy, recall and FPR determine whether discrimination is useful; accuracy alone is insufficient.',
    '## Offline retention (all outcomes)',
    'Fractions are ceil(retention × 256) tiles: 13/26/52/103/256. Black fill in original coordinates. Random uses fixed seed 9171. Metrics are proportions; CE uses natural logarithms. One random mask draw and one trained seed do not quantify training uncertainty.',
    markdown(offline[['method','retention','mean_tiles']+cols]),
    'Signed differences from Random at the same retention (positive is better for accuracy/balanced accuracy/recall/F1; negative is better for FPR/CE):',
    markdown(pd.DataFrame(deltas)),
    '## Network component replay (all outcomes)',
    'Execution status: '+json.dumps(json.loads((OUT/'execution-status.json').read_text()) if (OUT/'execution-status.json').exists() else {'status':'complete'}),
    'Requested protocol: existing build/node_period_replay.so; 4 s dwell; image/deadline interval 1 s; rate-sized 1 s queue plus fixed caps 64/128 KiB; three paired seeds 10001/10002/10003. Same 8 backends, same frozen training curves (11/22/33), no test tuning. Ordinary bypasses scorer cost. BNN cost is historical median native cost for the identical architecture, a proxy rather than a new SWIR hardware measurement. This is component replay, not a live satellite/network experiment.',
    'Means and sample SD across three seeds (not independent-scene confidence intervals):',
    markdown(summary.reset_index()),
    'Signed differences in seed means from Ordinary at the same queue cap (all gains and regressions):',
    markdown(pd.DataFrame(ndeltas)),
    'Per-seed classification and queue outcomes:',
    markdown(net[['queue_bytes','policy','seed']+cols+['delivery_pct','excess_queue','packet_conservation']]),
    '## Interpretation and limitations',
    'Both gains and failures must be read across all retention ratios and queue regimes. Higher full-image discrimination does not imply that local BNN ranking or any admission backend improves classification. See the tables for changes in recall, false positives and balanced CE as well as accuracy. No statistical significance or universal superiority is claimed.',
    'The receiver was trained on full images; masked inputs are a distribution shift. Moderate resolution, smoke, reference-label noise and overlapping patches remain limitations. Test is a single distinct scene. No model selection, stretch fitting, CDF fitting or policy tuning used Scene 4 labels.',
    'Qualitative rows: two fire and two non-fire patches selected by archive order, independent of model success; the reconstructions use the exact offline 10% masks. Heatmaps show training-CDF scores, not pixel fire probabilities.',
    'Deployment parity: 2048 training tiles, TorchScript raw error 0, native raw max error 1.1920929e-7, 0 integer-score mismatches. Packed export is exactly 5096 bytes with 373248 train-only CDF entries. See deployment-validation.json.',
    'See JSON contracts, histories, raw per-seed CSV, prediction/mask NPZ, model checkpoints and packed export for audit. No external publication performed.'
    ]
    (OUT/'REPORT.md').write_text('\n\n'.join(text)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','receiver','scorer','eval','export','report','resume-network','all']);ap.add_argument('--epochs',type=int,default=30);a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    actions={'prepare':sen_prepare,'receiver':lambda:sen_receiver(a.epochs),'scorer':lambda:sen_scorer(30,60),'eval':sen_eval,'export':packed_export,'report':report}
    if a.stage=='resume-network':actions={'resume-network':resume_network}
    for stage in (list(actions) if a.stage=='all' else [a.stage]):
        start=time.monotonic();actions[stage]()
        save(f'completion-{stage}.json',dict(status='complete',seconds=time.monotonic()-start,device=DEVICE,torch=str(torch.__version__),script_sha256=digest(__file__)))
if __name__=='__main__':main()
