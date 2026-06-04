#!/usr/bin/env python3
"""Distance-to-probability inference for OneClassAIGCDetector.
Calibrate on val first, then infer on test.
P(real) = sigmoid( -alpha * (dist - beta) )
"""
import argparse, json, os, sys, numpy as np, torch
from tqdm import tqdm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from libs.core import load_config
from libs.datasets import make_dataset, make_data_loader
from libs.modeling import make_meta_arch
from libs.utils import fix_random_seed, compute_competition_metrics

def prob(d, a, b): return 1.0/(1.0+np.exp(a*(d-b)))

def extract(model, loader, dev, mx=0):
    model.eval(); vc=model.video_sad.center.cpu().numpy(); ac=model.audio_sad.center.cpu().numpy()
    sv=model.max_div_factor; recs=[]
    with torch.no_grad():
        for i,vl in enumerate(tqdm(loader,desc="Extract")):
            if mx>0 and i>=mx: break
            v=vl[0]; dur=torch.tensor([v.get("duration_sec",0.0)]).to(dev)
            T=max(v["video_feats"].shape[1],v["audio_feats"].shape[1])
            T_pad=(max(T,sv)+sv-1)//sv*sv
            vp,vm=model._pad_features([v["video_feats"]],T_pad)
            vd=model.duration_channel(vp,dur); ofv,omv=model.video_backbone(vd,vm)
            ve=model._pool_features(ofv[0],omv[0],model.video_pool)
            vz=model.video_projector(ve).detach().cpu().numpy()[0]; v_dist=float(np.sum((vz-vc)**2))
            ap,am=model._pad_features([v["audio_feats"]],T_pad)
            ad=model.duration_channel(ap,dur); ofa,oma=model.audio_backbone(ad,am)
            ae=model._pool_features(ofa[0],oma[0],model.audio_pool)
            az=model.audio_projector(ae).detach().cpu().numpy()[0]; a_dist=float(np.sum((az-ac)**2))
            recs.append({"visual_label":v["visual_label"],"audio_label":v["audio_label"],
                         "label":v.get("label",0),"v_dist":v_dist,"a_dist":a_dist})
    return recs

def calibrate(recs,mod="video"):
    lk="visual_label" if mod=="video" else "audio_label"
    dk="v_dist" if mod=="video" else "a_dist"
    ds=np.array([r[dk] for r in recs]); ls=np.array([r[lk] for r in recs])
    real=ds[ls==0]; fake=ds[ls==1]
    if len(real)==0 or len(fake)==0: return 1.0,float(np.median(ds))
    bs=np.linspace(np.median(real),np.median(fake),30)
    ab=1.0/max(float(np.std(real)),1.0)
    al=np.logspace(np.log10(ab*0.05),np.log10(ab*5),30)
    best,best_a,best_b=-1,1.0,float(np.median(ds))
    for a in al:
        for b in bs:
            pr=prob(ds,a,b); pd=(pr<0.5).astype(int)
            TP=((pd==1)&(ls==1)).sum(); TN=((pd==0)&(ls==0)).sum()
            FP=((pd==1)&(ls==0)).sum(); FN=((pd==0)&(ls==1)).sum()
            acc=(TP+TN)/len(ls); prec=TP/max(TP+FP,1); rec=TP/max(TP+FN,1)
            f1=2*prec*rec/max(prec+rec,1e-8); sc=0.5*acc+0.5*f1
            if sc>best: best,best_a,best_b=sc,float(a),float(b)
    print(f"  {mod}: alpha={best_a:.6f} beta={best_b:.1f} score={best:.4f}")
    print(f"    real med={np.median(real):.1f} fake med={np.median(fake):.1f}")
    return best_a,best_b

def run_cal(model,data_loader,dev,annotations):
    model.eval()
    print("="*50+"\\nCalibrate P(real)=sigmoid(-alpha*(dist-beta))\\n"+"="*50)
    import random
    n_per_class = 2000
    by_class = {0:[],1:[],2:[],3:[]}
    for d in annotations:
        l = d['label']
        if l in by_class and len(by_class[l]) < n_per_class:
            by_class[l].append(d)
    samples = []
    for l in range(4):
        samples.extend(by_class[l])
    random.shuffle(samples)
    print(f"Balanced calibration: {len(samples)} samples ({len(by_class[0])}xRR {len(by_class[1])}xFR {len(by_class[2])}xRF {len(by_class[3])}xFF)")

    import os as os_
    feat_dir = 'data/features'
    audio_dir = 'data/audio_features'
    recs = []
    sv = model.max_div_factor
    for item in tqdm(samples, desc="Extract"):
        vid = item['video_id']
        # video
        vp = None
        for s in ['train','val']:
            p = os_.path.join(feat_dir, s, f'{vid}.npy')
            if os_.path.exists(p): vp = p; break
        if vp is None: continue
        vf = torch.from_numpy(np.load(vp)).float().to(dev)
        if vf.ndim==1: vf=vf.unsqueeze(0)
        if vf.ndim==2 and vf.shape[1]==1024 and vf.shape[0]!=1024: vf=vf.T
        # audio
        ap = None
        for s in ['train','val']:
            p = os_.path.join(audio_dir, s, f'{vid}.npy')
            if os_.path.exists(p): ap = p; break
        af = torch.from_numpy(np.load(ap)).float().to(dev) if ap else torch.zeros(768,16)
        if af.ndim==1: af=af.unsqueeze(0)
        if af.ndim==2 and af.shape[1]==768 and af.shape[0]!=768: af=af.T
        T=max(vf.shape[1],af.shape[1])
        T_pad=min((max(T,sv)+sv-1)//sv*sv, model.max_seq_len)
        T_pad=max(T_pad, sv)
        dur=torch.tensor([item.get('duration_sec',T*0.01)]).to(dev)
        v_padded=torch.zeros(1,1024,T_pad).to(dev); v_mask=torch.zeros(1,1,T_pad).to(dev)
        Lv=min(vf.shape[1],T_pad); v_padded[0,:,:Lv]=vf[:,:Lv]; v_mask[0,:,:Lv]=1.0
        a_padded=torch.zeros(1,768,T_pad).to(dev); a_mask=torch.zeros(1,1,T_pad).to(dev)
        La=min(af.shape[1],T_pad); a_padded[0,:,:La]=af[:,:La]; a_mask[0,:,:La]=1.0
        vd=model.duration_channel(v_padded,dur); ofv,omv=model.video_backbone(vd,v_mask)
        ve=model._pool_features(ofv[0],omv[0],model.video_pool)
        vz=model.video_projector(ve).detach().cpu().numpy()[0]; v_dist=float(np.sum((vz-model.video_sad.center.cpu().numpy())**2))
        ad=model.duration_channel(a_padded,dur); ofa,oma=model.audio_backbone(ad,a_mask)
        ae=model._pool_features(ofa[0],oma[0],model.audio_pool)
        az=model.audio_projector(ae).detach().cpu().numpy()[0]; a_dist=float(np.sum((az-model.audio_sad.center.cpu().numpy())**2))
        recs.append({'visual_label':item['visual_label'],'audio_label':item['audio_label'],
                     'label':item['label'],'v_dist':float(v_dist),'a_dist':float(a_dist)})
    av,bv=calibrate(recs,'video'); aa,ba=calibrate(recs,'audio')
    av,bv=calibrate(recs,"video"); aa,ba=calibrate(recs,"audio")
    vd=np.array([r["v_dist"] for r in recs]); ad=np.array([r["a_dist"] for r in recs])
    lb=np.array([r["label"] for r in recs])
    pv=prob(vd,av,bv); pa=prob(ad,aa,ba)
    pvf,paf=1-pv,1-pa; rr,ff,fr,rf=pv*pa,pvf*paf,pvf*pa,pv*paf
    tot=rr+ff+fr+rf; probs=np.stack([rr/tot,fr/tot,rf/tot,ff/tot],axis=1)
    m=compute_competition_metrics(lb,probs)
    print(f"\nCalibrated Val: 4C={m["score_4c"]:.4f} Bin={m["score_bin"]:.4f} Final={m["final"]:.4f}")
    print(f"\n--alpha-v {av:.6f} --beta-v {bv:.1f} --alpha-a {aa:.6f} --beta-a {ba:.1f}")
    return av,bv,aa,ba

def infer(model,loader,ann,dev,out,av,bv,aa,ba):
    model.eval(); vc=model.video_sad.center.cpu().numpy(); ac=model.audio_sad.center.cpu().numpy()
    sv=model.max_div_factor; results=[]
    with torch.no_grad():
        for vl in tqdm(loader,desc="Infer"):
            v=vl[0]; dur=torch.tensor([v.get("duration_sec",0.0)]).to(dev)
            T=max(v["video_feats"].shape[1],v["audio_feats"].shape[1])
            T_pad=(max(T,sv)+sv-1)//sv*sv
            vp,vm=model._pad_features([v["video_feats"]],T_pad)
            vd=model.duration_channel(vp,dur); ofv,omv=model.video_backbone(vd,vm)
            ve=model._pool_features(ofv[0],omv[0],model.video_pool)
            vz=model.video_projector(ve).detach().cpu().numpy()[0]; v_dist=float(np.sum((vz-vc)**2))
            ap,am=model._pad_features([v["audio_feats"]],T_pad)
            ad=model.duration_channel(ap,dur); ofa,oma=model.audio_backbone(ad,am)
            ae=model._pool_features(ofa[0],oma[0],model.audio_pool)
            az=model.audio_projector(ae).detach().cpu().numpy()[0]; a_dist=float(np.sum((az-ac)**2))
            pvr=prob(v_dist,av,bv); par=prob(a_dist,aa,ba)
            if not v.get("has_audio",True): par=0.5
            pvf,paf=1-pvr,1-par; rr,ff,fr,rf=pvr*par,pvf*paf,pvf*par,pvr*paf
            t=rr+ff+fr+rf; vid=v["video_id"]
            vf=ann[vid].get("video_file",str(vid)) if vid<len(ann) else str(vid)
            results.append({"video_file":vf,"prob_real":float(rr/t),"prob_forged":float((ff+fr+rf)/t),
                           "prob_rr":float(rr/t),"prob_ff":float(ff/t),"prob_fr":float(fr/t),"prob_rf":float(rf/t)})
    os.makedirs(out,exist_ok=True)
    for fn,ks in [("binary.txt",["prob_real","prob_forged"]),
                  ("four_class.txt",["prob_rr","prob_ff","prob_fr","prob_rf"])]:
        h="video_path,0_pred,1_pred\n" if fn=="binary.txt" else "video_path,0_pred,1_pred,2_pred,3_pred\n"
        with open(os.path.join(out,fn),"w") as f:
            f.write(h)
            for r in results:
                f.write(r["video_file"]+" "+" ".join(f"{r[k]:.4f}" for k in ks)+"\n")
        print(f"  {os.path.join(out,fn)} ({len(results)} lines)")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config","-c",required=True)
    p.add_argument("--ckpt",required=True)
    p.add_argument("--calibrate",action="store_true")
    p.add_argument("--alpha-v",type=float); p.add_argument("--beta-v",type=float)
    p.add_argument("--alpha-a",type=float); p.add_argument("--beta-a",type=float)
    p.add_argument("--test-json"); p.add_argument("--val-json")
    p.add_argument("--feat-folder"); p.add_argument("--audio-feat-folder")
    p.add_argument("--output-dir","-o",default="submissions_distance")
    args=p.parse_args()
    cfg=load_config(args.config); fix_random_seed(42)
    dev=torch.device(cfg["devices"][0] if torch.cuda.is_available() else "cpu")
    model=make_meta_arch(cfg["model_name"],**cfg["model"]).to(dev)
    ckpt=torch.load(args.ckpt,map_location=dev,weights_only=False)
    model.load_state_dict(ckpt["model"],strict=False)
    print(f"Loaded epoch {ckpt.get("epoch","?")}")
    if args.calibrate:
        vj=args.val_json or cfg["dataset"].get("val_json_file","data/annotations/mvad_val.json")
        with open(vj) as f: ann=json.load(f)
        run_cal(model, None, dev, ann)
    else:
        if args.alpha_v is None: print("ERROR: --calibrate first"); sys.exit(1)
        tj=args.test_json or "data/annotations/mvad_test.json"
        with open(tj) as f: ann=json.load(f)
        ds=make_dataset(cfg["dataset_name"],False,"test",json_file=tj,
            feat_folder=args.feat_folder or cfg["dataset"]["feat_folder"],
            audio_feat_folder=args.audio_feat_folder or cfg["dataset"].get("audio_feat_folder"),
            input_dim=cfg["dataset"]["input_dim"],audio_input_dim=cfg["dataset"]["audio_input_dim"],
            num_classes=cfg["dataset"]["num_classes"],max_seq_len=cfg["dataset"]["max_seq_len"],
            downsample_rate=cfg["dataset"]["downsample_rate"],trunc_thresh=cfg["dataset"]["trunc_thresh"])
        dl=make_data_loader(ds,False,None,batch_size=1,num_workers=4)
        infer(model,dl,ann,dev,args.output_dir,args.alpha_v,args.beta_v,args.alpha_a,args.beta_a)
