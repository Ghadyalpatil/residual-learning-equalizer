"""Diagnostic: which symbols does FFE+DFE get wrong, and why. Run: python -m rnc.experiments.diag_errors"""
import torch
from rnc.config import Cfg
from rnc.channels import Channel, PAM4_LEVELS
from rnc.baselines import fit_ffe_dfe, run_ffe_dfe, ffe_windows, slice_levels
G=48
for nl in (0.0,0.15):
    cfg=Cfg(); cfg.channel.nl_a=nl
    ch=Channel(cfg.channel); w,d=fit_ffe_dfe(ch,cfg.ffe,19.0)
    g=torch.Generator().manual_seed(99)
    idx,s,r=ch.make_stream(256,1000,19.0,g,G)
    y,dec=run_ffe_dfe(r,w,d,cfg.ffe)
    sl=slice(G,G+1000); tx=idx[:,sl]; rx=dec[:,sl]; ys=y[:,sl]; ss=s[:,sl]
    err=(rx!=tx); N=tx.numel()
    print(f"\n===== nl_a={nl}  SER={err.float().mean():.2e}  errors={int(err.sum())} =====")
    print("SER by TRUE level:", {int(l):f"{err[tx==k].float().mean():.2e}" for k,l in enumerate([-3,-1,1,3])})
    conf=torch.zeros(4,4,dtype=torch.long)
    for a in range(4):
        for b in range(4): conf[a,b]=((tx==a)&(rx==b)).sum()
    print("confusion (rows true -3,-1,1,3; cols decided):\n",conf.numpy())
    diff=(rx-tx).abs()[err]; print("error size |dec-true| levels:",{k:int((diff==k).sum()) for k in (1,2,3)})
    # error propagation: P(err[n] | err[n-1])
    e1=err[:,1:]; e0=err[:,:-1]
    print(f"P(err)={err.float().mean():.2e}  P(err | prev err)={(e1&e0).sum().item()/max(e0.sum().item(),1):.3f}")
    # bursts
    starts=(err[:,1:]&~err[:,:-1]).sum().item()+err[:,0].sum().item()
    print(f"error events (bursts)={starts}  mean burst length={int(err.sum())/starts:.2f}")
    # ideal feedback (true past symbols) -> no propagation
    past=torch.stack([torch.nn.functional.pad(s,(j,0))[:,:s.shape[1]] for j in range(1,6)],-1)
    yi=(ffe_windows(r,cfg.ffe)@w)-(past@d); ri=slice_levels(yi[:,sl])
    erri=(ri!=tx); print(f"IDEAL feedback SER={erri.float().mean():.2e} errors={int(erri.sum())}  -> propagation adds {int(err.sum())-int(erri.sum())} errors")
    # residual stats
    e=(ys-ss); print(f"residual y-s: std {e.std():.3f}, kurtosis {(((e-e.mean())/e.std())**4).mean():.2f} (Gaussian=3)")
    # error rate by neighbours' extremeness
    sp=torch.nn.functional.pad(ss,(1,0))[:,:1000]; sn=torch.nn.functional.pad(ss,(0,1))[:,1:]
    for name,nb in (("prev symbol",sp),("next symbol",sn)):
        print(f"SER by {name}:",{int(l):f"{err[nb==l].float().mean():.2e}" for l in (-3,-1,1,3)})
    # direction: is the error toward the neighbour-induced ISI sign? sign of residual vs sign of previous symbol
    ee=(ys-ss)[err]; print("mean residual at error samples (toward outside +/-):",f"{ee.abs().mean():.3f}", "vs all:",f"{e.abs().mean():.3f}")
    # outer levels: errors only inward. inner levels: either side
    inner=(tx==1)|(tx==2); print(f"inner-level (+/-1) share of errors: {err[inner].sum().item()/err.sum().item():.2%}  (inner share of symbols 50%)")
    # high-error-prob context: errors on ideal feedback by y distance
    print("pre-slicer |y - level| at errors, mean:",f"{(ys-PAM4_LEVELS[rx]).abs()[err].mean():.3f}")
