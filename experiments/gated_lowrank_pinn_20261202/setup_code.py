"""Vendor the previous audited batch generator and training loop transparently."""
from pathlib import Path
p=Path(__file__).resolve().parent
old=(p.parent/'regional_momentum_20261202/train.py').read_text()
s=old[:old.index('\ndef smoke(')]+old[old.index('\ndef fit_pair('):old.index('\ndef main(')]
s=s.replace('from regions import masks,momentum_weights,wake_gate','from regions import masks\nfrom model import build')
s=s.replace('w=momentum_weights(fq,strength)','w=torch.ones(len(fq),device=fq.device)')
s=s.replace("[('uniform',0.),('wake_weighted',3.)]","[('uniform',0.),('gated',0.)]")
s=s.replace("model=MBPINN([[-1.5,-1.5,interval[0]],[6,1.5,interval[1]]]).to(device)","model=build(label,[[-1.5,-1.5,interval[0]],[6,1.5,interval[1]]]).to(device)")
s=s.replace("for p in model.parameters())).hexdigest()","for p in (model.base.parameters() if label=='gated' else model.parameters()))).hexdigest()")
s=s.replace("config=cfg)","config=cfg,variant=label)")
# The single-worker path returns before legacy pair-only checks.
s=s[:s.index("    a=json.loads((budget/'uniform/batch_hashes.json')")]
s=s.replace("devrows.append(dict(total_update=", "csvwrite(out/'losses.csv',rows)\n                        devrows.append(dict(total_update=")
(p/'train.py').write_text(s)

# Reuse evaluation functions; route through the new masks and model loader.
e=(p.parent/'regional_momentum_20261202/evaluation.py').read_text()
e=e[:e.index('\ndef baseline_map():')]
e=e.replace('from regions import masks,upstream_gate','from regions import masks\nfrom model import build')
e=e.replace("m=MBPINN(ck['bounds'])","m=build(ck.get('variant','uniform'),ck['bounds'])")
(p/'evaluation.py').write_text(e)
