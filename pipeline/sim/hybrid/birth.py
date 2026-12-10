import json, sys, time, types, torch
from pathlib import Path
from pipeline.sim.hybrid import backbone as bb, beads
import pipeline.sim.hybrid.mhd_cuda as mc
d = Path('data/hybrid/crab-s1-tw')
card = json.loads((d / 'card.json').read_text()); mc.DISS_PAR = tuple(card['diss_par'])
run, dt, zoom, tag = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
flow = dict(card['flow']); [flow.__setitem__(k, float(v)) for k, v in (x.split('=') for x in sys.argv[5:])]
_t = beads._tone
beads._tone = lambda r, ref=None: _t(r, None)  # stretch per frame: brightness grows 100x during formation
a = types.SimpleNamespace(name='crab-s1-tw', zoom=zoom, run=run, watch=dt, kcool=[0.3], tag=tag)
with torch.no_grad():
    t0 = time.time(); n = 224
    sim, info = bb.make_sim(n=n, ptot=1, breg=1, r_inj_cells=n / 24, **flow)
    print('built', time.time() - t0, flush=True)
    beads.watch(a, card, info, sim, sim, d)
print('total', time.time() - t0)
