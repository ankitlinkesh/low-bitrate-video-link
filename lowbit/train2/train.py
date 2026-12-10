# Fine-tune the compact Real-ESRGAN (x4) so that  downscale2x(model(damaged LR))  matches the clean HR frame.
# Train: aerial frames 0-479, football frames 0-89.  Held out and never trained on: aerial 500-589 (val), football 100-140 (test).
import os, sys, time, json, numpy as np, torch, torch.nn.functional as F, spandrel
HERE = os.path.dirname(os.path.abspath(__file__)); STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
BASE = r".\lowbit\models\realesr-general-x4v3.pth"; OUT = r".\lowbit\models\finetuned_vp8_x4v3.pth"
BR = (30, 45, 60, 90); dev = "cuda"; P, B = 64, 16
torch.manual_seed(0); rng = np.random.RandomState(0)
D = {n: {"hr": np.load(os.path.join(HERE, f"{n}_hr.npy")), **{kb: np.load(os.path.join(HERE, f"{n}_lr_{kb}k.npy")) for kb in BR}} for n in ("aerial", "football")}
TRAIN = {"aerial": range(0, 480), "football": range(0, 90)}; VAL = range(500, 590, 8)
net = spandrel.ModelLoader().load_from_file(BASE).model.to(dev).train()
opt = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.99)); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-5)
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1).float() / 255  # BGR uint8 HWC -> RGB float CHW

def sample():
    n = "football" if rng.rand() < 0.5 else "aerial"; i = int(rng.choice(TRAIN[n])); kb = BR[rng.randint(4)]
    lr, hr = D[n][kb][i], D[n]["hr"][i]; h, w = lr.shape[:2]; best = None
    for _ in range(6):  # prefer textured patches (players, lines, tree edges) over flat grass
        y, x = rng.randint(0, h - P + 1), rng.randint(0, w - P + 1); s = hr[2*y:2*y+2*P, 2*x:2*x+2*P].std()
        if best is None or s > best[0]: best = (s, y, x)
    _, y, x = best; a, b = lr[y:y+P, x:x+P], hr[2*y:2*y+2*P, 2*x:2*x+2*P]
    if rng.rand() < .5: a, b = a[:, ::-1], b[:, ::-1]
    if rng.rand() < .5: a, b = a[::-1], b[::-1]
    k = rng.randint(4); return tt(np.rot90(a, k)), tt(np.rot90(b, k))

def psnr_t(a, b): return float(10 * torch.log10(1.0 / F.mse_loss(a, b).clamp_min(1e-10)))

@torch.no_grad()
def validate():
    net.eval(); res = {}
    for kb in (30, 60):
        v = []
        for i in VAL:
            x = tt(D["aerial"][kb][i])[None].to(dev); y = tt(D["aerial"]["hr"][i])[None].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16): o = net(x).float().clamp(0, 1)
            v.append(psnr_t(F.avg_pool2d(o, 2), y))
        res[kb] = float(np.mean(v))
    net.train(); return res

log = open(os.path.join(HERE, "train.log"), "a"); t0 = time.time()
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
say("steps %d batch %d patch %d | aerial val PSNR before training (30k, 60k): %s" % (STEPS, B, P, validate()))
run = 0.0
for step in range(1, STEPS + 1):
    xs, ys = zip(*[sample() for _ in range(B)]); x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): o = net(x)
    loss = F.l1_loss(F.avg_pool2d(o.float(), 2), y)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
    if step % 100 == 0: say("step %5d loss %.4f lr %.2e  %.1f steps/s  elapsed %.0fs" % (step, run, sched.get_last_lr()[0], step / (time.time() - t0), time.time() - t0))
    if step % 1000 == 0 or step == STEPS: say("   aerial val PSNR (30k, 60k) at step %d: %s" % (step, validate()))
torch.save({"params": net.state_dict()}, OUT); say("saved " + OUT + "   TRAIN DONE")
