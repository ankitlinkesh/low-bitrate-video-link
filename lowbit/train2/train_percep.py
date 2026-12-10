# Perceptual + adversarial fine-tune, starting from the L1 fine-tuned compact model.
# Loss = 1.0*L1 + 1.0*LPIPS(vgg) + 0.05*GAN (small PatchGAN, hinge), all on downscale2x(model(LR)) vs clean HR, like before.
# Same train/held-out split as train.py (train aerial 0-479, football 0-89; held out aerial 500-589, football 100-140).
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, spandrel, lpips
HERE = os.path.dirname(os.path.abspath(__file__)); STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
LB = r".\lowbit\models"; BASE = LB + r"\finetuned_vp8_x4v3.pth"; OUT = LB + r"\finetuned_percep_x4v3.pth"
BR = (30, 45, 60, 90); dev = "cuda"; P, B = 64, 16; WL1, WP, WG = 1.0, 1.0, 0.05
torch.manual_seed(0); rng = np.random.RandomState(1)
D = {n: {"hr": np.load(os.path.join(HERE, f"{n}_hr.npy")), **{kb: np.load(os.path.join(HERE, f"{n}_lr_{kb}k.npy")) for kb in BR}} for n in ("aerial", "football")}
TRAIN = {"aerial": range(0, 480), "football": range(0, 90)}
net = spandrel.ModelLoader().load_from_file(BASE).model.to(dev).train()
sn = nn.utils.spectral_norm
disc = nn.Sequential(sn(nn.Conv2d(3, 64, 3, 1, 1)), nn.LeakyReLU(.2, True), sn(nn.Conv2d(64, 64, 4, 2, 1)), nn.LeakyReLU(.2, True),
                     sn(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(.2, True), sn(nn.Conv2d(128, 128, 3, 1, 1)), nn.LeakyReLU(.2, True), sn(nn.Conv2d(128, 1, 3, 1, 1))).to(dev)
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()
for p in lp.parameters(): p.requires_grad_(False)
og = torch.optim.Adam(net.parameters(), lr=5e-5, betas=(0.9, 0.99)); od = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.99))
sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, STEPS, eta_min=5e-6)
tt = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1])).permute(2, 0, 1).float() / 255
def sample():
    n = "football" if rng.rand() < 0.5 else "aerial"; i = int(rng.choice(TRAIN[n])); kb = BR[rng.randint(4)]
    lr, hr = D[n][kb][i], D[n]["hr"][i]; h, w = lr.shape[:2]; best = None
    for _ in range(6):
        y, x = rng.randint(0, h - P + 1), rng.randint(0, w - P + 1); s = hr[2*y:2*y+2*P, 2*x:2*x+2*P].std()
        if best is None or s > best[0]: best = (s, y, x)
    _, y, x = best; a, b = lr[y:y+P, x:x+P], hr[2*y:2*y+2*P, 2*x:2*x+2*P]
    if rng.rand() < .5: a, b = a[:, ::-1], b[:, ::-1]
    if rng.rand() < .5: a, b = a[::-1], b[::-1]
    k = rng.randint(4); return tt(np.rot90(a, k)), tt(np.rot90(b, k))
log = open(os.path.join(HERE, "train_percep.log"), "a"); t0 = time.time()
def say(s): print(s, flush=True); log.write(s + "\n"); log.flush()
say("perceptual fine-tune: steps %d batch %d patch %d weights L1 %.2f LPIPS %.2f GAN %.2f" % (STEPS, B, P, WL1, WP, WG))
for step in range(1, STEPS + 1):
    xs, ys = zip(*[sample() for _ in range(B)]); x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): o = net(x)
    o = F.avg_pool2d(o.float(), 2)
    # discriminator (hinge)
    ld = F.relu(1 - disc(y)).mean() + F.relu(1 + disc(o.detach().clamp(0, 1))).mean()
    od.zero_grad(set_to_none=True); ld.backward(); od.step()
    l1 = F.l1_loss(o, y); lpv = lp(o.clamp(0, 1) * 2 - 1, y * 2 - 1).mean(); gan = -disc(o.clamp(0, 1)).mean()
    loss = WL1 * l1 + WP * lpv + WG * gan
    og.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); og.step(); sg.step()
    if step % 100 == 0: say("step %5d L1 %.4f LPIPS %.4f GAN %.3f Dloss %.3f  %.1f steps/s" % (step, l1.item(), lpv.item(), gan.item(), ld.item(), step / (time.time() - t0)))
    if step % 1000 == 0: torch.save({"params": net.state_dict()}, OUT)
torch.save({"params": net.state_dict()}, OUT); say("saved " + OUT + "   TRAIN DONE")
