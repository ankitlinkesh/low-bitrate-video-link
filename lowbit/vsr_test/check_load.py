import sys, torch; sys.path.insert(0, sys.argv[1]); import vsr_models as V
for n in ("basicvsrpp", "realbasicvsr"):
    m = V.load(n, sys.argv[1] + "/weights"); print(n, "loaded strict OK, params %.2f M" % (sum(p.numel() for p in m.parameters()) / 1e6))
    x = torch.rand(1, 4, 3, 64, 96).cuda(); m = m.cuda()
    with torch.no_grad(): y = m(x)
    print("   output", tuple(y.shape), "finite:", bool(torch.isfinite(y).all()), "VRAM MB", round(torch.cuda.max_memory_allocated() / 1e6))
