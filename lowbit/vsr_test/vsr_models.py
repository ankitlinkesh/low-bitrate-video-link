# Standalone port of BasicVSR++ / RealBasicVSR from OpenMMLab MMagic (Apache-2.0), https://github.com/open-mmlab/mmagic
# Standalone port of BasicVSR++ and RealBasicVSR (architecture follows OpenMMLab MMagic, Apache-2.0) WITHOUT mmcv/mmengine:
# deformable convolution comes from torchvision.ops.deform_conv2d. Parameter names are identical to the official checkpoints so they load with strict=True.
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.ops import deform_conv2d

def flow_warp(x, flow, padding_mode="zeros"):
    n, _, h, w = x.size()
    gy, gx = torch.meshgrid(torch.arange(0, h, device=flow.device, dtype=x.dtype), torch.arange(0, w, device=flow.device, dtype=x.dtype), indexing="ij")
    g = torch.stack((gx, gy), 2) + flow
    g = torch.stack((2.0 * g[..., 0] / max(w - 1, 1) - 1.0, 2.0 * g[..., 1] / max(h - 1, 1) - 1.0), dim=3)
    return F.grid_sample(x, g, mode="bilinear", padding_mode=padding_mode, align_corners=True)

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__(); self.conv1 = nn.Conv2d(c, c, 3, 1, 1, bias=True); self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=True); self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return x + self.conv2(self.relu(self.conv1(x)))

class ResBlocksWithInputConv(nn.Module):
    def __init__(self, cin, cout=64, n=30):
        super().__init__(); self.main = nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1, bias=True), nn.LeakyReLU(0.1, inplace=True), nn.Sequential(*[ResBlock(cout) for _ in range(n)]))
    def forward(self, x): return self.main(x)

class PixelShufflePack(nn.Module):
    def __init__(self, cin, cout, scale, k):
        super().__init__(); self.scale = scale; self.upsample_conv = nn.Conv2d(cin, cout * scale * scale, k, padding=(k - 1) // 2)
    def forward(self, x): return F.pixel_shuffle(self.upsample_conv(x), self.scale)

class ConvM(nn.Module):                      # ConvModule(conv [+ ReLU])
    def __init__(self, cin, cout, act):
        super().__init__(); self.conv = nn.Conv2d(cin, cout, 7, 1, 3); self.act = act
    def forward(self, x): x = self.conv(x); return F.relu(x) if self.act else x

class SPyNetBasic(nn.Module):
    def __init__(self):
        super().__init__(); self.basic_module = nn.Sequential(ConvM(8, 32, True), ConvM(32, 64, True), ConvM(64, 32, True), ConvM(32, 16, True), ConvM(16, 2, False))
    def forward(self, x): return self.basic_module(x)

class SPyNet(nn.Module):
    def __init__(self):
        super().__init__(); self.basic_module = nn.ModuleList([SPyNetBasic() for _ in range(6)])
        self.register_buffer("mean", torch.Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer("std", torch.Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def compute_flow(self, ref, supp):
        n, _, h, w = ref.size(); ref = [(ref - self.mean) / self.std]; supp = [(supp - self.mean) / self.std]
        for _ in range(5): ref.append(F.avg_pool2d(ref[-1], 2, 2, count_include_pad=False)); supp.append(F.avg_pool2d(supp[-1], 2, 2, count_include_pad=False))
        ref, supp = ref[::-1], supp[::-1]; flow = ref[0].new_zeros(n, 2, h // 32, w // 32)
        for lv in range(len(ref)):
            up = flow if lv == 0 else F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            flow = up + self.basic_module[lv](torch.cat([ref[lv], flow_warp(supp[lv], up.permute(0, 2, 3, 1), "border"), up], 1))
        return flow
    def forward(self, ref, supp):
        h, w = ref.shape[2:4]; wu = w if w % 32 == 0 else 32 * (w // 32 + 1); hu = h if h % 32 == 0 else 32 * (h // 32 + 1)
        ref = F.interpolate(ref, size=(hu, wu), mode="bilinear", align_corners=False); supp = F.interpolate(supp, size=(hu, wu), mode="bilinear", align_corners=False)
        flow = F.interpolate(self.compute_flow(ref, supp), size=(h, w), mode="bilinear", align_corners=False)
        flow[:, 0] *= float(w) / float(wu); flow[:, 1] *= float(h) / float(hu); return flow

class SecondOrderDeformAlign(nn.Module):
    def __init__(self, cin, cout, k=3, padding=1, deform_groups=16, max_res=10):
        super().__init__(); self.out_channels = cout; self.deform_groups = deform_groups; self.max_res = max_res; self.padding = padding
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k)); self.bias = nn.Parameter(torch.zeros(cout))
        self.conv_offset = nn.Sequential(nn.Conv2d(3 * cout + 4, cout, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(cout, cout, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
                                         nn.Conv2d(cout, cout, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(cout, 27 * deform_groups, 3, 1, 1))
    def forward(self, x, extra, f1, f2):
        out = self.conv_offset(torch.cat([extra, f1, f2], 1)); o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = self.max_res * torch.tanh(torch.cat((o1, o2), 1)); a, b = torch.chunk(offset, 2, dim=1)
        a = a + f1.flip(1).repeat(1, a.size(1) // 2, 1, 1); b = b + f2.flip(1).repeat(1, b.size(1) // 2, 1, 1)
        return deform_conv2d(x, torch.cat([a, b], 1), self.weight, self.bias, padding=(self.padding, self.padding), mask=torch.sigmoid(mask))

class BasicVSRPlusPlus(nn.Module):
    def __init__(self, mid=64, nblocks=7, max_res=10):
        super().__init__(); self.mid = mid; self.spynet = SPyNet(); self.feat_extract = ResBlocksWithInputConv(3, mid, 5)
        self.deform_align = nn.ModuleDict(); self.backbone = nn.ModuleDict()
        for i, m in enumerate(["backward_1", "forward_1", "backward_2", "forward_2"]):
            self.deform_align[m] = SecondOrderDeformAlign(2 * mid, mid, 3, 1, 16, max_res); self.backbone[m] = ResBlocksWithInputConv((2 + i) * mid, mid, nblocks)
        self.reconstruction = ResBlocksWithInputConv(5 * mid, mid, 5); self.upsample1 = PixelShufflePack(mid, mid, 2, 3); self.upsample2 = PixelShufflePack(mid, 64, 2, 3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1); self.conv_last = nn.Conv2d(64, 3, 3, 1, 1); self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=True)
    def propagate(self, feats, flows, name):
        n, t, _, h, w = flows.size(); frame_idx = list(range(0, t + 1)); flow_idx = list(range(-1, t)); mapping = list(range(0, len(feats["spatial"]))); mapping += mapping[::-1]
        if "backward" in name: frame_idx = frame_idx[::-1]; flow_idx = frame_idx
        prop = flows.new_zeros(n, self.mid, h, w)
        for i, idx in enumerate(frame_idx):
            cur = feats["spatial"][mapping[idx]]
            if i > 0:
                f1 = flows[:, flow_idx[i]]; c1 = flow_warp(prop, f1.permute(0, 2, 3, 1)); n2 = torch.zeros_like(prop); f2 = torch.zeros_like(f1); c2 = torch.zeros_like(c1)
                if i > 1:
                    n2 = feats[name][-2]; f2 = flows[:, flow_idx[i - 1]]; f2 = f1 + flow_warp(f2, f1.permute(0, 2, 3, 1)); c2 = flow_warp(n2, f2.permute(0, 2, 3, 1))
                prop = self.deform_align[name](torch.cat([prop, n2], 1), torch.cat([c1, cur, c2], 1), f1, f2)
            feat = torch.cat([cur] + [feats[k][idx] for k in feats if k not in ["spatial", name]] + [prop], 1)
            prop = prop + self.backbone[name](feat); feats[name].append(prop)
        if "backward" in name: feats[name] = feats[name][::-1]
        return feats
    def forward(self, lqs):                                  # (n, t, 3, h, w) in [0,1] -> (n, t, 3, 4h, 4w)
        n, t, c, h, w = lqs.size(); f = self.feat_extract(lqs.reshape(-1, c, h, w)); f = f.view(n, t, -1, h, w); feats = {"spatial": [f[:, i] for i in range(t)]}
        a, b = lqs[:, :-1].reshape(-1, c, h, w), lqs[:, 1:].reshape(-1, c, h, w)
        fb = self.spynet(a, b).view(n, t - 1, 2, h, w); ff = self.spynet(b, a).view(n, t - 1, 2, h, w)
        for it in (1, 2):
            for d in ("backward", "forward"):
                m = "%s_%d" % (d, it); feats[m] = []; feats = self.propagate(feats, fb if d == "backward" else ff, m)
        outs = []; mapping = list(range(0, len(feats["spatial"]))); mapping += mapping[::-1]
        for i in range(t):
            hr = [feats[k].pop(0) for k in feats if k != "spatial"]; hr.insert(0, feats["spatial"][mapping[i]]); hr = self.reconstruction(torch.cat(hr, 1))
            hr = self.lrelu(self.upsample1(hr)); hr = self.lrelu(self.upsample2(hr)); hr = self.lrelu(self.conv_hr(hr)); hr = self.conv_last(hr); hr = hr + self.img_upsample(lqs[:, i]); outs.append(hr)
        return torch.stack(outs, 1)

class BasicVSR(nn.Module):
    def __init__(self, mid=64, nblocks=30):
        super().__init__(); self.mid = mid; self.spynet = SPyNet(); self.backward_resblocks = ResBlocksWithInputConv(mid + 3, mid, nblocks); self.forward_resblocks = ResBlocksWithInputConv(mid + 3, mid, nblocks)
        self.fusion = nn.Conv2d(mid * 2, mid, 1, 1, 0, bias=True); self.upsample1 = PixelShufflePack(mid, mid, 2, 3); self.upsample2 = PixelShufflePack(mid, 64, 2, 3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1); self.conv_last = nn.Conv2d(64, 3, 3, 1, 1); self.img_upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False); self.lrelu = nn.LeakyReLU(0.1, inplace=True)
    def forward(self, lrs):
        n, t, c, h, w = lrs.size(); a, b = lrs[:, :-1].reshape(-1, c, h, w), lrs[:, 1:].reshape(-1, c, h, w)
        fb = self.spynet(a, b).view(n, t - 1, 2, h, w); ff = self.spynet(b, a).view(n, t - 1, 2, h, w)
        outs = []; prop = lrs.new_zeros(n, self.mid, h, w)
        for i in range(t - 1, -1, -1):
            if i < t - 1: prop = flow_warp(prop, fb[:, i].permute(0, 2, 3, 1))
            prop = self.backward_resblocks(torch.cat([lrs[:, i], prop], 1)); outs.append(prop)
        outs = outs[::-1]; prop = torch.zeros_like(prop)
        for i in range(t):
            cur = lrs[:, i]
            if i > 0: prop = flow_warp(prop, ff[:, i - 1].permute(0, 2, 3, 1))
            prop = self.forward_resblocks(torch.cat([cur, prop], 1)); out = self.lrelu(self.fusion(torch.cat([outs[i], prop], 1)))
            out = self.lrelu(self.upsample1(out)); out = self.lrelu(self.upsample2(out)); out = self.lrelu(self.conv_hr(out)); out = self.conv_last(out); outs[i] = out + self.img_upsample(cur)
        return torch.stack(outs, 1)

class RealBasicVSR(nn.Module):
    def __init__(self, mid=64, nprop=20, nclean=20, thres=255):
        super().__init__(); self.thres = thres / 255.; self.image_cleaning = nn.Sequential(ResBlocksWithInputConv(3, mid, nclean), nn.Conv2d(mid, 3, 3, 1, 1, bias=True)); self.basicvsr = BasicVSR(mid, nprop)
    def forward(self, lqs):
        n, t, c, h, w = lqs.size()
        for _ in range(3):
            lqs = lqs.reshape(-1, c, h, w); res = self.image_cleaning(lqs); lqs = (lqs + res).view(n, t, c, h, w)
            if torch.mean(torch.abs(res)) < self.thres: break
        return self.basicvsr(lqs)

def load(name, wdir):
    """name: 'basicvsrpp' or 'realbasicvsr'. Loads official weights with strict key matching (weights_only=True)."""
    if name == "basicvsrpp":
        m = BasicVSRPlusPlus(); sd = torch.load(wdir + "/basicvsrpp_reds4.pth", map_location="cpu", weights_only=True)["state_dict"]
        sd = {k[len("generator."):]: v for k, v in sd.items() if k.startswith("generator.")}
    else:
        m = RealBasicVSR(); sd = torch.load(wdir + "/realbasicvsr.pth", map_location="cpu", weights_only=True)["state_dict"]
        sd = {k[len("generator_ema."):]: v for k, v in sd.items() if k.startswith("generator_ema.")}
    m.load_state_dict(sd, strict=True); return m.eval()
