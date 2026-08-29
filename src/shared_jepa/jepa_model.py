"""V8 JEPA-inspired hierarchical latent world model (FROZEN architecture)."""
import torch, torch.nn as nn, torch.nn.functional as Fn

class CausalConvBlock(nn.Module):
    def __init__(self, ch, k, dil, p):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(ch, ch, k, dilation=dil)
        self.ln = nn.LayerNorm(ch); self.drop = nn.Dropout(p)
    def forward(self, x):                      # x: B,T,C
        h = Fn.pad(x.transpose(1, 2), (self.pad, 0))
        h = self.conv(h).transpose(1, 2)
        h = self.drop(Fn.gelu(self.ln(h)))
        return x + h

class TCN(nn.Module):
    def __init__(self, f_in, ch, n_blocks, dils, out, p=0.10):
        super().__init__()
        self.inp = nn.Linear(f_in, ch)
        self.blocks = nn.ModuleList([CausalConvBlock(ch, 3, d, p) for d in dils[:n_blocks]])
        self.out = nn.Linear(ch, out)
    def forward(self, x):                      # B,T,F -> B,out (last step)
        h = self.inp(x)
        for b in self.blocks: h = b(h)
        return self.out(h[:, -1])

class HierEncoder(nn.Module):
    def __init__(self, f_stock, f_sec, f_mkt):
        super().__init__()
        self.stock = TCN(f_stock, 32, 3, [1, 2, 4], 32)
        self.sec_tcn = TCN(f_sec, 32, 2, [1, 2], 16)
        self.deepsets_phi = nn.Sequential(nn.Linear(32, 32), nn.GELU())
        self.deepsets_rho = nn.Linear(32 + 16, 16)
        self.mkt = TCN(f_mkt, 32, 2, [1, 2], 8)
        self.fuse = nn.Sequential(nn.Linear(32 + 16 + 8, 64), nn.GELU(), nn.Linear(64, 32))
    def encode_stock(self, xs): return self.stock(xs)
    def encode_sector(self, xsec, member_z_pooled):
        # member_z_pooled: B,32 mean of phi over members (precomputed with EMA encoder, detached)
        return self.deepsets_rho(torch.cat([self.deepsets_phi(member_z_pooled), self.sec_tcn(xsec)], -1))
    def encode_market(self, xm): return self.mkt(xm)
    def forward(self, xs, xsec, xm, member_pool):
        zs = self.encode_stock(xs); zsec = self.encode_sector(xsec, member_pool); zm = self.encode_market(xm)
        zw = self.fuse(torch.cat([zs, zsec, zm], -1))
        return zs, zsec, zm, zw

class Predictor(nn.Module):
    """horizon-conditioned, non-recursive: one forward per horizon from z_world."""
    def __init__(self):
        super().__init__()
        self.h_emb = nn.Embedding(4, 8)
        self.body = nn.Sequential(nn.Linear(32 + 8, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.head_s = nn.Linear(64, 32); self.head_sec = nn.Linear(64, 16); self.head_m = nn.Linear(64, 8)
    def forward(self, zw, h_idx):
        h = self.body(torch.cat([zw, self.h_emb(h_idx)], -1))
        return self.head_s(h), self.head_sec(h), self.head_m(h)

def variance_loss(z, eps=1e-4):
    std = torch.sqrt(z.var(0) + eps); return torch.relu(1.0 - std).mean()

def covariance_loss(z):
    zc = z - z.mean(0); n = z.shape[0]
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / z.shape[1]
