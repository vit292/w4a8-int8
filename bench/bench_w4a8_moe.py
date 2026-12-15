"""Validate and benchmark alpha_w4a8_moe.py on one GPU against the production Marlin MXFP4 (W4A16) kernel.

  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=N \\
      venv/bin/python -I bench/bench_w4a8_moe.py [--T 16,128,...] [--tune] [--out results.json]

Run from the repository root in a venv containing a compatible SGLang fork.
The SGLang/Marlin JIT environment needs CUDA_HOME, ninja/nvcc in PATH, and SGLANG_JIT_CACHE_DIR.
K3.1 expert shapes: H = routed_expert_hidden_size = 3584 (not hidden_size 7168), I = 3072; E=360 / top-8 matches
the rows per expert of 720 / 16 production routing while using half the memory.
1) accuracy: both kernels against an FP32 reference on identical MXFP4 weights; 2) coarsening with exponent span > 3;
3) speed by tokens per chunk, with optional --tune tile sweeping."""
import argparse
import json
import sys
from pathlib import Path

import torch
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alpha_w4a8_moe as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--E", type=int, default=360)
ap.add_argument("--topk", type=int, default=8)
ap.add_argument("--T", default="16,64,128,512,1024,2048,4096,8192")
ap.add_argument("--tune", action="store_true")
ap.add_argument("--H", type=int, default=3584)
ap.add_argument("--out")
args = ap.parse_args()
H, INTERMEDIATE, E, TOPK = args.H, 3072, args.E, args.topk
dev = "cuda"
torch.manual_seed(0)
res = {"device": torch.cuda.get_device_name(), "E": E, "topk": TOPK, "H": H, "I": INTERMEDIATE}


def timeit(fn, it=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / it


def rand_mx(n, k, span=2):
    packed = torch.randint(0, 256, (E, n, k // 2), device=dev, dtype=torch.uint8)
    base = torch.randint(116, 121, (E, n, 1), device=dev, dtype=torch.int16)
    scale = (base + torch.randint(0, span + 1, (E, n, k // 32), device=dev, dtype=torch.int16)).to(torch.uint8)
    return packed, scale


def routing(T):
    w, ids = torch.topk(torch.softmax(torch.randn(T, E, device=dev), -1), TOPK, dim=-1)
    return (w / w.sum(-1, keepdim=True)).float(), ids.to(torch.int32)


# --- 2) coarsening: eight rows per expert with exponent span 5 on a small tensor
p, s = rand_mx(64, 256, span=2)
s[:, :8, 0] -= 3   # create span 5 in eight rows of every expert
w = W.alpha_w4a8_prepare(p, s)
assert int(w.shift.max()) <= 3
ref = torch.stack([torch.stack((p[e] & 15, p[e] >> 4), -1).reshape(64, 256) for e in range(2)])
mag = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=dev)
for e in range(2):
    c = ref[e].long()
    v = (mag[c & 7] * torch.where(c >= 8, -1.0, 1.0)).reshape(64, 8, 32) * torch.exp2(s[e].float() - 127)[..., None]
    v = v.reshape(64, 256)
    d = W.alpha_w4a8_dequant(w, e)
    ok = torch.equal(d[8:], v[8:])
    rel = ((d[:8] - v[:8]).norm() / v[:8].norm()).item()
    res.setdefault("coarsen", []).append({"exact_rows_equal": ok, "coarsened_rows_rel_err": round(rel, 5)})
print("coarsening", res["coarsen"], flush=True)
del p, s, w

# --- weights and both preparation paths
p13, s13 = rand_mx(2 * INTERMEDIATE, H)
p2, s2 = rand_mx(H, INTERMEDIATE)
w13, w2 = W.alpha_w4a8_prepare(p13, s13), W.alpha_w4a8_prepare(p2, s2)

L = torch.nn.Module()
L.w13_weight = torch.nn.Parameter(p13.clone(), requires_grad=False)
L.w2_weight = torch.nn.Parameter(p2.clone(), requires_grad=False)
L.w13_weight_scale = torch.nn.Parameter(s13.clone(), requires_grad=False)
L.w2_weight_scale = torch.nn.Parameter(s2.clone(), requires_grad=False)
L.orig_dtype, L.hidden_size = torch.bfloat16, H
prepare_moe_mxfp4_layer_for_marlin(L)
del p13, s13, p2, s2
torch.cuda.empty_cache()


def marlin(x, tw, ids):
    return fused_marlin_moe(x, L.w13_weight, L.w2_weight, L.w13_weight_scale, L.w2_weight_scale,
                            torch.empty(x.shape[0], E, device=dev, dtype=x.dtype), tw, ids,
                            workspace=L.workspace, num_bits=4, is_k_full=True)


# --- 1) accuracy against the FP32 reference (64 tokens)
T = 64
x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
tw, ids = routing(T)
ref = torch.zeros(T, H, device=dev)
xf = x.float()
for e in ids.unique().tolist():
    rows, slot = (ids == e).nonzero(as_tuple=True)
    a = W.alpha_w4a8_dequant(w13, e)
    h = xf[rows] @ a.t()
    h = torch.nn.functional.silu(h[:, :INTERMEDIATE]) * h[:, INTERMEDIATE:]
    ref.index_add_(0, rows, (h @ W.alpha_w4a8_dequant(w2, e).t()) * tw[rows, slot][:, None])
# A reference with the same rounded INT8 activation groups of 128 separates kernel error from A8 quantization error.
def fq(t):
    q, s = W.alpha_tgq_int8(t.contiguous())
    return q.float() * s.repeat_interleave(W.G, dim=1)


ref_fq = torch.zeros(T, H, device=dev)
xq = fq(x)
for e in ids.unique().tolist():
    rows, slot = (ids == e).nonzero(as_tuple=True)
    h = (xq[rows] @ W.alpha_w4a8_dequant(w13, e).t()).to(torch.bfloat16)
    h = (torch.nn.functional.silu(h[:, :INTERMEDIATE]) * h[:, INTERMEDIATE:]).to(torch.bfloat16)
    ref_fq.index_add_(0, rows, (fq(h) @ W.alpha_w4a8_dequant(w2, e).t()) * tw[rows, slot][:, None])
out = W.alpha_w4a8_moe(x, w13, w2, tw, ids)
res["w4a8_vs_fakequant_rel_err"] = round(((out.float() - ref_fq).norm() / ref_fq.norm()).item(), 5)
res["fakequant_vs_fp32_rel_err"] = round(((ref_fq - ref).norm() / ref.norm()).item(), 5)
for name, candidate in (("marlin", marlin(x, tw, ids)), ("w4a8", out)):
    rel = ((candidate.float() - ref).norm() / ref.norm()).item()
    cos = torch.nn.functional.cosine_similarity(candidate.float().flatten(), ref.flatten(), dim=0).item()
    res[name + "_rel_err"], res[name + "_cos"] = round(rel, 5), round(cos, 6)
print("accuracy", {k: v for k, v in res.items() if "err" in k or "cos" in k}, flush=True)

# --- 3) speed
# One tile configuration covers both GEMMs; separate g1/g2 tuning lives in the kernel's _TABLE.
CFGS = [dict(BM=bm, BN=bn, GROUP_M=8, num_warps=nw, num_stages=2)
        for bm in (16, 32, 64, 128) for bn in (64, 128, 256) for nw in (4, 8) if bn // nw >= 8]
res["speed"] = {}
for T in [int(t) for t in args.T.split(",")]:
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    tw, ids = routing(T)
    r = {"marlin_ms": round(timeit(lambda: marlin(x, tw, ids)), 3)}
    r["w4a8_ms"] = round(timeit(lambda: W.alpha_w4a8_moe(x, w13, w2, tw, ids)), 3)
    if args.tune:
        best = None
        for c in CFGS:
            try:
                ms = timeit(lambda: W.alpha_w4a8_moe(x, w13, w2, tw, ids, cfg=c), it=5, warm=2)
            except Exception as ex:
                print(f"skipping {c}: {type(ex).__name__}: {ex}", file=sys.stderr, flush=True)
                continue
            if best is None or ms < best[0]:
                best = (ms, c)
        if best is None:
            raise RuntimeError(f"no tile configuration succeeded for T={T}")
        r["w4a8_best_ms"], r["w4a8_best_cfg"] = round(best[0], 3), best[1]
    r["speedup"] = round(r["marlin_ms"] / min(r["w4a8_ms"], r.get("w4a8_best_ms", 1e9)), 2)
    res["speed"][T] = r
    print(T, r, flush=True)
print("RESULT " + json.dumps(res), flush=True)
if args.out:
    with open(args.out, "w", encoding="utf-8") as output:
        json.dump(res, output, indent=1)
        output.write("\n")
