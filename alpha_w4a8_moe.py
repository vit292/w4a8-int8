"""alpha: эксперты MoE в MXFP4 на целочисленных тензорных ядрах (W4A8) — по arXiv 2611.00486 «Integer-Exact Microscaling».

Строка весов MXFP4 (коды E2M1 + E8M0 на блок 32) с разбросом блочных экспонент ≤ 3 точно равна вектору INT8 × 2^(E-1):
2v ∈ {0,1,2,3,4,6,8,12} — целое, q = 2v · 2^(e_b − E) ≤ 96. У K3.1-p80 так 100 % строк экспертов (скан 14.11.2026),
веса в INT8 переводятся без потерь. В памяти остаются 4-битные коды (как в чекпойнте) — ядро раскладывает их в INT8
в регистрах. Активации — INT8 группами 128 с округлением (по токену K3.1 теряет 5–6 п. top-1; см. ограничения в README.md),
масштаб группы — в накоплении, масштаб строки — один на выход.

    prep = alpha_w4a8_prepare(packed [E, N, K/2] u8, scale [E, N, K/32] u8)   # один раз при загрузке
    out = alpha_w4a8_moe(x, w13, w2, topk_weights, topk_ids)                  # w13/w2 — результаты prepare

Ядро — плитка [BM токенов × BN строк], шаг по K = 128 (одна группа активаций = 4 блока MXFP4). Раскладка токенов
по экспертам — moe_align_block_size SGLang. Без SGLang-контекста (tp_group и т. п.) — только его выравниватель."""
from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
G = 128  # группа активаций = шаг K ядра


class W4A8Weight:
    """Подготовленные веса одного набора экспертов (w13 или w2): коды плитками, слова множителей блоков, масштаб строки."""

    def __init__(self, packed, mult_w, row_scale):
        # [E, N/16, K/128, 16 строк, 64 байта] u8 — плитка шага ядра (16 строк × группа 128) подряд 1 КБ: из HBM читаются
        # сплошные куски, а не по 64 байта со страйдом строки (−6 % g1). В 64 байтах строки группы — 16 слов по 4 байта:
        # в слове t младшие 16 бит — коды k = 4t..4t+3 (по тетраде), старшие — k = 64+4t..64+4t+3
        self.packed = packed
        # [E, K/128, N] int32 — 4 байта = множители 2^s четырёх блоков группы, s = e_b − E_row ∈ [0, 3]: таблица
        # распаковки блока = m · const (IMAD на конвейере FMA, а не сдвиги на загруженном конвейере ALU)
        self.mult_w = mult_w
        self.row_scale = row_scale  # [E, N] f32 — 2^(E_row − 128)
        self.E, self.N, self.K = packed.shape[0], packed.shape[1] * 16, packed.shape[2] * 128

    @property
    def shift(self):
        """[E, N, K/32] u8 — сдвиги блоков (для проверок)."""
        m = self.mult_w.transpose(1, 2).contiguous().view(torch.uint8)
        return (m >= 2).to(torch.uint8) + (m >= 4).to(torch.uint8) + (m >= 8).to(torch.uint8)


_MAG2 = None


def _mag2(dev):
    global _MAG2
    if _MAG2 is None or _MAG2.device != dev:
        _MAG2 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.int32, device=dev)
    return _MAG2


@torch.no_grad()
def alpha_w4a8_prepare(packed: torch.Tensor, scale: torch.Tensor, chunk: int = 16) -> W4A8Weight:
    """MXFP4 (compressed-tensors: weight_packed u8 [E, N, K/2], weight_scale u8 E8M0 [E, N, K/32]) → W4A8Weight.
    E_row = max(min e_b, max e_b − 3). Блоки с e_b < E_row (разброс > 3; у K3.1 их нет) огрубляются: коды
    перекодируются с округлением в сетку E2M1 на экспоненте E_row — как в статье; их число пишется в журнал."""
    E, N, Kb = scale.shape
    dev = packed.device
    sc = scale.to(torch.int16)
    erow = torch.maximum(sc.amin(-1), sc.amax(-1) - 3)            # [E, N]
    low = sc < erow[..., None]
    nlow = int(low.sum())
    if nlow:
        logger.warning("alpha W4A8: %d блоков MXFP4 с разбросом экспонент > 3 — огрубляю (как в 2611.00486)", nlow)
        packed = packed.clone()
        mag2 = _mag2(dev).float()
        grid = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.float32, device=dev)
        for e0 in range(0, E, chunk):
            lo = low[e0:e0 + chunk]
            if not lo.any():
                continue
            p = packed[e0:e0 + chunk]
            codes = torch.stack((p & 15, p >> 4), -1).reshape(p.shape[0], N, Kb, 32).to(torch.int64)
            v = mag2[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
            d = (erow[e0:e0 + chunk, :, None] - sc[e0:e0 + chunk]).clamp(min=0).float()[..., None]
            vn = v / torch.exp2(d)                                   # то же значение в шкале E_row
            idx = (vn.abs()[..., None] - grid).abs().argmin(-1)      # ближайший узел E2M1 (|2v|)
            newc = idx | torch.where(vn < 0, 8, 0)
            codes = torch.where(lo[..., None], newc, codes).reshape(p.shape[0], N, Kb * 16, 2).to(torch.uint8)
            packed[e0:e0 + chunk] = codes[..., 0] | (codes[..., 1] << 4)
        sc = torch.maximum(sc, erow[..., None])
    shift = (sc - erow[..., None]).to(torch.uint8).contiguous()
    mult_w = (torch.ones_like(shift) << shift).view(torch.int32).transpose(1, 2).contiguous()
    # перепаковка под ядро: в чекпойнте байт j — коды k=2j, 2j+1. Ядру нужно, чтобы 16 бит слова были четырьмя
    # кодами подряд — тогда они сразу селектор prmt: младшая половина слова t — k 4t..4t+3 группы (плитка k 0..63),
    # старшая — 64+4t..64+4t+3 (плитка 64..127)
    # и плитками [N/16, K/128, 16, 64] (см. W4A8Weight)
    out = torch.empty(E, N // 16, Kb // 4, 16, 64, dtype=torch.uint8, device=dev)
    for e0 in range(0, E, chunk):
        p = packed[e0:e0 + chunk]
        c = torch.stack((p & 15, p >> 4), -1).reshape(p.shape[0], N, Kb // 4, 2, 16, 4)
        b = c[..., 0::2] | (c[..., 1::2] << 4)                     # [.., 2 половины, 16 слов, 2 байта]
        b = b.permute(0, 1, 2, 4, 3, 5).reshape(p.shape[0], N // 16, 16, Kb // 4, 64)
        out[e0:e0 + chunk] = b.permute(0, 1, 3, 2, 4)
    row_scale = torch.exp2(erow.float() - 128.0).contiguous()      # 2^(E_row − 127) · ½ (коды хранят 2v)
    return W4A8Weight(out, mult_w, row_scale)


@torch.no_grad()
def alpha_w4a8_dequant(w: W4A8Weight, e: int) -> torch.Tensor:
    """Эталон: веса эксперта e в fp32 [N, K] — из тех же кодов, сдвигов и масштаба строки."""
    p = w.packed[e].permute(0, 2, 1, 3).reshape(w.N, w.K // 128, 16, 2, 2)   # группа, слово, половина, байт
    codes = torch.stack((p & 15, p >> 4), -1)                        # …, половина, байт, тетрада
    codes = codes.permute(0, 1, 3, 2, 4, 5).reshape(w.N, w.K).to(torch.int64)
    q = _mag2(p.device)[codes & 7] * torch.where(codes >= 8, -1, 1)
    q = q.reshape(w.N, w.K // 32, 32) << w.shift[e].to(torch.int64)[..., None]
    return q.reshape(w.N, w.K).float() * w.row_scale[e][:, None]


# ---------------------------------------------------------------- активации INT8 группами 128 с округлением

@triton.jit
def _tgq_kernel(y_ptr, q_ptr, s_ptr, NG, s_ym, s_qm, s_sm, GS: tl.constexpr, GPR: tl.constexpr):
    row = tl.program_id(0)
    g = tl.program_id(1) * GPR + tl.arange(0, GPR)
    gm = g < NG
    cols = g[:, None] * GS + tl.arange(0, GS)[None, :]
    y = tl.load(y_ptr + row * s_ym + cols, mask=gm[:, None], other=0.0).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10) / 127.0
    v = y / sc[:, None]
    q = tl.where(v >= 0, tl.floor(v + 0.5), -tl.floor(0.5 - v))
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(q_ptr + row * s_qm + cols, q, mask=gm[:, None])
    tl.store(s_ptr + row * s_sm + g, sc, mask=gm)


@triton.jit
def _silu_tgq_kernel(h_ptr, q_ptr, s_ptr, NG, I, s_hm, s_qm, s_sm, GS: tl.constexpr, GPR: tl.constexpr):
    # то же, что alpha_tgq_int8(silu(h[:, :I]) * h[:, I:]) с теми же округлениями bf16, без промежуточного тензора
    row = tl.program_id(0)
    g = tl.program_id(1) * GPR + tl.arange(0, GPR)
    gm = g < NG
    cols = g[:, None] * GS + tl.arange(0, GS)[None, :]
    gate = tl.load(h_ptr + row * s_hm + cols, mask=gm[:, None], other=0.0).to(tl.float32)
    up = tl.load(h_ptr + row * s_hm + I + cols, mask=gm[:, None], other=0.0)
    a = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
    y = (a * up).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10) / 127.0
    v = y / sc[:, None]
    q = tl.where(v >= 0, tl.floor(v + 0.5), -tl.floor(0.5 - v))
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    tl.store(q_ptr + row * s_qm + cols, q, mask=gm[:, None])
    tl.store(s_ptr + row * s_sm + g, sc, mask=gm)


def alpha_silu_tgq_int8(h: torch.Tensor):
    """h [M, 2I] (gate; up) bf16 → INT8 silu(gate)·up [M, I] и fp32 [M, I/128] — одним проходом."""
    M, I2 = h.shape
    I = I2 // 2
    q = torch.empty(M, I, dtype=torch.int8, device=h.device)
    s = torch.empty(M, I // G, dtype=torch.float32, device=h.device)
    if M:
        NG, GPR = I // G, 8
        _silu_tgq_kernel[(M, triton.cdiv(NG, GPR))](h, q, s, NG, I, h.stride(0), q.stride(0), s.stride(0),
                                                    GS=G, GPR=GPR, num_warps=4)
    return q, s


def alpha_tgq_int8(x2: torch.Tensor):
    """x2 [M, K] (последняя ось непрерывна) → (int8 [M, K], fp32 [M, K/128])."""
    M, K = x2.shape
    q = torch.empty(M, K, dtype=torch.int8, device=x2.device)
    s = torch.empty(M, K // G, dtype=torch.float32, device=x2.device)
    if M:
        NG, GPR = K // G, 8
        _tgq_kernel[(M, triton.cdiv(NG, GPR))](x2, q, s, NG, x2.stride(0), q.stride(0), s.stride(0),
                                               GS=G, GPR=GPR, num_warps=4)
    return q, s


# ---------------------------------------------------------------- ядро GEMM

# до T включительно → плитки (BM, BN, warps, stages) свёрток g1 (w13) и g2 (w2) — подбор Gluon-ядра на CMP 170HX
# (15.11.2026, E=360 top-8 — как 720/16, раздельный перебор g1 / g2, медиана 5 кругов вперемешку)
_TABLE = [
    (128, (16, 128, 4, 2), (16, 128, 4, 2)),
    (1024, (32, 128, 4, 2), (32, 128, 4, 2)),
    (2048, (64, 128, 4, 2), (64, 128, 4, 2)),
    (1 << 30, (128, 128, 4, 2), (128, 256, 8, 2)),
]


def _cfg(T, which):
    for t, c1, c2 in _TABLE:
        if T <= t:
            bm, bn, nw, ns = c1 if which == 1 else c2
            return dict(BM=bm, BN=bn, GROUP_M=8, num_warps=nw, num_stages=ns)


def alpha_w4a8_moe(x, w13: W4A8Weight, w2: W4A8Weight, topk_weights, topk_ids, cfg=None, cfg2=None):
    """x [T, H] bf16; w13 [E, 2I, H] (gate; up), w2 [E, H, I]; topk_* [T, k] → [T, H] (сумма по экспертам с весами).
    cfg / cfg2 — плитки g1 / g2 (cfg без cfg2 — на обе); по умолчанию — _TABLE."""
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

    T, H = x.shape
    topk = topk_ids.shape[1]
    I2 = w13.N
    c1 = cfg or _cfg(T, 1)
    c2 = cfg2 or cfg or _cfg(T, 2)
    aq, asc = alpha_tgq_int8(x)
    tw = topk_weights.reshape(-1).float().contiguous()
    sorted_ids, eids, ntp = moe_align_block_size(topk_ids, c1["BM"], w13.E)
    h1 = torch.empty(T * topk, I2, dtype=x.dtype, device=x.device)
    alpha_w4a8_gemm(aq, asc, w13, h1, sorted_ids, eids, ntp, topk, tw, False, c1)
    aq2, asc2 = alpha_silu_tgq_int8(h1)
    if c2["BM"] != c1["BM"]:
        sorted_ids, eids, ntp = moe_align_block_size(topk_ids, c2["BM"], w13.E)
    h2 = torch.empty(T * topk, w2.N, dtype=x.dtype, device=x.device)
    alpha_w4a8_gemm(aq2, asc2, w2, h2, sorted_ids, eids, ntp, 1, tw, True, c2)
    return h2.view(T, topk, w2.N).sum(1)


# ---------------------------------------------------------------- ядро на Gluon (явные раскладки)
# В обычном Triton распаковка с входом-сдвигом, пришедшим не той же плиткой из памяти, не переносится в раскладку
# операнда MMA: плитка идёт через общую память лишний раз (+50 % времени, 14.11.2026). На Gluon коды читаются из
# общей памяти сразу в раскладке операнда B, распаковка — в ней же.
#
# Плитка кодов группы делится по словам на две [32 байта, BN]: слова 0..7 несут блоки 0 (младшие 16 бит) и 2 (старшие),
# слова 8..15 — блоки 1 и 3. A — на четыре [BM, 32], по блоку. Тогда у каждой половинки множитель младших и старших
# кодов — фиксированный байт слова множителей строки (4 блока группы = 4 байта подряд), без выбора по k для каждого
# элемента (выбор и упаковка байтов стоили ~30 % времени). MMA — по K = 32 (родная форма m16n8k32).
# Слово множителей и масштабы активаций группы идут в общую память той же стадией, что коды и A (cp.async по 4 байта):
# синхронные чтения в шаге цикла стоили ещё ~5 %. Свизл [32-байтовые строки]: vec 16, per_phase 4, max_phase 2 —
# остальные медленнее на 3–150 %. Варпы только вдоль N (WM=1): иначе каждый варп распаковывает ту же плитку весов.

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as gcp
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

# Распаковка слова (8 кодов) в 4 + 4 int8 (PTX). $2 — слово: младшие 16 бит — 4 кода блока 0 или 1 ($0), старшие —
# 4 кода блока 2 или 3 ($1). Тетрада кода — сразу селектор prmt: биты 0–2 — индекс в таблице |2v|·2^s (байты
# 0 1 2 3 4 6 8 12 × m, m = 2^s ≤ 8: 12·8 = 96, переносов нет), бит 3 (знак) — режим «размножить старший бит» → 0.
# Отсюда p = |q| у положительных, n = |q| у отрицательных (селектор с инвертированным знаком); q = ((p | 0x80) − n) ^ 0x80
# побайтно без займа. Таблицы ($3/$7 — младших 16 бит, $11/$15 — старших) считаются раз на столбец и шаг: байт m слова
# множителей — один PRMT, таблица — m · 0x03020100 и m · 0x0C080604 (IMAD). int32-входы при pack=4 — по 4 регистра.
_DQ_ASM = gl.constexpr("""
{
.reg .b32 w2, p, n, sel, sel2;
xor.b32 w2, $2, 0x88888888;
prmt.b32 p, $3, $7, $2;
prmt.b32 n, $3, $7, w2;
or.b32 p, p, 0x80808080;
sub.u32 p, p, n;
xor.b32 $0, p, 0x80808080;
shr.b32 sel, $2, 16;
shr.b32 sel2, w2, 16;
prmt.b32 p, $11, $15, sel;
prmt.b32 n, $11, $15, sel2;
or.b32 p, p, 0x80808080;
sub.u32 p, p, n;
xor.b32 $1, p, 0x80808080;
}
""")
_DQ_CON = gl.constexpr("=r,=r," + ",".join(["r"] * 17))
# байт b слова множителей → младший байт (остальные нули): один PRMT
_PB = gl.constexpr(["prmt.b32 $0, $1, 0, 0x4440;", "prmt.b32 $0, $1, 0, 0x4441;", "prmt.b32 $0, $1, 0, 0x4442;",
                    "prmt.b32 $0, $1, 0, 0x4443;"])


@gluon.jit
def _tabm(mw, b: gl.constexpr, zB):
    """Таблицы распаковки блока b для столбцов: m = байт b слова множителей; широковещание на плитку кодов."""
    m = gl.inline_asm_elementwise(_PB[b], "=r,r", [mw], dtype=gl.int32, is_pure=True, pack=1)
    return gl.expand_dims(m * 0x03020100, 0) + zB, gl.expand_dims(m * 0x0C080604, 0) + zB


@gluon.jit
def _w4a8_moe_gluon(
    a_ptr, as_ptr, b_ptr, bw_ptr, rs_ptr, c_ptr, tw_ptr,
    sorted_ptr, eids_ptr, ntp_ptr,
    N, K, EM, num_valid,
    s_am, s_asm, s_be, s_bn, s_bwe, s_bwn, s_rse, s_cm,
    TOPK: gl.constexpr, MUL_W: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, GROUP_M: gl.constexpr, STAGES: gl.constexpr, NW: gl.constexpr,
    DBG: gl.constexpr = 0,
):
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, NW], instr_shape=[16, 8])
    dA: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=4)
    dB: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=4)
    ldA: gl.constexpr = gl.BlockedLayout(size_per_thread=[1, 16], threads_per_warp=[16, 2], warps_per_cta=[NW, 1],
                                         order=[1, 0])
    ldB: gl.constexpr = gl.BlockedLayout(size_per_thread=[16, 1], threads_per_warp=[2, 16], warps_per_cta=[1, NW],
                                         order=[0, 1])
    ldR: gl.constexpr = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[NW], order=[0])
    shA: gl.constexpr = gl.SwizzledSharedLayout(vec=16, per_phase=4, max_phase=2, order=[1, 0])
    shB: gl.constexpr = gl.SwizzledSharedLayout(vec=16, per_phase=4, max_phase=2, order=[0, 1])
    shV: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])

    pid = gl.program_id(0)
    num_pid_m = gl.cdiv(EM, BM)
    num_pid_n = gl.cdiv(N, BN)
    in_group = GROUP_M * num_pid_n
    gid = pid // in_group
    first_m = gid * GROUP_M
    gsize = gl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % in_group) % gsize
    pid_n = (pid % in_group) // gsize
    if pid_m * BM >= gl.load(ntp_ptr):
        return
    expert = gl.load(eids_ptr + pid_m).to(gl.int64)
    tokM = gl.load(sorted_ptr + pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, mma))).to(gl.int64)
    tmM = tokM < num_valid
    nM = pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, mma))
    if expert == -1:
        z = gl.zeros([BM, BN], gl.float32, mma)
        gl.store(c_ptr + gl.expand_dims(tokM, 1) * s_cm + gl.expand_dims(nM, 0), z.to(c_ptr.dtype.element_ty),
                 mask=gl.expand_dims(tmM, 1))
        return

    tokA = gl.load(sorted_ptr + pid_m * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, ldA))).to(gl.int64)
    a_ptrs = a_ptr + gl.expand_dims((tokA // TOPK) * s_am, 1) + gl.expand_dims(gl.arange(0, 32, layout=gl.SliceLayout(0, ldA)), 0)
    a_mask = gl.expand_dims(tokA < num_valid, 1)
    nB = (pid_n * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, ldB))).to(gl.int64)
    nR = (pid_n * BN + gl.arange(0, BN, layout=ldR)).to(gl.int64)
    # коды плитками [N/16, K/128, 16, 64]: s_bn — страйд блока 16 строк, шаг группы — 1024 байта
    b_ptrs = (b_ptr + expert * s_be + gl.expand_dims((nB // 16) * s_bn + (nB % 16) * 64, 0)
              + gl.expand_dims(gl.arange(0, 32, layout=gl.SliceLayout(1, ldB)), 1))
    GB: gl.constexpr = 1024
    w_ptrs = bw_ptr + expert * s_bwe + nR                         # слова множителей [E, K/128, N]: s_bwn — страйд группы
    WS = s_bwn
    tR = gl.load(sorted_ptr + pid_m * BM + gl.arange(0, BM, layout=ldR)).to(gl.int64)
    c_ptrs = as_ptr + (tR // TOPK) * s_asm
    c_mask = tR < num_valid

    A = gl.allocate_shared_memory(gl.int8, [STAGES * 4, BM, 32], shA)
    P = gl.allocate_shared_memory(gl.uint8, [STAGES * 2, 32, BN], shB)
    Sv = gl.allocate_shared_memory(gl.int32, [STAGES, BN], shV)
    Cv = gl.allocate_shared_memory(gl.float32, [STAGES, BM], shV)
    num_k = K // 128
    for i in gl.static_range(STAGES - 1):
        if i < num_k:
            for b in gl.static_range(4):
                gcp.async_load(A.index(i * 4 + b), a_ptrs + i * 128 + b * 32, mask=a_mask)
            for h in gl.static_range(2):
                gcp.async_load(P.index(i * 2 + h), b_ptrs + i * GB + h * 32)
            gcp.async_load(Sv.index(i), w_ptrs + i * WS)
            gcp.async_load(Cv.index(i), c_ptrs + i, mask=c_mask)
        gcp.commit_group()

    # плитка BM строк = до 8 подплиток по 16: распаковка весов одна на всю плитку, MMA и запись — только по подплиткам с
    # живыми строками (у эксперта ~45 строк на кусок 2048 → в плитке 64 четверть MMA шла по пустым строкам; живые строки
    # идут подряд с начала плитки). Число живых подплиток выбирается один раз, дальше — своя копия цикла без ветвлений
    nv = gl.sum(tmM.to(gl.int32), axis=0)
    ns = (nv + 15) // 16
    if BM == 16:
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                1, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
    elif BM == 32:
        if ns <= 1:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                1, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        else:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                2, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
    elif BM == 64:
        if ns <= 1:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                1, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 2:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                2, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 3:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                3, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        else:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                4, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
    elif BM == 128:
        if ns <= 1:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                1, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 2:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                2, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 3:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                3, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 4:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                4, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 5:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                5, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 6:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                6, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        elif ns <= 7:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                7, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)
        else:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _kloop(
                8, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k, STAGES, BN, GB, DBG, dA, dB, mma)

    rs = gl.load(rs_ptr + expert * s_rse + nM)
    _sub_store(acc0, 0, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
    if BM > 16:
        if nv > 16:
            _sub_store(acc1, 1, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
    if BM > 32:
        if nv > 32:
            _sub_store(acc2, 2, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
        if nv > 48:
            _sub_store(acc3, 3, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
    if BM > 64:
        if nv > 64:
            _sub_store(acc4, 4, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
        if nv > 80:
            _sub_store(acc5, 5, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
        if nv > 96:
            _sub_store(acc6, 6, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)
        if nv > 112:
            _sub_store(acc7, 7, pid_m, BM, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM, MUL_W, mma)

@gluon.jit
def _kloop(NS: gl.constexpr, A, P, Sv, Cv, a_ptrs, a_mask, b_ptrs, w_ptrs, WS, c_ptrs, c_mask, num_k,
             STAGES: gl.constexpr, BN: gl.constexpr, GB: gl.constexpr, DBG: gl.constexpr,
             dA: gl.constexpr, dB: gl.constexpr, mma: gl.constexpr):
    # DBG здесь — маска замеров: 1 без распаковки, 2 без загрузок в цикле, 4 без float-накопления (неверно численно),
    # 8 — A не из общей памяти (нули в регистрах)
    """Цикл по K для NS живых подплиток по 16 строк (без ветвлений внутри); возвращает 8 сумм (лишние — нули)."""
    zB = gl.zeros([32, BN], gl.int32, dB)
    iacc0 = gl.zeros([16, BN], gl.int32, mma)
    iacc1 = gl.zeros([16, BN], gl.int32, mma)
    iacc2 = gl.zeros([16, BN], gl.int32, mma)
    iacc3 = gl.zeros([16, BN], gl.int32, mma)
    iacc4 = gl.zeros([16, BN], gl.int32, mma)
    iacc5 = gl.zeros([16, BN], gl.int32, mma)
    iacc6 = gl.zeros([16, BN], gl.int32, mma)
    iacc7 = gl.zeros([16, BN], gl.int32, mma)
    acc0 = gl.zeros([16, BN], gl.float32, mma)
    acc1 = gl.zeros([16, BN], gl.float32, mma)
    acc2 = gl.zeros([16, BN], gl.float32, mma)
    acc3 = gl.zeros([16, BN], gl.float32, mma)
    acc4 = gl.zeros([16, BN], gl.float32, mma)
    acc5 = gl.zeros([16, BN], gl.float32, mma)
    acc6 = gl.zeros([16, BN], gl.float32, mma)
    acc7 = gl.zeros([16, BN], gl.float32, mma)
    for k in range(num_k):
        gcp.wait_group(STAGES - 2)
        gl.barrier()
        kn = k + STAGES - 1
        if kn < num_k and (DBG & 2) == 0:
            sn = kn % STAGES
            for b in gl.static_range(4):
                    gcp.async_load(A.index(sn * 4 + b), a_ptrs + kn * 128 + b * 32, mask=a_mask)
            if True:
                for h in gl.static_range(2):
                    gcp.async_load(P.index(sn * 2 + h), b_ptrs + kn * GB + h * 32)
            gcp.async_load(Sv.index(sn), w_ptrs + kn * WS)
            gcp.async_load(Cv.index(sn), c_ptrs + kn, mask=c_mask)
        gcp.commit_group()
        sl = k % STAGES
        if True:
            if DBG & 1:
                q0 = P.index(sl * 2).load(dB).to(gl.int8, bitcast=True)
                q1 = P.index(sl * 2 + 1).load(dB).to(gl.int8, bitcast=True)
                q2 = q0
                q3 = q1
            else:
                mw = Sv.index(sl).load(gl.SliceLayout(0, dB))
                ta0, tb0 = _tabm(mw, 0, zB)
                ta2, tb2 = _tabm(mw, 2, zB)
                q0, q2 = gl.inline_asm_elementwise(_DQ_ASM, _DQ_CON, [P.index(sl * 2).load(dB), ta0, tb0, ta2, tb2],
                                                   dtype=(gl.int8, gl.int8), is_pure=True, pack=4)
                ta1, tb1 = _tabm(mw, 1, zB)
                ta3, tb3 = _tabm(mw, 3, zB)
                q1, q3 = gl.inline_asm_elementwise(_DQ_ASM, _DQ_CON, [P.index(sl * 2 + 1).load(dB), ta1, tb1, ta3, tb3],
                                                   dtype=(gl.int8, gl.int8), is_pure=True, pack=4)
            if DBG & 4:
                iacc0 = _sub_int(A, sl, 0, q0, q1, q2, q3, iacc0, DBG, dA)
            else:
                acc0 = _sub_acc(A, Cv, sl, 0, q0, q1, q2, q3, acc0, BN, DBG, dA, mma)
            if NS > 1:
                if DBG & 4:
                    iacc1 = _sub_int(A, sl, 1, q0, q1, q2, q3, iacc1, DBG, dA)
                else:
                    acc1 = _sub_acc(A, Cv, sl, 1, q0, q1, q2, q3, acc1, BN, DBG, dA, mma)
            if NS > 2:
                if DBG & 4:
                    iacc2 = _sub_int(A, sl, 2, q0, q1, q2, q3, iacc2, DBG, dA)
                else:
                    acc2 = _sub_acc(A, Cv, sl, 2, q0, q1, q2, q3, acc2, BN, DBG, dA, mma)
            if NS > 3:
                if DBG & 4:
                    iacc3 = _sub_int(A, sl, 3, q0, q1, q2, q3, iacc3, DBG, dA)
                else:
                    acc3 = _sub_acc(A, Cv, sl, 3, q0, q1, q2, q3, acc3, BN, DBG, dA, mma)
            if NS > 4:
                if DBG & 4:
                    iacc4 = _sub_int(A, sl, 4, q0, q1, q2, q3, iacc4, DBG, dA)
                else:
                    acc4 = _sub_acc(A, Cv, sl, 4, q0, q1, q2, q3, acc4, BN, DBG, dA, mma)
            if NS > 5:
                if DBG & 4:
                    iacc5 = _sub_int(A, sl, 5, q0, q1, q2, q3, iacc5, DBG, dA)
                else:
                    acc5 = _sub_acc(A, Cv, sl, 5, q0, q1, q2, q3, acc5, BN, DBG, dA, mma)
            if NS > 6:
                if DBG & 4:
                    iacc6 = _sub_int(A, sl, 6, q0, q1, q2, q3, iacc6, DBG, dA)
                else:
                    acc6 = _sub_acc(A, Cv, sl, 6, q0, q1, q2, q3, acc6, BN, DBG, dA, mma)
            if NS > 7:
                if DBG & 4:
                    iacc7 = _sub_int(A, sl, 7, q0, q1, q2, q3, iacc7, DBG, dA)
                else:
                    acc7 = _sub_acc(A, Cv, sl, 7, q0, q1, q2, q3, acc7, BN, DBG, dA, mma)
    gcp.wait_group(0)
    if DBG & 4:
        acc0 = iacc0.to(gl.float32)
        acc1 = iacc1.to(gl.float32)
        acc2 = iacc2.to(gl.float32)
        acc3 = iacc3.to(gl.float32)
        acc4 = iacc4.to(gl.float32)
        acc5 = iacc5.to(gl.float32)
        acc6 = iacc6.to(gl.float32)
        acc7 = iacc7.to(gl.float32)
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7


@gluon.jit
def _sub_acc(A, Cv, sl, j: gl.constexpr, q0, q1, q2, q3, acc, BN: gl.constexpr, DBG: gl.constexpr, dA: gl.constexpr,
             mma: gl.constexpr):
    # int32 → fp32 без I2F (у GA100 перевод на 1/8 темпа FFMA): начальное значение суммы MMA — биты 1,5·2^23,
    # дальше одно точное вычитание (|сумма группы| ≤ 128·127·96 < 2^22)
    asc = Cv.index(sl).slice(16 * j, 16).load(gl.SliceLayout(1, mma))
    part = _sub_int(A, sl, j, q0, q1, q2, q3, gl.full([16, BN], 0x4B400000, gl.int32, mma), DBG, dA)
    return acc + (part.to(gl.float32, bitcast=True) - 12582912.0) * gl.expand_dims(asc, 1)


@gluon.jit
def _sub_int(A, sl, j: gl.constexpr, q0, q1, q2, q3, part, DBG: gl.constexpr, dA: gl.constexpr):
    if DBG & 8:
        za = gl.zeros([16, 32], gl.int8, dA)
        part = mma_v2(za, q0, part)
        part = mma_v2(za, q1, part)
        part = mma_v2(za, q2, part)
        part = mma_v2(za, q3, part)
    else:
        part = mma_v2(A.index(sl * 4).slice(16 * j, 16).load(dA), q0, part)
        part = mma_v2(A.index(sl * 4 + 1).slice(16 * j, 16).load(dA), q1, part)
        part = mma_v2(A.index(sl * 4 + 2).slice(16 * j, 16).load(dA), q2, part)
        part = mma_v2(A.index(sl * 4 + 3).slice(16 * j, 16).load(dA), q3, part)
    return part


@gluon.jit
def _sub_store(acc, j: gl.constexpr, pid_m, BM: gl.constexpr, sorted_ptr, num_valid, rs, tw_ptr, c_ptr, s_cm, nM,
               MUL_W: gl.constexpr, mma: gl.constexpr):
    tok = gl.load(sorted_ptr + pid_m * BM + 16 * j + gl.arange(0, 16, layout=gl.SliceLayout(1, mma))).to(gl.int64)
    tm = tok < num_valid
    acc = acc * gl.expand_dims(rs, 0)
    if MUL_W:
        w = gl.load(tw_ptr + tok, mask=tm, other=0.0)
        acc = acc * gl.expand_dims(w, 1)
    gl.store(c_ptr + gl.expand_dims(tok, 1) * s_cm + gl.expand_dims(nM, 0), acc.to(c_ptr.dtype.element_ty),
             mask=gl.expand_dims(tm, 1))


def alpha_w4a8_gemm(aq, asc, w: W4A8Weight, out, sorted_ids, expert_ids, ntp, topk, topk_weights, mul_w, cfg):
    EM = sorted_ids.shape[0]
    pk, sw = w.packed, w.mult_w
    grid = (triton.cdiv(EM, cfg["BM"]) * triton.cdiv(w.N, cfg["BN"]),)
    _w4a8_moe_gluon[grid](
        aq, asc, pk, sw, w.row_scale, out, topk_weights,
        sorted_ids, expert_ids, ntp,
        w.N, w.K, EM, topk_weights.numel(),
        aq.stride(0), asc.stride(0), pk.stride(0), pk.stride(1), sw.stride(0), sw.stride(1),
        w.row_scale.stride(0), out.stride(0),
        TOPK=topk, MUL_W=mul_w, BM=cfg["BM"], BN=cfg["BN"], GROUP_M=cfg["GROUP_M"], STAGES=cfg["num_stages"],
        NW=cfg["num_warps"], DBG=cfg.get("DBG", 0), num_warps=cfg["num_warps"],
        **({"maxnreg": cfg["MAXNREG"]} if cfg.get("MAXNREG") else {}),
    )
