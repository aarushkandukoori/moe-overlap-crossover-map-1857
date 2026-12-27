"""Toy analytic cost model for computation-communication overlap in one MoE layer.

This is a toy illustration on synthetic data. It is inspired by Ding et al.,
"OverlapAdvisor: Modeling and Adapting Computation-Communication Overlap for
Distributed MoE Serving" (arXiv:2611.11857). It is not their model.

Every constant below (hardware profiles, efficiency curves, overheads, chunk
and tile sizes, the three schedules) is a choice made for this toy. None of it
describes a real GPU, interconnect or library.

Setting: one MoE layer, expert parallelism over `ep` GPUs, balanced routing.
Each GPU holds `tokens` tokens and sends tokens * topk copies to experts
(dispatch), runs its local experts, then sends results back (combine).

Standard library only.
"""

import math

BYTES = 2  # bytes per activation or weight element (bf16-like)

# Three made-up hardware profiles. Peak numbers only, in FLOP/s and bytes/s.
HARDWARE = {
    "compute-rich": {"flops": 900e12, "mem_bw": 3.0e12, "intra_bw": 400e9, "inter_bw": 50e9},
    "compute-lean": {"flops": 150e12, "mem_bw": 4.0e12, "intra_bw": 400e9, "inter_bw": 50e9},
    "slow-link": {"flops": 400e12, "mem_bw": 2.0e12, "intra_bw": 150e9, "inter_bw": 25e9},
}

GPUS_PER_NODE = 8      # peers beyond this are reached over the slower inter-node link
LINK_LAT = 3e-6        # fixed latency per All-to-All call (s)
LAUNCH = 6e-6          # host-side kernel launch and sync cost (s)
FUSED_SETUP = 8e-6     # one-time setup of the fused kernel (s)
TILE_SYNC = 1e-6       # flag polling cost per wave of 32 tiles (s)

N_CHUNKS = 4           # chunk count for the coarse pipelined schedule
TILE_ROWS = 128        # token copies per tile in the fused schedule
COMM_SM_FRAC = 0.15    # share of compute units the fused schedule gives to communication
FUSED_LINK_FACTOR = 0.90  # fused schedule reaches a bit less link bandwidth (deviation term)
FUSED_MEM_FACTOR = 0.92   # fused schedule reaches a bit less memory bandwidth (deviation term)

STRATEGIES = ("sequential", "chunked", "fused")


# ---- Deviations from peak. peak_only=True switches all of them off. ----

def gemm_eff(rows_per_expert, peak_only):
    """Achieved fraction of peak FLOP/s for a grouped expert GEMM (drops with few rows per expert)."""
    if peak_only:
        return 1.0
    return 0.85 * rows_per_expert / (rows_per_expert + 64.0)


def link_eff(msg_bytes, peak_only):
    """Achieved fraction of peak link bandwidth (drops for small messages)."""
    if peak_only:
        return 1.0
    return 0.80 * msg_bytes / (msg_bytes + 256e3)


def mem_eff(peak_only):
    """Achieved fraction of peak memory bandwidth when streaming expert weights."""
    return 1.0 if peak_only else 0.85


# ---- Building blocks ----

def link_time(total_bytes, msg_bytes, ep, hw, peak_only, extra_eff=1.0):
    """Toy time to push total_bytes from one GPU to its ep - 1 peers.

    Peers inside the node use intra_bw, peers outside use inter_bw, mixed by
    the share of peers that are off-node.
    """
    if ep <= 1 or total_bytes <= 0:
        return 0.0
    off_node = max(0, ep - GPUS_PER_NODE) / (ep - 1)
    inv_bw = (1.0 - off_node) / hw["intra_bw"] + off_node / hw["inter_bw"]
    eff = link_eff(msg_bytes, peak_only) * extra_eff
    return LINK_LAT + total_bytes * inv_bw / eff


def expert_time(rows, shape, ep, hw, peak_only, sm_frac=1.0, extra_mem=1.0):
    """Roofline time for the local experts to process `rows` routed token copies.

    Only experts that receive at least one row must stream their weights, so
    small batches touch fewer experts (expected count under uniform routing).
    """
    if rows <= 0:
        return 0.0
    h, f = shape["hidden"], shape["ffn"]
    local = max(shape["experts"] / ep, 1.0)
    active = max(local * (1.0 - (1.0 - 1.0 / local) ** rows), 1.0)
    flops = 2.0 * 3.0 * h * f * rows  # gate, up and down projections
    t_math = flops / (hw["flops"] * sm_frac * gemm_eff(rows / active, peak_only))
    w_bytes = active * 3.0 * h * f * BYTES
    t_mem = w_bytes / (hw["mem_bw"] * mem_eff(peak_only) * extra_mem)
    return max(t_math, t_mem)


def pipelined(comm, comp, n):
    """Time of an n-piece pipeline.

    comm is dispatch plus combine for one piece (they share the link) and comp
    is expert time for one piece. The first piece runs unhidden, then the
    slower resource sets the pace for the remaining n - 1 pieces.
    """
    return (comm + comp) + (n - 1) * max(comm, comp)


# ---- The three toy schedules ----

def layer_time(strategy, tokens, shape, ep, hw, peak_only=False):
    """Toy latency (s) of one MoE layer under one overlap schedule.

    sequential: dispatch, experts and combine as three kernels, no overlap.
    chunked:    the batch is cut into N_CHUNKS pieces with separate kernels per
                piece. Communication of one piece overlaps experts of another,
                but every piece re-streams the weights of the experts it touches.
    fused:      one kernel with tile-level overlap. COMM_SM_FRAC of compute
                units serve communication and messages are tile sized.
    """
    rows = tokens * shape["topk"]
    send = rows * shape["hidden"] * BYTES * (ep - 1) / ep
    per_peer = send / max(ep - 1, 1)

    if strategy == "sequential":
        d = link_time(send, per_peer, ep, hw, peak_only)
        x = expert_time(rows, shape, ep, hw, peak_only)
        return 3 * LAUNCH + 2 * d + x

    if strategy == "chunked":
        n = N_CHUNKS
        d = link_time(send / n, per_peer / n, ep, hw, peak_only)
        x = expert_time(rows / n, shape, ep, hw, peak_only)
        return 3 * n * LAUNCH + pipelined(2 * d, x, n)

    if strategy == "fused":
        link_f = 1.0 if peak_only else FUSED_LINK_FACTOR
        mem_f = 1.0 if peak_only else FUSED_MEM_FACTOR
        msg = min(per_peer, TILE_ROWS * shape["hidden"] * BYTES)
        d = link_time(send, msg, ep, hw, peak_only, extra_eff=link_f)
        x = expert_time(rows, shape, ep, hw, peak_only,
                        sm_frac=1.0 - COMM_SM_FRAC, extra_mem=mem_f)
        n = max(1, math.ceil(rows / TILE_ROWS))
        sync = TILE_SYNC * math.ceil(n / 32)
        barrier = FUSED_SETUP + 2 * LINK_LAT * math.log2(max(ep, 2))
        return LAUNCH + barrier + sync + pipelined(2 * d / n, x / n, n)

    raise ValueError("unknown strategy: " + str(strategy))


def sample_shapes(rng, n):
    """Draw n synthetic MoE layer shapes with a random.Random instance. These are not real models."""
    shapes = []
    for _ in range(n):
        shapes.append({
            "hidden": rng.choice([2048, 3072, 4096, 5120, 7168]),
            "ffn": rng.choice([768, 1024, 1536, 2048, 2560]),
            "experts": rng.choice([64, 128, 256]),
            "topk": rng.choice([2, 4, 8]),
        })
    return shapes
