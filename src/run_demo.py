"""Entry point: toy map of which overlap schedule is fastest, on synthetic data.

Toy illustration on synthetic data only. Inspired by Ding et al.,
"OverlapAdvisor: Modeling and Adapting Computation-Communication Overlap for
Distributed MoE Serving" (arXiv:2611.11857).

Requirements: Python 3 standard library. If matplotlib is installed it is used
for a nicer figure; otherwise a built-in stdlib PNG renderer draws the same
two panels. results.json does not depend on which renderer is used.

Run from the repo root:  python3 src/run_demo.py

The script sweeps synthetic MoE shapes, token counts, EP degrees and three
made-up hardware profiles through the toy cost model in overlap_model.py, then
  1. counts how often each schedule is fastest,
  2. measures the cost of always using one fixed schedule,
  3. repeats the choice with a peak-only cost model (all deviation terms off)
     and measures how often, and by how much, that choice is slower.
Outputs: results/results.json and results/figure.png.
"""

import json
import math
import os
import random
import struct
import sys
import zlib

try:  # optional: nicer figure if available
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    HAVE_MPL = True
except Exception:  # missing or broken install: fall back to the stdlib renderer
    HAVE_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from overlap_model import HARDWARE, STRATEGIES, layer_time, sample_shapes  # noqa: E402

SEED = 0
N_SHAPES = 30
TOKENS = [2 ** p for p in range(4, 15)]  # 16 to 16384 tokens per GPU
EP_DEGREES = [2, 4, 8, 16, 32]
REF_SHAPE = {"hidden": 4096, "ffn": 1536, "experts": 128, "topk": 8}
REF_HW = "compute-rich"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")


def argmin(values):
    """Index of the smallest value (first one on ties)."""
    return min(range(len(values)), key=values.__getitem__)


def mean(values):
    return math.fsum(values) / len(values)


def sweep(shapes):
    """Return full-model times, peak-only times (lists of 3-lists) and a hardware index per config."""
    true_t, peak_t, hw_idx = [], [], []
    for hi, hw in enumerate(HARDWARE.values()):
        for shp in shapes:
            for ep in EP_DEGREES:
                for tok in TOKENS:
                    true_t.append([layer_time(s, tok, shp, ep, hw) for s in STRATEGIES])
                    peak_t.append([layer_time(s, tok, shp, ep, hw, peak_only=True)
                                   for s in STRATEGIES])
                    hw_idx.append(hi)
    return true_t, peak_t, hw_idx


def winner_map(shape, hw):
    """Index of the fastest schedule for each (EP degree, token count) cell."""
    return [[argmin([layer_time(s, tok, shape, ep, hw) for s in STRATEGIES])
             for tok in TOKENS] for ep in EP_DEGREES]


# ---------------------------------------------------------------------------
# Figure, matplotlib version
# ---------------------------------------------------------------------------

def make_figure_mpl(grid, share_by_hw, path):
    """Left: winner map for one reference shape. Right: win share per hardware profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.6),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    shades = ["white", "0.75", "0.45"]
    ax1.imshow(grid, cmap=ListedColormap(shades), vmin=-0.5, vmax=2.5,
               aspect="auto", origin="lower")
    letters = "SCF"
    for i, row in enumerate(grid):
        for j, k in enumerate(row):
            ax1.text(j, i, letters[k], ha="center", va="center", fontsize=8)
    ax1.set_xticks(range(len(TOKENS)))
    ax1.set_xticklabels([str(t.bit_length() - 1) for t in TOKENS], fontsize=8)
    ax1.set_yticks(range(len(EP_DEGREES)))
    ax1.set_yticklabels([str(e) for e in EP_DEGREES])
    ax1.set_xlabel("log2(tokens per GPU)")
    ax1.set_ylabel("EP degree")
    ax1.set_title("Fastest schedule, reference shape, %s\nS = sequential, C = chunked, F = fused"
                  % REF_HW, fontsize=9)

    hatches = ["", "//", "xx"]
    x = list(range(len(share_by_hw)))
    w = 0.26
    for k, name in enumerate(STRATEGIES):
        ax2.bar([xi + (k - 1) * w for xi in x], [row[k] for row in share_by_hw], w,
                color=shades[k], edgecolor="black", hatch=hatches[k], label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels(list(HARDWARE.keys()), fontsize=8, rotation=15)
    ax2.set_xlabel("toy hardware profile")
    ax2.set_ylabel("share of configs where fastest")
    ax2.set_ylim(0, 1)
    ax2.set_title("Win share, all synthetic shapes", fontsize=9)
    ax2.legend(fontsize=7, loc="upper right")

    fig.suptitle("Synthetic data, toy cost model of MoE overlap schedules", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure, standard-library fallback (tiny raster canvas + PNG writer)
# ---------------------------------------------------------------------------

# 3x5 pixel font. Each glyph is 5 octal digits, one per row, top to bottom;
# bit 4 is the left column, bit 1 the right column.
FONT = {
    "0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711",
    "5": "74717", "6": "74757", "7": "71111", "8": "75757", "9": "75717",
    "A": "25755", "B": "65656", "C": "34443", "D": "65556", "E": "74747",
    "F": "74744", "G": "34553", "H": "55755", "I": "72227", "J": "11152",
    "K": "55655", "L": "44447", "M": "57755", "N": "65555", "O": "25552",
    "P": "65644", "Q": "25563", "R": "65655", "S": "34216", "T": "72222",
    "U": "55557", "V": "55552", "W": "55775", "X": "55255", "Y": "55222",
    "Z": "71247", " ": "00000", "-": "00700", ".": "00002", "=": "07070",
    ":": "02020", "(": "24442", ")": "21112", ",": "00024", "/": "11244",
    "%": "51245",
}


def text_w(s, scale):
    return len(s) * 4 * scale - scale


class Canvas:
    """Grayscale-on-RGB raster with rectangles, outlines and a tiny bitmap font."""

    def __init__(self, w, h, bg=255):
        self.w, self.h = w, h
        self.px = bytearray([bg]) * (w * h * 3)

    def rect(self, x0, y0, x1, y1, c):
        """Fill [x0, x1) x [y0, y1) with gray level c."""
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.w, int(x1)), min(self.h, int(y1))
        if x0 >= x1 or y0 >= y1:
            return
        row = bytes([c, c, c]) * (x1 - x0)
        for y in range(y0, y1):
            i = (y * self.w + x0) * 3
            self.px[i:i + len(row)] = row

    def box(self, x0, y0, x1, y1, c=0):
        """1-pixel outline of [x0, x1) x [y0, y1)."""
        self.rect(x0, y0, x1, y0 + 1, c)
        self.rect(x0, y1 - 1, x1, y1, c)
        self.rect(x0, y0, x0 + 1, y1, c)
        self.rect(x1 - 1, y0, x1, y1, c)

    def text(self, x, y, s, scale=2, c=0):
        for ch in s.upper():
            glyph = FONT.get(ch, FONT[" "])
            for r, digit in enumerate(glyph):
                bits = int(digit, 8)
                for col in range(3):
                    if bits & (4 >> col):
                        self.rect(x + col * scale, y + r * scale,
                                  x + (col + 1) * scale, y + (r + 1) * scale, c)
            x += 4 * scale

    def save_png(self, path):
        stride = self.w * 3
        raw = b"".join(b"\x00" + bytes(self.px[y * stride:(y + 1) * stride])
                       for y in range(self.h))

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


def make_figure_png(grid, share_by_hw, path):
    """Same two panels as the matplotlib figure, drawn with the standard library only."""
    W, H = 980, 540
    cv = Canvas(W, H)
    shades = [255, 191, 115]

    title = "SYNTHETIC DATA, TOY COST MODEL OF MOE OVERLAP SCHEDULES"
    cv.text((W - text_w(title, 3)) // 2, 14, title, 3)

    # Left panel: winner map (EP degree on y, lowest at the bottom).
    cell, gx, gy = 40, 90, 130
    nr, nc = len(EP_DEGREES), len(TOKENS)
    cv.text(gx, 60, "FASTEST SCHEDULE, REFERENCE SHAPE, " + REF_HW, 2)
    cv.text(gx, 80, "S = SEQUENTIAL, C = CHUNKED, F = FUSED", 2)
    cv.text(20, 108, "EP DEGREE", 2)
    letters = "SCF"
    for i in range(nr):
        y = gy + (nr - 1 - i) * cell
        lab = str(EP_DEGREES[i])
        cv.text(gx - 8 - text_w(lab, 2), y + (cell - 10) // 2, lab, 2)
        for j in range(nc):
            x = gx + j * cell
            cv.rect(x, y, x + cell, y + cell, shades[grid[i][j]])
            cv.box(x, y, x + cell + 1, y + cell + 1)
            cv.text(x + (cell - 9) // 2, y + (cell - 15) // 2, letters[grid[i][j]], 3)
    bottom = gy + nr * cell
    for j, tok in enumerate(TOKENS):
        lab = str(tok.bit_length() - 1)
        cv.text(gx + j * cell + (cell - text_w(lab, 2)) // 2, bottom + 8, lab, 2)
    xl = "LOG2(TOKENS PER GPU)"
    cv.text(gx + (nc * cell - text_w(xl, 2)) // 2, bottom + 34, xl, 2)
    cv.text(gx, bottom + 90, "TOY ILLUSTRATION ONLY, NOT REAL HARDWARE", 2, 90)

    # Right panel: win share per hardware profile.
    px0, px1, py0, py1 = 650, 950, 130, 430
    cv.text(px0 - 40, 60, "WIN SHARE, ALL SYNTHETIC SHAPES", 2)
    cv.text(px0 - 40, 108, "SHARE OF CONFIGS WHERE FASTEST", 2)
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = py1 - int(round(v * (py1 - py0)))
        lab = ("%.2f" % v).rstrip("0").rstrip(".") if v not in (0.0, 1.0) else str(int(v))
        cv.rect(px0 - 5, y, px0, y + 1, 0)
        cv.text(px0 - 9 - text_w(lab, 2), y - 5, lab, 2)
    ng = len(share_by_hw)
    gw = (px1 - px0) / ng
    bw = 24
    for h, (hname, row) in enumerate(zip(HARDWARE, share_by_hw)):
        cx = px0 + gw * (h + 0.5)
        for k in range(len(STRATEGIES)):
            x0 = int(cx + (k - 1.5) * bw)
            top = py1 - int(round(row[k] * (py1 - py0)))
            if top < py1:
                cv.rect(x0, top, x0 + bw, py1, shades[k])
                cv.box(x0, top, x0 + bw + 1, py1 + 1)
        cv.text(int(cx - text_w(hname, 2) / 2), py1 + 8, hname, 2)
    cv.rect(px0, py0, px0 + 1, py1 + 1, 0)
    cv.rect(px0, py1, px1, py1 + 1, 0)
    xl = "TOY HARDWARE PROFILE"
    cv.text(px0 + (px1 - px0 - text_w(xl, 2)) // 2, py1 + 32, xl, 2)
    lx = px0 - 40
    for k, name in enumerate(STRATEGIES):
        cv.rect(lx, py1 + 64, lx + 14, py1 + 78, shades[k])
        cv.box(lx, py1 + 64, lx + 15, py1 + 79)
        cv.text(lx + 20, py1 + 66, name, 2)
        lx += 24 + text_w(name, 2) + 18

    cv.save_png(path)


def make_figure(grid, share_by_hw, path):
    if HAVE_MPL:
        make_figure_mpl(grid, share_by_hw, path)
        return "matplotlib"
    make_figure_png(grid, share_by_hw, path)
    return "built-in stdlib renderer (matplotlib not available)"


# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    shapes = sample_shapes(rng, N_SHAPES)

    true_t, peak_t, hw_idx = sweep(shapes)
    n = len(true_t)
    ns = len(STRATEGIES)
    best = [min(t) for t in true_t]
    win = [argmin(t) for t in true_t]
    share = [win.count(k) / n for k in range(ns)]
    share_by_hw = []
    for h in range(len(HARDWARE)):
        w_h = [w for w, hi in zip(win, hw_idx) if hi == h]
        share_by_hw.append([w_h.count(k) / len(w_h) for k in range(ns)])

    # Cost of always running one fixed schedule (pick the one with lowest mean slowdown).
    slow = [[t[k] / b for k in range(ns)] for t, b in zip(true_t, best)]
    mean_slow = [mean([s[k] for s in slow]) for k in range(ns)]
    fixed = argmin(mean_slow)
    fixed_col = [s[fixed] for s in slow]

    # Ablation: choose with the peak-only model, then pay the full-model time of that choice.
    pick = [argmin(p) for p in peak_t]
    pslow = [t[p] / b for t, p, b in zip(true_t, pick, best)]
    agree = sum(1 for p, w in zip(pick, win) if p == w) / n

    results = {
        "n_configs": n,
        "share_sequential": round(share[0], 4),
        "share_chunked": round(share[1], 4),
        "share_fused": round(share[2], 4),
        "top_share": round(max(share), 4),
        "best_fixed": STRATEGIES[fixed],
        "fixed_mean_slowdown": round(mean(fixed_col), 4),
        "fixed_max_slowdown": round(max(fixed_col), 4),
        "peak_agree": round(agree, 4),
        "peak_mean_slowdown": round(mean(pslow), 4),
        "peak_max_slowdown": round(max(pslow), 4),
    }
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    renderer = make_figure(winner_map(REF_SHAPE, HARDWARE[REF_HW]), share_by_hw,
                           os.path.join(OUT, "figure.png"))

    print("Toy cost model, synthetic data only. %d configurations." % n)
    print("Win share overall:")
    for k, name in enumerate(STRATEGIES):
        print("  %-10s %.3f" % (name, share[k]))
    print("Win share by toy hardware profile:")
    for h, hname in enumerate(HARDWARE):
        row = "  ".join("%s=%.3f" % (s, share_by_hw[h][k]) for k, s in enumerate(STRATEGIES))
        print("  %-13s %s" % (hname, row))
    print("Best single fixed schedule: %s (mean slowdown %.3fx, worst %.3fx vs per-config best)"
          % (STRATEGIES[fixed], results["fixed_mean_slowdown"], results["fixed_max_slowdown"]))
    print("Peak-only choice agrees with full toy model in %.1f%% of configs" % (100 * agree))
    print("Peak-only choice slowdown: mean %.3fx, worst %.3fx"
          % (results["peak_mean_slowdown"], results["peak_max_slowdown"]))
    print("Figure drawn with: %s" % renderer)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
