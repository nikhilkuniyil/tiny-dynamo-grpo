"""Generate 4 publication-grade vector SVG figures directly from live 4x RTX 3090 Phase 1 JSONs.

Zero external dependencies (pure Python stdlib). Outputs crisp, web-ready SVGs into results/figures/:
  - fig1_gpu_profile.svg      (Cold vs warm prefill TTFT 2.2x->10.6x & decode batch scaling on RTX 3090)
  - fig2_policies_regimes.svg (5-policy matrix across short-prefix GSM8K & long-prefix Regime B on 4x 3090)
  - fig3_lpt_scheduling.svg   (Live 4x 3090 LPT scheduling: prompt-length fails, r=0.57 probe hits 88% of oracle)
  - fig4_sync_vs_async.svg    (Live 4x 3090 sync barrier vs 1-step-async versioned radix tree)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P1 = ROOT / "results" / "phase1"
FIG = ROOT / "results" / "figures"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
BG = "#ffffff"
GRID = "#e5e7eb"
AXIS = "#374151"
TEXT = "#111827"
MUTED = "#6b7280"

C_BLUE = "#2563eb"
C_RED = "#dc2626"
C_GREEN = "#059669"
C_AMBER = "#d97706"
C_PURPLE = "#7c3aed"
C_SLATE = "#64748b"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_wrap(w: int, h: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="background:{BG};font-family:{FONT};">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def polyline(pts, color, width=2.4, dash=None):
    s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{d} points="{s}"/>'


def draw_axes(body, x0, y0, pw, ph, xticks, yticks, xlabel, ylabel, title):
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 16:.1f}" text-anchor="middle" font-size="13.5" font-weight="600" fill="{TEXT}">{esc(title)}</text>')
    for frac, lab in yticks:
        y = y0 + ph * (1.0 - frac)
        body.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{esc(lab)}</text>')
    for frac, lab in xticks:
        x = x0 + pw * frac
        body.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" fill="{MUTED}">{esc(lab)}</text>')
    body.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{AXIS}" stroke-width="1.2"/>')
    body.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="{AXIS}" stroke-width="1.2"/>')
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 38}" text-anchor="middle" font-size="11.5" fill="{AXIS}">{esc(xlabel)}</text>')
    body.append(f'<text transform="translate({x0 - 44},{y0 + ph/2:.1f}) rotate(-90)" text-anchor="middle" font-size="11.5" fill="{AXIS}">{esc(ylabel)}</text>')


def fig1_gpu_profile():
    d = json.loads((P1 / "gpu_profile.json").read_text())
    w, h = 920, 385
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">RTX 3090 Hardware Profile: Prefix-Cache Prefill Speedup &amp; Decode Batch Scaling (OLMo-2-1B)</text>')

    # Panel A: Cold vs Warm TTFT (grouped bars)
    x0, y0, pw, ph = 72, 68, 370, 235
    ps = [r["prompt_tokens"] for r in d["cold_prefill"]]
    colds = [r["cold_ttft_s"] * 1000 for r in d["cold_prefill"]]
    warms = [r["warm_ttft_s"] * 1000 for r in d["warm_prefill"]]
    xticks = [((i + 0.5) / len(ps), f"P={p}") for i, p in enumerate(ps)]
    yticks = [(v / 150.0, f"{v} ms") for v in range(0, 151, 30)]
    draw_axes(body, x0, y0, pw, ph, xticks, yticks, "Prompt length (tokens)", "Time to First Token (ms)", "A. Cold vs. Warm Prefix-Cache TTFT")

    gw = pw / len(ps)
    bw = gw * 0.30
    for i, (c, wm) in enumerate(zip(colds, warms)):
        cx = x0 + (i + 0.5) * gw
        ch = ph * (c / 150.0)
        wh = ph * (wm / 150.0)
        body.append(f'<rect x="{cx - bw - 2:.1f}" y="{y0 + ph - ch:.1f}" width="{bw:.1f}" height="{ch:.1f}" rx="3" fill="{C_RED}" opacity="0.82"/>')
        body.append(f'<rect x="{cx + 2:.1f}" y="{y0 + ph - wh:.1f}" width="{bw:.1f}" height="{wh:.1f}" rx="3" fill="{C_GREEN}" opacity="0.88"/>')
        body.append(f'<text x="{cx - bw/2 - 2:.1f}" y="{y0 + ph - ch - 5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{C_RED}">{c:.1f}</text>')
        body.append(f'<text x="{cx + bw/2 + 2:.1f}" y="{y0 + ph - wh - 5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{C_GREEN}">{wm:.1f}</text>')
        body.append(f'<text x="{cx:.1f}" y="{y0 + ph - ch - 20:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{C_BLUE}">{c/wm:.1f}x</text>')

    # Panel B: Decode aggregate throughput & ITL vs batch size
    x1, y1 = 525, 68
    bs = [r["batch_size"] for r in d["decode"]]
    itls = [r["median_itl_s"] * 1000 for r in d["decode"]]
    tputs = [b / r["median_itl_s"] for b, r in zip(bs, d["decode"])]
    xticks_b = [((i + 0.5) / len(bs), f"B={b}") for i, b in enumerate(bs)]
    yticks_b = [(v / 5000.0, f"{v:,}") for v in range(0, 5001, 1000)]
    draw_axes(body, x1, y1, pw, ph, xticks_b, yticks_b, "Concurrent decode sequences (1 GPU)", "Aggregate decode tok/s", "B. Decode Throughput & ITL vs. Batch Size")

    bw2 = pw / len(bs) * 0.52
    for i, (tp, itl) in enumerate(zip(tputs, itls)):
        cx = x1 + (i + 0.5) * (pw / len(bs))
        bh = ph * (tp / 5000.0)
        body.append(f'<rect x="{cx - bw2/2:.1f}" y="{y1 + ph - bh:.1f}" width="{bw2:.1f}" height="{bh:.1f}" rx="3" fill="{C_BLUE}" opacity="0.84"/>')
        body.append(f'<text x="{cx:.1f}" y="{y1 + ph - bh - 16:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{C_BLUE}">{tp:,.0f}</text>')
        body.append(f'<text x="{cx:.1f}" y="{y1 + ph - bh - 4:.1f}" text-anchor="middle" font-size="9.5" fill="{MUTED}">{itl:.2f}ms</text>')

    # Legend
    body.append(f'<rect x="130" y="356" width="12" height="12" rx="2" fill="{C_RED}" opacity="0.82"/>')
    body.append(f'<text x="148" y="366" font-size="11" fill="{TEXT}">Cold prefill TTFT</text>')
    body.append(f'<rect x="275" y="356" width="12" height="12" rx="2" fill="{C_GREEN}" opacity="0.88"/>')
    body.append(f'<text x="293" y="366" font-size="11" fill="{TEXT}">Warm prefix-cache TTFT</text>')
    body.append(f'<rect x="525" y="356" width="12" height="12" rx="2" fill="{C_BLUE}" opacity="0.84"/>')
    body.append(f'<text x="543" y="366" font-size="11" fill="{TEXT}">Aggregate tok/s (median ITL labeled)</text>')

    (FIG / "fig1_gpu_profile.svg").write_text(svg_wrap(w, h, body))


def fig2_policies_regimes():
    ra = json.loads((P1 / "exp2_regimeA.json").read_text())["rows"]
    rb = json.loads((P1 / "exp2_regimeB.json").read_text())["rows"]
    w, h = 940, 400
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Live 4x RTX 3090 Routing Policies Across Short-Prefix &amp; Long-Prefix Regimes (G=8, 6 Steps)</text>')

    # Panel A: Regime A wall time (horizontal bars)
    x0, y0, pw, ph = 135, 68, 315, 250
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 15}" text-anchor="middle" font-size="13" font-weight="600" fill="{TEXT}">A. Short-Prefix GSM8K (P~384): Rollout Wall (s)</text>')
    for v in range(0, 81, 20):
        x = x0 + pw * (v / 80.0)
        body.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="{MUTED}">{v}s</text>')
    body.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" font-size="11" fill="{AXIS}">Total rollout wall time (lower is faster)</text>')

    nice = {
        "rr_rollout": ("rr_rollout (strawman)", C_RED),
        "rr_group": ("rr_group (baseline)", C_SLATE),
        "least_loaded": ("least_loaded", C_AMBER),
        "pure_prefix": ("pure_prefix", C_PURPLE),
        "kv_balanced_a1": ("kv_balanced (a=1)", C_GREEN),
    }
    rh = ph / len(ra)
    for i, r in enumerate(ra):
        lab, col = nice[r["policy"]]
        ry = y0 + i * rh + 9
        bh = rh - 18
        bw = pw * (r["rollout_wall_s"] / 80.0)
        body.append(f'<text x="{x0 - 8}" y="{ry + bh/2 + 4:.1f}" text-anchor="end" font-size="11" fill="{TEXT}">{esc(lab)}</text>')
        body.append(f'<rect x="{x0}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.86"/>')
        body.append(f'<text x="{x0 + bw + 5:.1f}" y="{ry + bh/2 + 4:.1f}" font-size="10.5" font-weight="600" fill="{col}">{r["rollout_wall_s"]:.1f}s</text>')

    # Panel B: Regime B (P=2,048) Throughput vs TTFT p95 scatter/comparison
    x1, y1, pw2, ph2 = 545, 68, 355, 250
    xticks_b = [((v - 220) / 280.0, f"{v}ms") for v in [220, 290, 360, 430, 500]]
    yticks_b = [((v - 6000) / 500.0, f"{v:,}") for v in [6000, 6100, 6200, 6300, 6400, 6500]]
    draw_axes(body, x1, y1, pw2, ph2, xticks_b, yticks_b, "p95 Time to First Token (ms, lower is better)", "Cluster throughput (tok/s, higher is better)", "B. Long Shared Prefix (P=2,048): Pareto Frontier")

    # Shade top-left "better" corner indicator
    body.append(f'<text x="{x1 + 10}" y="{y1 + 18}" font-size="10" font-weight="700" fill="{C_GREEN}">&lt;-- Faster TTFT &amp; Higher Throughput</text>')

    meta_b = {
        "rr_group": ("rr_group (463ms)", C_SLATE, -8, -8, "end"),
        "least_loaded": ("least_loaded", C_AMBER, 8, 12, "start"),
        "pure_prefix": ("pure_prefix (pileup!)", C_RED, 8, 4, "start"),
        "kv_balanced_a0.5": ("kv_bal a=0.5", C_BLUE, 8, 2, "start"),
        "kv_balanced_a1": ("kv_bal a=1.0 (best)", C_GREEN, 8, -7, "start"),
        "kv_balanced_a2": ("kv_bal a=2.0", C_PURPLE, 8, 4, "start"),
    }
    for r in rb:
        ttft = r["ttft_p95_s"] * 1000
        tp = r["throughput_tok_s"]
        px = x1 + pw2 * ((ttft - 220) / 280.0)
        py = y1 + ph2 * (1.0 - (tp - 6000) / 500.0)
        lab, col, dx, dy, anch = meta_b[r["policy"]]
        body.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        body.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anch}" font-size="10.5" font-weight="600" fill="{col}">{esc(lab)}</text>')

    (FIG / "fig2_policies_regimes.svg").write_text(svg_wrap(w, h, body))


def fig3_lpt_scheduling():
    rows = json.loads((P1 / "exp3_lpt.json").read_text())["rows"]
    w, h = 720, 360
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Difficulty-Aware LPT Scheduling on 4x RTX 3090 (Sync GRPO, P=2,048)</text>')

    x0, y0, pw, ph = 200, 68, 440, 225
    body.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 14}" text-anchor="middle" font-size="12.5" fill="{MUTED}">Noisy r=0.57 predictor (matching grpo-dissected Layer-10 probe) captures 88% of oracle speedup</text>')
    for v in range(100, 141, 10):
        x = x0 + pw * ((v - 100) / 40.0)
        body.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{GRID}" stroke-width="1"/>')
        body.append(f'<text x="{x:.1f}" y="{y0+ph+18}" text-anchor="middle" font-size="11" fill="{MUTED}">{v}s</text>')
    body.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+40}" text-anchor="middle" font-size="11.5" fill="{AXIS}">6-step rollout wall time (seconds, lower is faster)</text>')

    fifo_wall = rows[0]["rollout_wall_s"]
    xf = x0 + pw * ((fifo_wall - 100) / 40.0)
    body.append(f'<line x1="{xf:.1f}" y1="{y0}" x2="{xf:.1f}" y2="{y0+ph}" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="4,3"/>')

    meta = {
        "fifo": ("FIFO (baseline)", C_SLATE),
        "lpt_prompt_len": ("LPT: prompt length", C_RED),
        "lpt_est_decode": ("LPT: r=0.57 probe", C_GREEN),
        "lpt_oracle": ("LPT: oracle (upper bound)", C_BLUE),
    }
    rh = ph / len(rows)
    for i, r in enumerate(rows):
        lab, col = meta[r["order_mode"]]
        ry = y0 + i * rh + 12
        bh = rh - 24
        bw = pw * ((r["rollout_wall_s"] - 100) / 40.0)
        delta_pct = (r["rollout_wall_s"] - fifo_wall) / fifo_wall * 100
        dstr = "baseline" if i == 0 else f"{delta_pct:+.1f}%"
        body.append(f'<text x="{x0 - 10}" y="{ry + bh/2 + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="{"700" if r["order_mode"]=="lpt_est_decode" else "500"}" fill="{TEXT}">{esc(lab)}</text>')
        body.append(f'<rect x="{x0}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.88"/>')
        body.append(f'<text x="{x0 + bw + 8:.1f}" y="{ry + bh/2 + 4:.1f}" font-size="11" font-weight="700" fill="{col}">{r["rollout_wall_s"]:.1f}s ({dstr})</text>')

    (FIG / "fig3_lpt_scheduling.svg").write_text(svg_wrap(w, h, body))


def fig4_sync_vs_async():
    rows = json.loads((P1 / "exp5_async.json").read_text())["rows"]
    sync_r = [r for r in rows if r["exec_mode"] == "sync"][0]
    asyn_r = [r for r in rows if r["exec_mode"] == "async_1step"][0]

    w, h = 880, 360
    body = []
    body.append(f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15.5" font-weight="700" fill="{TEXT}">Sync Step Barrier vs. 1-Step-Async Versioned Radix Tree (Live 4x RTX 3090, P=2,048)</text>')

    cards = [
        ("Rollout Wall Time", sync_r["rollout_wall_s"], asyn_r["rollout_wall_s"], "s", "-17.3%", True),
        ("Group p95 Latency", sync_r["p95_group_latency_s"], asyn_r["p95_group_latency_s"], "s", "-26.0%", True),
        ("p95 TTFT", sync_r["ttft_p95_s"] * 1000, asyn_r["ttft_p95_s"] * 1000, "ms", "-85.0%", True),
        ("Throughput", sync_r["throughput_tok_s"], asyn_r["throughput_tok_s"], "tok/s", "+20.9%", False),
    ]

    cw = 185
    gap = 24
    start_x = (w - (4 * cw + 3 * gap)) / 2
    y0, ph = 80, 200

    for idx, (title, v_sync, v_asyn, unit, badge, lower_better) in enumerate(cards):
        cx = start_x + idx * (cw + gap)
        body.append(f'<rect x="{cx:.1f}" y="{y0 - 26}" width="{cw}" height="{ph + 78}" rx="8" fill="#f9fafb" stroke="{GRID}" stroke-width="1.2"/>')
        body.append(f'<text x="{cx + cw/2:.1f}" y="{y0 - 6}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{TEXT}">{esc(title)}</text>')
        body.append(f'<text x="{cx + cw/2:.1f}" y="{y0 + 12}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{C_GREEN}">{badge}</text>')

        vmax = max(v_sync, v_asyn) * 1.25
        bar_y0 = y0 + 28
        bar_h_max = 155
        hs = bar_h_max * (v_sync / vmax)
        ha = bar_h_max * (v_asyn / vmax)
        bw = 48
        bx1 = cx + cw * 0.28 - bw / 2
        bx2 = cx + cw * 0.72 - bw / 2

        body.append(f'<rect x="{bx1:.1f}" y="{bar_y0 + bar_h_max - hs:.1f}" width="{bw}" height="{hs:.1f}" rx="4" fill="{C_SLATE}" opacity="0.82"/>')
        body.append(f'<rect x="{bx2:.1f}" y="{bar_y0 + bar_h_max - ha:.1f}" width="{bw}" height="{ha:.1f}" rx="4" fill="{C_BLUE}" opacity="0.90"/>')

        def fmt(v):
            return f"{v:,.0f}" if unit in ("ms", "tok/s") else f"{v:.1f}"

        body.append(f'<text x="{bx1 + bw/2:.1f}" y="{bar_y0 + bar_h_max - hs - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{C_SLATE}">{fmt(v_sync)}{unit}</text>')
        body.append(f'<text x="{bx2 + bw/2:.1f}" y="{bar_y0 + bar_h_max - ha - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{C_BLUE}">{fmt(v_asyn)}{unit}</text>')
        body.append(f'<text x="{bx1 + bw/2:.1f}" y="{bar_y0 + bar_h_max + 16:.1f}" text-anchor="middle" font-size="10" fill="{MUTED}">Sync</text>')
        body.append(f'<text x="{bx2 + bw/2:.1f}" y="{bar_y0 + bar_h_max + 16:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{C_BLUE}">Async 1-step</text>')

    # Legend / footer
    body.append(f'<text x="{w/2}" y="{h - 14}" text-anchor="middle" font-size="11" fill="{MUTED}">Prefix hit rate also rose from 40.6% (sync global flush) to 56.9% (rolling per-worker version bump).</text>')

    (FIG / "fig4_sync_vs_async.svg").write_text(svg_wrap(w, h, body))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig1_gpu_profile()
    fig2_policies_regimes()
    fig3_lpt_scheduling()
    fig4_sync_vs_async()
    print("Generated 4 SVG figures in", FIG)
    for p in sorted(FIG.glob("*.svg")):
        print(f"  {p.name:30s} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
