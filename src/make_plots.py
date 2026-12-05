#!/usr/bin/env python3
"""
src/make_plots.py — Generate publication-grade SVG + Retina PNG chart
(`assets/labs_merit_factor_frontier.png`) for v1.1.0 (148 verified improvements)
from data/new_records_verified.tsv and data/audited_baseline_2026.tsv.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tsv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(line.split("\t"))
    return rows


def build_svg(new_recs, base_map):
    W, H = 1240, 690
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<style>',
        'text { font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif; }',
        '.title { font-size: 20px; font-weight: 700; fill: #f1f5f9; }',
        '.subtitle { font-size: 12.2px; fill: #94a3b8; }',
        '.ptitle { font-size: 14.2px; font-weight: 600; fill: #e2e8f0; }',
        '.axis { font-size: 11px; fill: #94a3b8; }',
        '.label { font-size: 10.3px; font-weight: 600; fill: #38bdf8; }',
        '.label2 { font-size: 10.3px; font-weight: 600; fill: #a78bfa; }',
        '.legend { font-size: 11.5px; fill: #cbd5e1; }',
        '</style>',
        '</defs>',
        f'<rect width="{W}" height="{H}" rx="12" fill="#0f172a"/>',
        f'<text x="36" y="40" class="title">{len(new_recs)} Verified Improvements Over Checked 2026 LABS Baselines (v1.1.0)</text>',
        '<text x="36" y="61" class="subtitle">Pure-integer O(L^2) verified merit factor F = L^2 / (2E) strictly beating audited public literature (Dimitrov 2022, ERK 2025, Vega A100 2026, mdayan8) &amp; 4.58M algebraic constructions/L</text>',
    ]

    def draw_panel(px, py, pw, ph, title, x_min, x_max, y_min, y_max, x_ticks, y_ticks, pts_new, pts_base_line, callouts, bands=None):
        def sx(x):
            return px + (x - x_min) / (x_max - x_min) * pw

        def sy(y):
            return py + ph - (y - y_min) / (y_max - y_min) * ph

        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#1e293b" stroke="#334155" stroke-width="1"/>')
        svg.append(f'<text x="{px + 12}" y="{py - 10}" class="ptitle">{title}</text>')

        if bands:
            for bx1, bx2, col, txt in bands:
                x1, x2 = sx(bx1), sx(bx2)
                svg.append(f'<rect x="{x1:.1f}" y="{py + 4}" width="{x2 - x1:.1f}" height="{ph - 8}" fill="{col}" opacity="0.07"/>')
                svg.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{py + ph - 12:.1f}" text-anchor="middle" style="font-size:10px;fill:{col};">{txt}</text>')

        for yt in y_ticks:
            yy = sy(yt)
            svg.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>')
            svg.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yt:.1f}</text>')
        for xt in x_ticks:
            xx = sx(xt)
            svg.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>')
            svg.append(f'<text x="{xx:.1f}" y="{py + ph + 18}" text-anchor="middle" class="axis">{xt}</text>')

        svg.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 38}" text-anchor="middle" class="axis">Sequence Length L</text>')
        svg.append(f'<text x="{px - 42}" y="{py + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 {px - 42} {py + ph / 2:.1f})" class="axis">Merit Factor F = L² / (2E)</text>')

        if pts_base_line:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts_base_line))
            svg.append(f'<path d="{d}" fill="none" stroke="#64748b" stroke-width="1.8" opacity="0.85"/>')

        for L, F_new, F_old in pts_new:
            xx = sx(L)
            y1, y2 = sy(F_old), sy(F_new)
            svg.append(f'<line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y2:.1f}" stroke="#22d3ee" stroke-width="1.4" opacity="0.7"/>')
            svg.append(f'<circle cx="{xx:.1f}" cy="{y1:.1f}" r="2.6" fill="#94a3b8"/>')
            svg.append(f'<circle cx="{xx:.1f}" cy="{y2:.1f}" r="3.6" fill="#38bdf8" stroke="#0f172a" stroke-width="0.8"/>')

        for L, F_new, text, dx, dy in callouts:
            xx, yy = sx(L), sy(F_new)
            svg.append(f'<line x1="{xx:.1f}" y1="{yy:.1f}" x2="{xx + dx:.1f}" y2="{yy + dy:.1f}" stroke="#38bdf8" stroke-width="1" opacity="0.75"/>')
            svg.append(f'<text x="{xx + dx + (4 if dx >= 0 else -4):.1f}" y="{yy + dy + 3:.1f}" text-anchor="{"start" if dx >= 0 else "end"}" class="label">{text}</text>')

    # Panel A: Mid-length L=200..455 (86 lengths!)
    pts_a = [(r["L"], r["F"], r["prev_F"]) for r in new_recs if r["L"] < 450]
    callouts_a = [
        (251, 9.2730, "L=251 (odd): 9.27", 14, -10),
        (240, 9.1837, "L=240: 9.18 (+0.94)", -12, -16),
        (256, 8.7242, "L=256 (2⁸): 8.72", 18, -6),
        (274, 8.6713, "L=274: 8.67 (+1.49!)", 18, 4),
        (294, 7.9577, "L=294: 7.96 (+0.63)", 16, -6),
        (361, 7.7980, "L=361 (odd): 7.80", 10, -14),
        (449, 7.5269, "L=449 (vs ERK25)", -10, -18),
    ]
    draw_panel(
        68, 112, 520, 476,
        f"A. Mid-Length Breakthroughs ({len(pts_a)} lengths, L = 200–449; 7 with F &gt; 9.0)",
        195, 458, 6.8, 9.50,
        [200, 250, 300, 350, 400, 450],
        [7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
        pts_a, [], callouts_a,
    )

    # Panel B: Long-length frontier L=525..674 (62 lengths!)
    pts_b = [(r["L"], r["F"], r["prev_F"]) for r in new_recs if r["L"] >= 525]
    base_b = [(L, base_map[L]) for L in range(526, 671) if L in base_map]
    callouts_b = [
        (528, 7.0585, "L=528: 7.06", 10, -14),
        (536, 6.5212, "L=536: +0.150", 10, -16),
        (566, 6.4549, "L=566: 6.455", -8, -20),
        (589, 6.4326, "L=589: 6.433 (-596E)", 10, -22),
        (651, 6.3517, "L=639–670: 10 new", 2, -32),
    ]
    bands_b = [
        (537, 566, "#38bdf8", "Gap 537–566 (22)"),
        (587, 607, "#a78bfa", "587–607 (17)"),
        (639, 670, "#34d399", "639–670 (10)"),
    ]
    draw_panel(
        664, 112, 540, 476,
        f"B. Long-Length Open-Gap &amp; Basin-Escape Breakthroughs ({len(pts_b)} lengths, L = 528–670)",
        524, 675, 6.18, 7.36,
        [530, 550, 570, 590, 610, 630, 650, 670],
        [6.2, 6.4, 6.6, 6.8, 7.0, 7.2],
        pts_b, base_b, callouts_b, bands=bands_b,
    )

    ly = H - 24
    svg.append(f'<circle cx="46" cy="{ly - 4}" r="4.5" fill="#38bdf8"/>')
    svg.append(f'<text x="58" y="{ly}" class="legend">Verified Improvement (this work, {len(new_recs)} lengths, 0 errors)</text>')
    svg.append(f'<circle cx="450" cy="{ly - 4}" r="3.6" fill="#94a3b8"/>')
    svg.append(f'<text x="462" y="{ly}" class="legend">Strictest Prior Audited Baseline (published papers + 4.58M Legendre/Jacobi/JKS sweep)</text>')
    svg.append(f'<line x1="1015" y1="{ly - 4}" x2="1040" y2="{ly - 4}" stroke="#22d3ee" stroke-width="2"/>')
    svg.append(f'<text x="1048" y="{ly}" class="legend">Verified Gain ΔF</text>')

    svg.append('</svg>')
    return "\n".join(svg)


def main():
    raw_new = load_tsv(os.path.join(ROOT, "data", "new_records_verified.tsv"))
    new_recs = [
        {"L": int(p[0]), "E": int(p[1]), "F": float(p[2]), "prev_E": int(p[3]), "prev_F": float(p[4]), "dF": float(p[6])}
        for p in raw_new
    ]
    raw_base = load_tsv(os.path.join(ROOT, "data", "audited_baseline_2026.tsv"))
    base_map = {int(p[0]): float(p[2]) for p in raw_base}

    svg_str = build_svg(new_recs, base_map)
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    svg_path = os.path.join(ROOT, "assets", "labs_merit_factor_frontier.svg")
    png_path = os.path.join(ROOT, "assets", "labs_merit_factor_frontier.png")
    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg_str)

    import resvg_py
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, zoom=2)
    with open(png_path, "wb") as f:
        f.write(png_bytes)
    print(f"Wrote {svg_path} and {png_path} ({len(png_bytes):,} bytes) for {len(new_recs)} records")


if __name__ == "__main__":
    main()
