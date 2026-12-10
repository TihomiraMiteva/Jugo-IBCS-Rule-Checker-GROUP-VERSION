#!/usr/bin/env python3
"""
generate_rule_a_charts.py
=========================
Synthetic chart generator for the Jugo IBCS Rule A pilot.

Creates business charts (clean or with Rule A violations) together with
YOLO bounding-box labels, a manifest and a data.yaml, ready for Ultralytics
YOLO or for import into Roboflow.

Pilot classes (same order as the annotation guide):
    0  colored_background   -> box = the whole coloured chart area
    1  gridlines            -> box = the plot area that contains the grid lines
    2  frame                -> box = the full chart boundary

Note: these are DETECTION classes, not violation verdicts. The rule engine
decides later whether a detection breaks IBCS (e.g. grid lines are allowed in
small multiples).

Usage
-----
    pip install matplotlib numpy pillow
    python generate_rule_a_charts.py --n 200 --preview 30          # quick test
    python generate_rule_a_charts.py --n 10000 --workers 8           # full run

Output
------
    dataset_rule_a/
        compliant/
            images/{train,val,test}/*.png
            labels/{train,val,test}/*.txt     (empty files: no boxes)
        non_compliant/
            images/{train,val,test}/*.png
            labels/{train,val,test}/*.txt     (YOLO: class cx cy w h, normalised)
        manifest.csv                      (one row per image)
        data.yaml                         (for Ultralytics YOLO)
        preview/                          (images with boxes drawn, if --preview)
"""

import argparse
import csv
import hashlib
import os
import random
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CLASSES = ["colored_background", "gridlines", "frame"]

# Backgrounds that clearly count as "coloured". Very light greys are left out
# on purpose: whether they are a violation is a hard case for the team to decide.
DARK_BG = ["#1B2A41", "#0F172A", "#202124", "#111111", "#2D2D3A",
           "#1E3A5F", "#263238", "#3B1F2B", "#14213D", "#2B2D42"]
TINT_BG = ["#DCE6F2", "#E8F1E4", "#F6EBD9", "#FCE4EC", "#E3F2FD",
           "#EDE7F6", "#FFF3CD", "#D9EAD3", "#CFE2F3", "#F4CCCC"]
MID_BG = ["#4A6FA5", "#5B8C5A", "#C0504D", "#8064A2", "#4BACC6", "#F79646"]
WHITE_BG = ["#FFFFFF", "#FFFFFF", "#FFFFFF", "#FDFDFD"]

IBCS_GREYS = ["#404040", "#7F7F7F", "#BFBFBF", "#D9D9D9"]
IBCS_GREYS_ON_DARK = ["#E6E6E6", "#B0B0B0", "#808080", "#5A5A5A"]
PALETTES = [
    ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"],
    ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000", "#5B9BD5"],   # Excel-like
    ["#01B8AA", "#374649", "#FD625E", "#F2C80F", "#5F6B6D"],   # Power BI-like
    ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"],   # Tableau-like
    ["#00A6D6", "#7FC97F", "#BEAED4", "#FDC086", "#386CB0"],
]

MEASURES = ["Revenue", "Sales", "Gross profit", "EBIT", "Costs", "Orders",
            "Net income", "Headcount", "Margin", "Cash flow", "Umsatz", "Omzet"]
UNITS = ["in mEUR", "in kEUR", "in EUR", "in units", "in mUSD", "in k"]
ENTITIES = ["", "Company A, ", "Region North, ", "Retail, ", "Group, ",
            "Business Unit B, ", "Jugo Demo, "]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
ITEMS = ["Product A", "Product B", "Product C", "Product D", "Product E",
         "Product F", "Germany", "France", "Netherlands", "Belgium", "Spain",
         "Italy", "North", "South", "East", "West", "Online", "Stores"]
CHART_TYPES = ["column", "bar", "line", "stacked", "combo"]
CHART_WEIGHTS = [0.30, 0.20, 0.20, 0.15, 0.15]
FONTS = ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica", "Segoe UI", "Calibri", "Verdana"]
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [f for f in FONTS if f in _installed] or ["DejaVu Sans"]   # neutral sans-serif only


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def luminance(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def is_dark(hex_color):
    return luminance(hex_color) < 0.45


def split_for(seed, group_id):
    """Deterministic 70/15/15 split per group, so matched pairs never cross splits."""
    h = int(hashlib.md5(f"{seed}-{group_id}".encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


def pick_bg_color(rng):
    r = rng.random()
    if r < 0.5:
        return rng.choice(DARK_BG)
    if r < 0.85:
        return rng.choice(TINT_BG)
    return rng.choice(MID_BG)


# --------------------------------------------------------------------------
# Chart specification (shared by both images of a matched pair)
# --------------------------------------------------------------------------
def make_spec(rng):
    chart = rng.choices(CHART_TYPES, CHART_WEIGHTS)[0]
    width = rng.randint(500, 1400)
    height = int(width * rng.uniform(0.55, 0.9))

    if chart == "bar":
        cats = rng.sample(ITEMS, rng.randint(4, 8))
    elif rng.random() < 0.7:
        n = rng.randint(5, 12)
        start = rng.randint(0, 12 - n)
        cats = MONTHS[start:start + n]
    else:
        cats = QUARTERS[:] if rng.random() < 0.5 else [f"{q} {y}" for y in (25, 26) for q in QUARTERS]

    n_series = {"stacked": rng.randint(2, 4), "combo": 2,
                "line": rng.choice([1, 1, 2, 3])}.get(chart, 1)
    base = rng.uniform(20, 900)
    series = []
    for _ in range(n_series):
        level = base * rng.uniform(0.4, 1.2)
        vals, v = [], level
        for _ in cats:
            v = max(level * 0.2, v * rng.uniform(0.85, 1.18))
            vals.append(round(v, 0 if base > 50 else 1))
        series.append(vals)

    ibcs_palette = rng.random() < 0.45
    palette = IBCS_GREYS if ibcs_palette else rng.choice(PALETTES)

    return {
        "chart": chart, "width": width, "height": height, "cats": cats,
        "series": series, "ibcs_palette": ibcs_palette, "palette": palette,
        "highlight": rng.random() < 0.25,
        "title": f"{rng.choice(ENTITIES)}{rng.choice(MEASURES)}",
        "subtitle": f"{rng.choice(UNITS)}, AC {rng.choice(['2024', '2025', '2026'])}",
        "margin": rng.uniform(0.02, 0.06),
        "font": rng.choice(FONTS),
        "font_scale": rng.uniform(0.85, 1.2),
        "labels_with_grid": rng.random() < 0.6,
        "bar_width": rng.uniform(0.5, 0.75),
        "white": rng.choice(WHITE_BG),
    }


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def render(spec, violations, bg_variant, bg_color, frame_style, grid_style, path):
    """Draw one chart and return its YOLO label lines."""
    W, H = spec["width"], spec["height"]
    m = spec["margin"]
    plt.rcParams["font.family"] = spec["font"]
    base_pt = 11 * (W / 900) * spec["font_scale"]

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    white = spec["white"]

    colored = "colored_background" in violations
    # what is behind the text outside / inside the plot area
    outside_bg = bg_color if colored and bg_variant in ("figure", "card") else white
    inside_bg = bg_color if colored else white
    fig.patch.set_facecolor(bg_color if colored and bg_variant == "figure" else white)

    text_out = "#EDEDED" if is_dark(outside_bg) else "#1C1C1C"
    text_out_sub = "#B8B8B8" if is_dark(outside_bg) else "#5F5F5F"
    text_in = "#EDEDED" if is_dark(inside_bg) else "#1C1C1C"

    palette = spec["palette"]
    if spec["ibcs_palette"] and is_dark(inside_bg):
        palette = IBCS_GREYS_ON_DARK

    # Panel = chart boundary (used for card background and frame)
    panel = (m, m, 1 - 2 * m, 1 - 2 * m)
    if colored and bg_variant == "card":
        fig.add_artist(Rectangle(panel[:2], panel[2], panel[3], transform=fig.transFigure,
                                 facecolor=bg_color, edgecolor="none", zorder=-10))

    chart = spec["chart"]
    left = m + (0.20 if chart == "bar" else 0.08)
    if "gridlines" in violations and chart != "bar":
        left += 0.04  # room for value-axis tick labels
    bottom = m + (0.08 if chart == "bar" else 0.12)
    top = 1 - m - 0.20
    right = 1 - m - 0.04
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    if colored and bg_variant == "plot":
        ax.set_facecolor(bg_color)
    else:
        ax.patch.set_alpha(0)

    # Title (IBCS-style: entity, measure / unit, scenario, period)
    fig.text(m + 0.02, 1 - m - 0.06, spec["title"], fontsize=base_pt * 1.35,
             fontweight="bold", color=text_out, va="top")
    fig.text(m + 0.02, 1 - m - 0.12, spec["subtitle"], fontsize=base_pt * 1.1,
             color=text_out_sub, va="top")

    cats, series = spec["cats"], spec["series"]
    x = list(range(len(cats)))
    show_labels = ("gridlines" not in violations) or spec["labels_with_grid"]
    label_fs = base_pt * 0.95

    def fmt(v):
        return f"{v:,.0f}" if abs(v) >= 10 else f"{v:.1f}"

    def col(i):
        c = palette[i % len(palette)]
        return c

    if chart in ("column", "combo"):
        vals = series[0]
        colors = [col(0)] * len(vals)
        if spec["highlight"]:
            colors[-1] = "#1F5FBF" if not is_dark(inside_bg) else "#6FA3F0"
        ax.bar(x, vals, width=spec["bar_width"], color=colors, zorder=3)
        vmax = max(vals)
        if chart == "combo":
            ax.plot(x, series[1], color=col(1) if not spec["ibcs_palette"] else "#1F5FBF",
                    marker="o", lw=2, zorder=4)
            vmax = max(vmax, max(series[1]))
        if show_labels:
            for xi, v in zip(x, vals):
                ax.text(xi, v + vmax * 0.02, fmt(v), ha="center", va="bottom",
                        fontsize=label_fs, color=text_in, zorder=5)
        ax.set_ylim(0, vmax * 1.18)
        ax.set_xticks(x, cats, fontsize=base_pt, color=text_out)

    elif chart == "stacked":
        bottoms = [0] * len(cats)
        for i, vals in enumerate(series):
            ax.bar(x, vals, bottom=bottoms, width=spec["bar_width"], color=col(i), zorder=3)
            bottoms = [b + v for b, v in zip(bottoms, vals)]
        vmax = max(bottoms)
        if show_labels:
            for xi, v in zip(x, bottoms):
                ax.text(xi, v + vmax * 0.02, fmt(v), ha="center", va="bottom",
                        fontsize=label_fs, color=text_in, zorder=5)
        ax.set_ylim(0, vmax * 1.18)
        ax.set_xticks(x, cats, fontsize=base_pt, color=text_out)

    elif chart == "line":
        vmax = max(max(s) for s in series)
        for i, vals in enumerate(series):
            ax.plot(x, vals, color=col(i), lw=2.2, marker="o", ms=4, zorder=3)
            if show_labels:
                pts = range(len(vals)) if len(series) == 1 else [len(vals) - 1]
                for j in pts:
                    ax.text(x[j], vals[j] + vmax * 0.03, fmt(vals[j]), ha="center",
                            va="bottom", fontsize=label_fs, color=text_in, zorder=5)
        ax.set_ylim(0, vmax * 1.2)
        ax.set_xlim(-0.4, len(cats) - 0.6)
        ax.set_xticks(x, cats, fontsize=base_pt, color=text_out)

    elif chart == "bar":
        vals = series[0]
        y = list(range(len(cats)))
        colors = [col(0)] * len(vals)
        if spec["highlight"]:
            colors[vals.index(max(vals))] = "#1F5FBF" if not is_dark(inside_bg) else "#6FA3F0"
        ax.barh(y, vals, height=spec["bar_width"], color=colors, zorder=3)
        vmax = max(vals)
        if show_labels:
            for yi, v in zip(y, vals):
                ax.text(v + vmax * 0.015, yi, fmt(v), ha="left", va="center",
                        fontsize=label_fs, color=text_in, zorder=5)
        ax.set_xlim(0, vmax * 1.18)
        ax.set_yticks(y, cats, fontsize=base_pt, color=text_out)
        ax.invert_yaxis()

    # ---- Axes styling: IBCS-clean by default -------------------------------
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    axis_color = text_out
    value_axis = "x" if chart == "bar" else "y"
    if chart == "bar":
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(axis_color)
    else:
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(axis_color)
    ax.tick_params(axis="both", length=0, colors=axis_color)

    if "gridlines" in violations:
        # SI 3.1: value axis with tick labels + grid lines
        g_color = grid_style["color_dark"] if is_dark(inside_bg) else grid_style["color_light"]
        ax.grid(axis=value_axis, color=g_color, linewidth=grid_style["lw"],
                linestyle=grid_style["ls"], zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis=value_axis, labelsize=base_pt * 0.9, colors=axis_color)
        if grid_style["axis_line"]:
            spine = "bottom" if chart == "bar" else "left"
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color(axis_color)
    else:
        if chart == "bar":
            ax.set_xticks([])
        else:
            ax.set_yticks([])

    if "frame" in violations:
        fig.add_artist(Rectangle(panel[:2], panel[2], panel[3], transform=fig.transFigure,
                                 fill=False, edgecolor=frame_style["color"],
                                 linewidth=frame_style["lw"], zorder=10))

    # ---- Bounding boxes ---------------------------------------------------
    fig.canvas.draw()
    labels = []

    def add_box(cls_name, x0, y0, x1, y1):
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        cx = (x0 + x1) / 2 / W
        cy = 1 - (y0 + y1) / 2 / H          # display origin is bottom-left
        labels.append(f"{CLASSES.index(cls_name)} {cx:.6f} {cy:.6f} "
                      f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")

    px_panel = (panel[0] * W, panel[1] * H, (panel[0] + panel[2]) * W, (panel[1] + panel[3]) * H)
    ax_box = ax.get_window_extent()

    if colored:
        if bg_variant == "figure":
            add_box("colored_background", 0, 0, W, H)
        elif bg_variant == "card":
            add_box("colored_background", *px_panel)
        else:
            add_box("colored_background", ax_box.x0, ax_box.y0, ax_box.x1, ax_box.y1)
    if "gridlines" in violations:
        add_box("gridlines", ax_box.x0, ax_box.y0, ax_box.x1, ax_box.y1)
    if "frame" in violations:
        pad = frame_style["lw"] * 100 / 72 / 2 + 1
        add_box("frame", px_panel[0] - pad, px_panel[1] - pad, px_panel[2] + pad, px_panel[3] + pad)

    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    return labels


# --------------------------------------------------------------------------
# Planning and workers
# --------------------------------------------------------------------------
def plan_group(rng, pair_share, clean_share):
    """Return the list of violation sets to render for one chart spec."""
    if rng.random() < pair_share:
        return [set(), {rng.choice(CLASSES)}]            # matched pair
    if rng.random() < clean_share:
        return [set()]                                    # clean image
    k = rng.choices([1, 2, 3], [0.5, 0.35, 0.15])[0]
    return [set(rng.sample(CLASSES, k))]                  # mixed violations


def work(task):
    group_id, variants, is_pair, args = task
    rng = random.Random(args["seed"] * 1_000_003 + group_id)
    spec = make_spec(rng)
    bg_variant = rng.choice(["figure", "card", "plot"])
    bg_color = pick_bg_color(rng)
    frame_style = {"color": rng.choice(["#000000", "#333333", "#7F7F7F", "#BBBBBB", "#1F4E79"]),
                   "lw": rng.uniform(1.5, 5)}
    grid_style = {"color_light": rng.choice(["#D0D0D0", "#BFBFBF", "#A6A6A6", "#E0E0E0"]),
                  "color_dark": rng.choice(["#4A4A4A", "#5F5F5F", "#707070"]),
                  "lw": rng.uniform(0.6, 1.6), "ls": rng.choice(["-", "-", "--", ":"]),
                  "axis_line": rng.random() < 0.5}
    split = split_for(args["seed"], group_id)
    rows = []
    for vi, violations in enumerate(variants):
        name = f"{args['prefix']}{group_id:06d}_{'ab'[vi] if is_pair else 'x'}"
        group = "non_compliant" if violations else "compliant"
        img_path = os.path.join(args["out"], group, "images", split, name + ".png")
        lbl_path = os.path.join(args["out"], group, "labels", split, name + ".txt")
        labels = render(spec, violations, bg_variant, bg_color, frame_style, grid_style, img_path)
        with open(lbl_path, "w") as f:
            f.write("\n".join(labels) + ("\n" if labels else ""))
        rows.append({
            "file": f"{group}/images/{split}/{name}.png", "split": split,
            "compliance": group,
            "source_type": "generated", "tool": "matplotlib",
            "chart_type": spec["chart"], "pair_id": group_id if is_pair else "",
            "colored_background": int("colored_background" in violations),
            "bg_variant": bg_variant if "colored_background" in violations else "",
            "gridlines": int("gridlines" in violations),
            "frame": int("frame" in violations),
            "data_labels": int(("gridlines" not in violations) or spec["labels_with_grid"]),
            "ibcs_palette": int(spec["ibcs_palette"]),
            "width": spec["width"], "height": spec["height"],
        })
    return rows


def draw_previews(out, rows, k):
    from PIL import Image, ImageDraw
    colors = {0: (31, 95, 191), 1: (107, 63, 160), 2: (200, 100, 30)}
    pdir = os.path.join(out, "preview")
    os.makedirs(pdir, exist_ok=True)
    for row in rows[:k]:
        img = Image.open(os.path.join(out, row["file"])).convert("RGB")
        W, H = img.size
        d = ImageDraw.Draw(img)
        lbl = os.path.join(out, row["file"].replace("images/", "labels/").replace(".png", ".txt"))
        for line in open(lbl).read().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            c = int(c)
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            d.rectangle(box, outline=colors[c], width=4)
            d.text((box[0] + 6, box[1] + 6), CLASSES[c], fill=colors[c])
        img.save(os.path.join(pdir, os.path.basename(row["file"])))


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic IBCS Rule A charts with YOLO labels.")
    ap.add_argument("--n", type=int, default=1000, help="approximate number of images")
    ap.add_argument("--out", default="dataset_rule_a")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--pair-share", type=float, default=0.5,
                    help="share of chart specs rendered as matched pairs (clean + one violation)")
    ap.add_argument("--clean-share", type=float, default=0.3,
                    help="share of the remaining specs rendered clean")
    ap.add_argument("--prefix", default="gen_")
    ap.add_argument("--preview", type=int, default=0, help="draw boxes on the first K images")
    a = ap.parse_args()

    for group in ("compliant", "non_compliant"):
        for sub in ("images", "labels"):
            for split in ("train", "val", "test"):
                os.makedirs(os.path.join(a.out, group, sub, split), exist_ok=True)

    args = {"seed": a.seed, "out": a.out, "prefix": a.prefix}
    tasks, total, gid = [], 0, 0
    while total < a.n:
        rng = random.Random(a.seed * 7_919 + gid)
        variants = plan_group(rng, a.pair_share, a.clean_share)
        tasks.append((gid, variants, len(variants) == 2, args))
        total += len(variants)
        gid += 1

    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks, chunksize=8), 1):
            rows.extend(r)
            if i % 100 == 0 or i == len(tasks):
                print(f"\r{len(rows)} / ~{a.n} images", end="", file=sys.stderr)
    print(file=sys.stderr)
    rows.sort(key=lambda r: r["file"])

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\n")
        for s in ("train", "val", "test"):
            f.write(f"{s}:\n  - compliant/images/{s}\n  - non_compliant/images/{s}\n")
        f.write("names:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")

    if a.preview:
        draw_previews(a.out, rows, a.preview)

    # Summary
    n = len(rows)
    print(f"Done: {n} images in '{a.out}'")
    for c in CLASSES:
        print(f"  {c:20s} {sum(r[c] for r in rows):6d} images")
    print(f"  {'compliant':20s} {sum(1 for r in rows if r['compliance'] == 'compliant'):6d} images")
    print(f"  {'non_compliant':20s} {sum(1 for r in rows if r['compliance'] == 'non_compliant'):6d} images")
    for s in ("train", "val", "test"):
        print(f"  split {s:5s} {sum(1 for r in rows if r['split'] == s):6d} images")


if __name__ == "__main__":
    main()
