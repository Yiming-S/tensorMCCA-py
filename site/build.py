"""Build the website (GitHub Pages, folder docs/).

    python site/build.py

The two pages are written in site/introduction.html and site/guide.html.
Every <py> block of the guide is run here and its real output is inserted, and
the figures are drawn from the same results. Needs the package, matplotlib,
pygments and pandoc (formulas).
"""

import contextlib
import hashlib
import html
import io
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Operator, String

import tensormcca as tm

OUT = ROOT / "docs"
INK, GROUND, BLUE, RED, GRAY = "#0E2238", "#DCE5E9", "#1A5296", "#D64A2B", "#8296A4"  # blue is positive, red is negative
REPO = "https://github.com/Yiming-S/tensorMCCA-py"
R_SITE = "https://yiming-s.github.io/tensorMCCA/"
SITE = "https://yiming-s.github.io/tensorMCCA-py/"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": INK, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "svg.fonttype": "path", "svg.hashsalt": "tensormcca",
})


# ------------------------------------------------------------------ figures

def save(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.svg", metadata={"Date": None, "Creator": None}, transparent=True)
    plt.close(fig)


def fig_permutation(ns):
    test = ns["test"]
    r = test.objective.size
    fig, ax = plt.subplots(figsize=(7.2, 2.7), layout="constrained")
    jitter = np.random.default_rng(0).uniform(-0.2, 0.2, test.objective_perm.shape)
    for l in range(r):
        ax.scatter(test.objective_perm[:, l], l + jitter[:, l], s=9, color=GRAY, linewidths=0, alpha=0.75)
        ax.scatter(test.objective[l], l, s=95, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"p = {test.pval_corrected[l]:.3g}", (test.objective[l], l), (10, 0),
                    textcoords="offset points", va="center", fontsize=10.5, fontweight="bold")
    ax.set(yticks=range(r), yticklabels=[f"component {l}" for l in range(r)], ylim=(r - 0.5, -0.5),
           xlim=(0, test.objective.max() * 1.12), xlabel="objective value")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "permutation")


def fig_weights(ns):
    rows, cols = ns["fit"].v[1, 0]
    a = np.multiply.outer(rows, cols)
    fig = plt.figure(figsize=(7.2, 4.1))
    cell = 0.38
    width, height = 7.2, 4.1
    left, bottom = 1.9, 0.12
    ax = fig.add_axes([left / width, bottom / height, cell * cols.size / width, cell * rows.size / height])
    ax.add_patch(plt.Rectangle((-0.5, -0.5), cols.size, rows.size, color=GROUND, linewidth=0, zorder=0))
    size = (cell * 72 * 0.95 * (np.abs(a) / np.abs(a).max()) ** 0.5) ** 2 + 2
    j, i = np.meshgrid(range(cols.size), range(rows.size))
    ax.scatter(j, i, s=size, c=np.where(a >= 0, BLUE, RED).ravel(), linewidths=0, zorder=2)
    ax.set(xlim=(-0.5, cols.size - 0.5), ylim=(rows.size - 0.5, -0.5), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    lim = max(np.abs(rows).max(), np.abs(cols).max())
    top = fig.add_axes([left / width, (bottom + cell * rows.size + 0.1) / height, cell * cols.size / width, 0.62 / height])
    side = fig.add_axes([(left - 0.1 - 0.75) / width, bottom / height, 0.75 / width, cell * rows.size / height])
    top.bar(range(cols.size), cols, width=0.62, color=np.where(cols >= 0, BLUE, RED))
    side.barh(range(rows.size), rows, height=0.62, color=np.where(rows >= 0, BLUE, RED))
    top.axhline(0, color=INK, lw=0.7)
    side.axvline(0, color=INK, lw=0.7)
    top.set(xlim=(-0.5, cols.size - 0.5), ylim=(-lim, lim))
    side.set(ylim=(rows.size - 0.5, -0.5), xlim=(-lim, lim))
    top.axis("off")
    side.axis("off")
    fig.text((left - 1.0) / width, (bottom + cell * rows.size / 2) / height, "rows", ha="right", va="center", fontsize=10.5)
    fig.text((left + cell * cols.size + 0.15) / width, (bottom + cell * rows.size + 0.41) / height, "columns", ha="left", va="center", fontsize=10.5)
    save(fig, "weights")


def fig_scores(ns):
    s = ns["fit"].block_score[:, :, 0]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), layout="constrained")
    lim = np.ceil(np.abs(s).max())
    for ax, (i, j) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
        ax.scatter(s[:, i], s[:, j], s=15, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.set(xlabel=f"dataset {i}", ylabel=f"dataset {j}", xlim=(-lim, lim), ylim=(-lim, lim),
               xticks=[-5, 0, 5], yticks=[-5, 0, 5], aspect="equal")
        ax.set_title(f"r = {np.corrcoef(s[:, i], s[:, j])[0, 1]:.2f}", fontsize=10.5, fontweight="bold", loc="left")
    save(fig, "scores")


def fig_intervals(ns):
    b = ns["ci"].v[0, 1].percentile
    v = ns["fit"].v[0, 1][0]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), layout="constrained")
    ax.axvline(0, color=INK, lw=0.7)
    assert np.all((b[:, 0] > 0) | (b[:, 1] < 0)), "the caption says that all intervals exclude zero"
    for k, (lo, hi) in enumerate(b):
        ax.plot([lo, hi], [k, k], color=BLUE, lw=2.2, solid_capstyle="butt")
        ax.scatter(v[k], k, s=62, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set(yticks=range(v.size), yticklabels=[f"variable {k}" for k in range(v.size)], ylim=(v.size - 0.5, -0.5), xlabel="weight")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "intervals")


def fig_layout(ns):
    """Schematic: three arrays whose last axis is the individuals, with one individual marked."""
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 7.2), ylim=(0, 2.75))
    ax.axis("off")

    def box(x, y, w, h, z):
        o = 0.5 * z
        faces = [[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]]
        if z:
            faces += [[(x, y + h), (x + w, y + h), (x + w + o, y + h + o), (x + o, y + h + o)],
                      [(x + w, y), (x + w + o, y + o), (x + w + o, y + h + o), (x + w, y + h)]]
        for f in faces:
            ax.add_patch(plt.Polygon(f, facecolor="white", edgecolor=INK, linewidth=0.9, joinstyle="round"))
        a, b = x + 0.62 * w, x + 0.68 * w
        for f in [[(a, y), (b, y), (b, y + h), (a, y + h)]] + ([[(a, y + h), (b, y + h), (b + o, y + h + o), (a + o, y + h + o)]] if z else []):
            ax.add_patch(plt.Polygon(f, facecolor=BLUE, edgecolor="none"))

    base, w = 0.78, 1.5
    left = [0.45, 2.55, 4.85]
    box(left[0], base, w, 0.72, 0)
    box(left[1], base, w, 0.95, 0.85)
    for k in range(3, -1, -1):
        box(left[2] + 0.17 * k, base + 0.17 * k, w, 0.62, 0.5)
    for i, x0 in enumerate(left):
        ax.annotate("", (x0 + w, base - 0.16), (x0, base - 0.16), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text(x0 + w / 2, base - 0.36, "100 individuals", ha="center", va="center", fontsize=9.5)
        ax.text(x0, base - 0.62, f"dataset {i}", ha="left", va="center", fontsize=10.5, fontweight="bold")
    ax.text(left[0] - 0.1, base + 0.36, "6", ha="right", va="center")
    ax.text(left[1] - 0.1, base + 0.47, "8", ha="right", va="center")
    ax.text(left[1] + 0.12, base + 1.24, "10", ha="right", va="center")
    ax.text(left[2] - 0.1, base + 0.31, "5", ha="right", va="center")
    ax.text(left[2] + 0.62, base + 1.52, "6", ha="right", va="center")
    ax.text(left[2] + 0.2, base + 1.02, "4", ha="right", va="center")
    save(fig, "layout")


def fig_objective(ns):
    v = ns["fit"].objective
    fig, ax = plt.subplots(figsize=(7.2, 1.95), layout="constrained")
    ax.barh(range(v.size), v, height=0.42, color=BLUE)
    for l, z in enumerate(v):
        ax.annotate(f"{z:.2f}", (z, l), (6, 0), textcoords="offset points", va="center")
    ax.set(yticks=range(v.size), yticklabels=[f"component {l}" for l in range(v.size)], ylim=(v.size - 0.4, -0.6),
           xlim=(0, v.max() * 1.1), xticks=[])
    ax.tick_params(axis="y", length=0)
    ax.spines["bottom"].set_visible(False)
    save(fig, "objective")


def fig_ortho(ns):
    fits = [('ortho="score"', ns["fit"], BLUE, "o", -0.13), ('ortho="weight"', ns["fit_w"], RED, "D", 0.13)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.35), layout="constrained", sharey=True)
    top = 0
    for label, f, color, mark, shift in fits:
        cor = [abs(np.corrcoef(f.block_score[:, i, :].T)[0, 1]) for i in range(3)]
        cos = np.abs(tm.tnsr_rk1_cp([f.v[i, 0] for i in range(3)], [f.v[i, 1] for i in range(3)]))
        for ax, z in zip(axes, (cor, cos)):
            y = np.arange(3) + shift
            ax.hlines(y, 0, z, color=color, lw=1.6)
            ax.scatter(z, y, s=52 if mark == "o" else 42, color=color, marker=mark, zorder=3, label=label, clip_on=False)
            top = max(top, np.max(z))
    for ax, title in zip(axes, ("correlation of the scores", "cosine between the weights")):
        ax.set(xlim=(0, top * 1.12), ylim=(2.5, -0.5), yticks=range(3), yticklabels=[f"dataset {i}" for i in range(3)])
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.tick_params(axis="y", length=0, pad=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2, frameon=False, handletextpad=0.3, borderaxespad=0.1)
    save(fig, "ortho")


def fig_starts(ns):
    v, best = ns["values"], ns["values"].max()
    reach = int(np.sum(v > 0.999 * best))
    fig, ax = plt.subplots(figsize=(7.2, 1.75), layout="constrained")
    ax.scatter(v, np.random.default_rng(1).uniform(-0.3, 0.3, v.size), s=26, color=BLUE, alpha=0.55, linewidths=0)
    ax.annotate(f"{reach} of {v.size} starts", (best, 0.42), (0, 7), textcoords="offset points", ha="center", fontweight="bold")
    low = np.median(v[v <= 0.999 * best])
    ax.annotate(f"{v.size - reach} starts", (low, 0.42), (0, 7), textcoords="offset points", ha="center", fontweight="bold")
    ax.set(xlim=(0, best * 1.12), ylim=(-0.45, 0.8), yticks=[], xlabel="objective value")
    ax.spines["left"].set_visible(False)
    save(fig, "starts")


FIGURES = {"layout": fig_layout, "objective": fig_objective, "permutation": fig_permutation, "weights": fig_weights,
           "scores": fig_scores, "intervals": fig_intervals, "ortho": fig_ortho, "starts": fig_starts}


# --------------------------------------------------------------------- text

def tex(formula, display):
    out = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--mathml"], text=True, capture_output=True, check=True,
                         input=rf"\[{formula}\]" if display else f"${formula}$").stdout
    out = re.search(r"<math.*?</math>", out, re.S).group(0)
    return re.sub(r"<annotation.*?</annotation>", "", out, flags=re.S)


def highlight(code):
    out = []
    for kind, s in PythonLexer().get_tokens(code):
        s = html.escape(s, quote=False)
        cls = "c" if kind in Comment else "s" if kind in String else "k" if kind in Keyword or kind in Operator.Word else None
        out.append(f'<span class="{cls}">{s}</span>' if cls and s.strip() else s)
    return "".join(out).rstrip("\n")


def nav(current):
    def item(page, label, name):
        return f'<a href="{page}"{" aria-current=page" if name == current else ""}>{label}</a>'
    return ('<nav aria-label="Pages"><a class="name" href="./">tensorMCCA-py</a>' + item("./", "Introduction", "introduction")
            + item("guide.html", "Guide", "guide")
            + f'<a href="{R_SITE}{"guide.html" if current == "guide" else ""}">R version</a><a href="{REPO}">GitHub</a></nav>')


def expand(text):
    text = re.sub(r"\{\{nav:(\w+)\}\}", lambda m: nav(m[1]), text)
    text = re.sub(r"\{\{m:(.*?)\}\}(?!\})", lambda m: tex(m[1], False), text)
    return re.sub(r"\{\{M:(.*?)\}\}(?!\})", lambda m: tex(m[1], True), text)


def page(file, title, description, body, scripts):
    # the cover of the introduction already names the authors
    authors = "" if "class=\"by\"" in body else "<span>David Degras-Valabregue and Yiming Shen, UMass Boston</span>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<meta name="author" content="David Degras-Valabregue, Yiming Shen">
<meta property="og:type" content="website">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta property="og:url" content="{SITE}{file}">
<meta property="og:image" content="{SITE}share.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="tensorMCCA-py, by David Degras-Valabregue and Yiming Shen">
<meta name="twitter:card" content="summary_large_image">
<link rel="preload" href="fonts/heros-bold.woff2" as="font" type="font/woff2" crossorigin>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%23DCE5E9'/%3E%3Cg fill='%231A5296'%3E%3Ccircle cx='9.5' cy='9.5' r='6.5'/%3E%3Ccircle cx='22.5' cy='22.5' r='6.5'/%3E%3C/g%3E%3Cg fill='%23D64A2B'%3E%3Ccircle cx='22.5' cy='9.5' r='4.5'/%3E%3Ccircle cx='9.5' cy='22.5' r='4.5'/%3E%3C/g%3E%3C/svg%3E">
<link rel="stylesheet" href="{versioned("style.css")}">
</head>
<body>
{body}
<footer class="wrap"><div>{authors}<span>GPL-3</span><a href="{R_SITE}">R version</a><a href="{REPO}">Source code</a><a href="{REPO}/blob/main/CITATION.cff">Cite</a></div></footer>
{scripts}
</body>
</html>
"""


def versioned(file):
    """Address of a file with a mark of its content, so that browsers do not show an old copy."""
    return f"{file}?v={hashlib.md5((OUT / file).read_bytes()).hexdigest()[:8]}"


def tags(*files):
    return "\n".join(f'<script src="{versioned(f)}"></script>' for f in files)


def cover_data():
    """Weights and scores of three simulated datasets, fitted by mcca_cov, for the cover."""
    rng = np.random.default_rng(3)
    r, c, d = np.linspace(-1, 1, 18), np.linspace(0, 1, 28), np.linspace(0, 1, 13)
    true = [
        [np.cos(1.1 * np.pi * (r - 0.15))],
        [np.sin(1.25 * np.pi * (r + 0.1)) * (1 - 0.35 * r**2), np.sin(np.pi * (0.2 + 2.2 * c)) * (0.6 + 0.4 * c)],
        [np.cos(2.1 * np.pi * (r + 0.1)), np.sin(np.pi * (0.15 + 1.5 * d)), np.array([1, 0.62, -0.5])],
    ]
    s = rng.standard_normal(80)
    x = []
    for v in true:
        a = tm.outer_prod(v) / np.linalg.norm(tm.outer_prod(v))
        x.append(np.multiply.outer(a, 5 * (s + 0.25 * rng.standard_normal(80))) + 0.45 * rng.standard_normal(a.shape + (80,)))
    fit = tm.mcca_cov(x, r=1)
    score = fit.block_score[:, :, 0]
    s = score / np.abs(score).max(axis=0)
    # the individual shown first, its data in the second dataset, and its score
    k = int(np.argmax(s.min(axis=1)))
    xk = x[1][..., k] - x[1].mean(axis=-1)
    assert np.isclose(np.sum(xk * tm.outer_prod(fit.v[1, 0])), score[k, 1])
    return json.dumps({"v": [[(vec / np.abs(vec).max()).round(3).tolist() for vec in fit.v[i, 0]] for i in range(3)],
                       "s": s.round(3).tolist(), "k": k, "x": (xk / np.abs(xk).max()).round(2).tolist(),
                       "z": round(float(score[k, 1]), 2)}, separators=(",", ":"))


def build_guide(text):
    ns = {}

    def run(m):
        code = html.unescape(m[1]).strip("\n")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, "guide", "exec"), ns)
        out = buffer.getvalue().rstrip("\n")
        shown = f'<pre class="out">{html.escape(out, quote=False)}</pre>' if out else ""
        return f'<div class="code"><button class="copy" type="button">Copy</button><pre>{highlight(code)}</pre>{shown}</div>'

    def figure(m):
        FIGURES[m[1]](ns)
        return f'<figure><div><img src="figures/{m[1]}.svg" alt="{m[2]}"></div><figcaption>{m[3]}</figcaption></figure>'

    def step(m):
        return run(re.match(r"<py>(.*)</py>", m[0], re.S)) if m[0].startswith("<py>") else \
            figure(re.match(r'<fig name="(\w+)" alt="([^"]*)">(.*)</fig>', m[0], re.S))

    text = re.sub(r"<py>.*?</py>|<fig .*?</fig>", step, text, flags=re.S)
    text = re.sub(r"<sh>(.*?)</sh>", r'<div class="code"><button class="copy" type="button">Copy</button><pre>\1</pre></div>', text, flags=re.S)
    toc = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in re.findall(r'<section id="(\w+)"><h2>(.*?)</h2>', text))
    return text.replace("<nav-toc></nav-toc>", f'<nav aria-label="Contents" style="display:block;padding:0;font:inherit"><ol>{toc}</ol></nav>')


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    intro = expand((ROOT / "site/introduction.html").read_text()).replace("{{field}}", cover_data())
    guide = build_guide(expand((ROOT / "site/guide.html").read_text()))
    (OUT / "index.html").write_text(page("", "tensorMCCA-py", "Multiple canonical correlation analysis for tensor data, in Python.", intro, tags("field.js", "works.js")))
    (OUT / "guide.html").write_text(page("guide.html", "Guide | tensorMCCA-py", "How to use tensormcca: arrange the data, fit, choose the number of components, read the weights, get confidence intervals.", guide, tags("guide.js")))
    print("built", ", ".join(sorted(p.name for p in OUT.glob("*.html"))), "and", len(FIGURES), "figures")


if __name__ == "__main__":
    main()
