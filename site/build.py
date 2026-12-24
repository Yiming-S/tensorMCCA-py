"""Build the website (GitHub Pages, folder docs/).

    python site/build.py

The two pages are written in site/introduction.html and site/guide.html.
Every <py> block of the guide is run here and its real output is inserted, and
the figures are drawn from the same results. Needs the package, matplotlib,
pygments and pandoc (formulas).
"""

import contextlib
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
INK, GROUND, GRAY, RULE = "#141414", "#F2C230", "#A9A9A2", "#D5D5CF"
REPO = "https://github.com/Yiming-S/tensorMCCA-py"
R_SITE = "https://yiming-s.github.io/tensorMCCA/"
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
        ax.scatter(test.objective[l], l, s=95, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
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
    ax.scatter(j, i, s=size, c=np.where(a >= 0, INK, "white").ravel(), linewidths=0, zorder=2)
    ax.set(xlim=(-0.5, cols.size - 0.5), ylim=(rows.size - 0.5, -0.5), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    lim = max(np.abs(rows).max(), np.abs(cols).max())
    top = fig.add_axes([left / width, (bottom + cell * rows.size + 0.1) / height, cell * cols.size / width, 0.62 / height])
    side = fig.add_axes([(left - 0.1 - 0.75) / width, bottom / height, 0.75 / width, cell * rows.size / height])
    top.bar(range(cols.size), cols, width=0.62, color=np.where(cols >= 0, INK, "white"), edgecolor=INK, linewidth=0.9)
    side.barh(range(rows.size), rows, height=0.62, color=np.where(rows >= 0, INK, "white"), edgecolor=INK, linewidth=0.9)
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
        ax.scatter(s[:, i], s[:, j], s=15, color=INK, edgecolor="white", linewidth=0.5)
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
        ax.plot([lo, hi], [k, k], color=INK, lw=2.2, solid_capstyle="butt")
        ax.scatter(v[k], k, s=62, color=INK, edgecolor="white", linewidth=1.5, zorder=3)
    ax.set(yticks=range(v.size), yticklabels=[f"variable {k}" for k in range(v.size)], ylim=(v.size - 0.5, -0.5), xlabel="weight")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "intervals")


FIGURES = {"permutation": fig_permutation, "weights": fig_weights, "scores": fig_scores, "intervals": fig_intervals}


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


def page(title, description, body, script):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<meta name="author" content="David Degras-Valabregue, Yiming Shen">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%23F2C230'/%3E%3Ccircle cx='10' cy='10' r='6'/%3E%3Ccircle cx='23' cy='23' r='6'/%3E%3Ccircle cx='23' cy='10' r='4' fill='%23fff'/%3E%3Ccircle cx='10' cy='23' r='4' fill='%23fff'/%3E%3C/svg%3E">
<link rel="stylesheet" href="style.css">
</head>
<body>
{body}
<footer class="wrap"><div><span>David Degras-Valabregue and Yiming Shen, UMass Boston</span><span>GPL-3</span><a href="{R_SITE}">R version</a><a href="{REPO}">Source code</a><a href="{REPO}/blob/main/CITATION.cff">Cite</a></div></footer>
<script src="{script}"></script>
</body>
</html>
"""


def hero_examples():
    """Rank-1 weights fitted to simulated data, for the pattern of the introduction."""
    r, c = np.linspace(-1, 1, 25), np.linspace(0, 1, 28)
    true = [
        (np.cos(2.3 * np.pi * (r + 0.12)) * np.exp(-0.5 * r**2), np.sin(2 * np.pi * (0.6 * c + 1.5 * c**2)) * (0.45 + 0.55 * np.sin(np.pi * c))),
        (np.sin(1.25 * np.pi * (r + 0.1)) * (1 - 0.35 * r**2), np.sin(np.pi * (0.25 + 1.6 * c))),
        (np.exp(-6 * (r + 0.25) ** 2) - 0.75 * np.exp(-14 * (r - 0.55) ** 2), np.sin(9 * np.pi * c) * np.exp(-2.2 * c)),
    ]
    rng = np.random.default_rng(4)
    s = rng.standard_normal(120)
    x = [np.multiply.outer(tm.outer_prod(v) / np.linalg.norm(tm.outer_prod(v)), 5 * (s + 0.3 * rng.standard_normal(120)))
         + 0.5 * rng.standard_normal((25, 28, 120)) for v in true]
    fit = tm.mcca_cov(x, r=1)
    scaled = [[(vec / np.abs(vec).max()).round(3).tolist() for vec in fit.v[i, 0]] for i in range(3)]
    return json.dumps([{"u": u, "w": w} for u, w in scaled], separators=(",", ":"))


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
    intro = expand((ROOT / "site/introduction.html").read_text()).replace("{{field}}", hero_examples())
    guide = build_guide(expand((ROOT / "site/guide.html").read_text()))
    (OUT / "index.html").write_text(page("tensorMCCA-py", "Multiple canonical correlation analysis for tensor data, in Python.", intro, "field.js"))
    (OUT / "guide.html").write_text(page("Guide | tensorMCCA-py", "How to use tensormcca: arrange the data, fit, choose the number of components, read the weights, get confidence intervals.", guide, "guide.js"))
    print("built", ", ".join(sorted(p.name for p in OUT.glob("*.html"))), "and", len(FIGURES), "figures")


if __name__ == "__main__":
    main()
