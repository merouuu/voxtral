"""Two figures, one per research question (article style).

probe_figure: probe score along Voxtral, and the model's own answer in a separate column (it has no layer).
lora_figure:  the model's answers before and after the LoRA, with the last-layer probe as a reference.

Usage: python plot_questions.py outputs [--no-tex]   -> figures/probe_figure_en.*, figures/lora_figure_en.*
"""
import csv, sys
from pathlib import Path
import article_style as S

out = Path(sys.argv[1])
S.setup_style(lang="en", usetex="--no-tex" not in sys.argv)
SCORE = "normalized score"


def scores(name, key):
    return {tuple(r[k] for k in key): 100 * float(r["acc_norm"]) for r in csv.DictReader(open(out / name))}


probes = scores("probe_results.csv", ("hook", "task"))
stds = {(r["hook"], r["task"]): 100 * float(r["std"]) for r in csv.DictReader(open(out / "probe_results.csv"))}
base = scores("behavioral_results.csv", ("task", "variant"))
if (out / "behavioral_results_open.csv").exists():  # base model run with VARIANTS=open
    base |= scores("behavioral_results_open.csv", ("task", "variant"))
lora = scores("behavioral_results_lora.csv", ("task", "variant"))


def probe_figure():
    hooks = ["encoder", "adapter", "L0", "L4", "L8", "L12", "L16", "L20", "L24", "L29"]
    x, xa = [0, 1.4, *[2.7 + i for i in range(8)]], 11.3  # xa: column of the model's answers
    fig = S.figure(2.7, width=5.2)
    ax = fig.add_subplot()
    ax.axvspan(10.3, 12.4, color="#f4f4f1", lw=0, zorder=0)
    for task, color in {"text": S.BLUE, "gender": S.AQUA, "emotion": S.ORANGE}.items():
        m = [probes[h, task] for h in hooks]
        s = [stds[h, task] for h in hooks]
        ax.plot(x, m, color=color, marker="o", zorder=3)
        ax.fill_between(x, [a - b for a, b in zip(m, s)], [a + b for a, b in zip(m, s)], color=color, alpha=0.18, lw=0)
        ax.plot([xa], [base[task, "letter"]], "D", color=color, ms=6, zorder=4, clip_on=False)
    for y, name in ((104, "sentence"), (90, "gender"), (77.5, "emotion")):
        S.label(ax, 0, y, name, ha="left", va="center", fontsize=S.FS)
    top, bottom = probes["L29", "emotion"], base["emotion", "letter"]
    S.label(ax, 0, probes["encoder", "emotion"] - 5, f"{probes['encoder', 'emotion']:.0f}%", ha="center", va="top")
    S.label(ax, x[-1], top - 5, f"{top:.0f}%", ha="center", va="top")
    S.label(ax, xa + 0.3, bottom, f"{bottom:.0f}%", ha="left", va="center")
    ax.set_xticks(x, ["encoder", "adapter", *[h[1:] for h in hooks[2:]]])
    ax.text((x[2] + x[-1]) / 2, -0.12, "layer", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=S.FS)
    ax.text((x[0] + x[-1]) / 2, 1.03, "probe", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=S.FS)
    ax.text(xa, 1.03, "answer", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=S.FS)
    ax.set_xlim(-0.7, 12.4)
    ax.set_ylim(-6, 110)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(S.pct(0))
    ax.set_ylabel(SCORE)
    S.save(fig, "probe_figure", out_dir="figures")


def lora_figure():
    fig = S.figure(2.5, width=3.9)
    ax = fig.add_subplot()
    groups = [(0, "emotion", "open", S.ORANGE, "emotion"), (2.6, "text", "letter", S.BLUE, "sentence")]
    ticks = []
    for x0, task, variant, color, name in groups:
        for dx, d, alpha in ((0, base, 0.35), (0.9, lora, 1)):
            v = d[task, variant]
            ax.bar(x0 + dx, v, width=0.72, color=color, alpha=alpha, lw=0, zorder=2)
            S.label(ax, x0 + dx, v + 2, f"{v:.1f}%" if task == "text" or v < 10 else f"{v:.0f}%", ha="center", va="bottom")
        ticks += [(x0, "before"), (x0 + 0.9, "after LoRA")]
        ax.text(x0 + 0.45, -0.13, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=S.FS, linespacing=1.3)
    top = probes["L29", "emotion"]
    ax.plot([-0.45, 1.35], [top, top], color=S.INK, ls=S.DASH, lw=1.0)
    S.label(ax, 0.45, top + 2, f"probe: {top:.0f}%", ha="center", va="bottom")
    ax.set_xticks(*zip(*ticks))
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.65, 4.15)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.set_major_formatter(S.pct(0))
    ax.set_ylabel(SCORE)
    S.save(fig, "lora_figure", out_dir="figures")


probe_figure()
lora_figure()
