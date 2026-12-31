"""Turn results/*.json into the tables and figures of the IJCAI-27 paper.

Writes LaTeX tables to ``ijcai2027/tables`` and figures to
``ijcai2027/figures``; every number in the paper comes from these files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from style import COL, setup

plt = setup()
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PAPER = HERE.parent.parent / "ijcai2027"
TAB = PAPER / "tables"
FIG = PAPER / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

DS = ["bloodmnist", "cifar10", "cifar100", "dermamnist", "fashion_mnist",
      "organamnist", "organsmnist", "tissuemnist"]
PRETTY = {"bloodmnist": "BloodMNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100",
          "dermamnist": "DermaMNIST", "fashion_mnist": "Fashion-MNIST",
          "organamnist": "OrganAMNIST", "organsmnist": "OrganSMNIST",
          "tissuemnist": "TissueMNIST"}
SHORT = {"bloodmnist": "Blood", "cifar10": "CIF-10", "cifar100": "CIF-100",
         "dermamnist": "Derma", "fashion_mnist": "Fashion", "organamnist": "OrganA",
         "organsmnist": "OrganS", "tissuemnist": "Tissue"}

_missing = [d for d in DS if not (RES / f"labelshift_{d}.json").exists()]
if _missing:
    print("WARNING: label-shift results missing for", _missing, "- tables are incomplete")
    DS = [d for d in DS if d not in _missing]
LS = {d: json.loads((RES / f"labelshift_{d}.json").read_text()) for d in DS}
ALL = ["bloodmnist", "cifar10", "cifar100", "dermamnist", "fashion_mnist",
       "organamnist", "organsmnist", "tissuemnist"]
LOC = {d: json.loads((RES / f"local_real_{d}.json").read_text()) for d in ALL}
SYN = {d: json.loads((RES / f"local_synthetic_{d}.json").read_text()) for d in ALL
       if (RES / f"local_synthetic_{d}.json").exists()}


def fmt(v, nd=2):
    return f"{v:.{nd}f}"


def sig(cell, s):
    """True if the paired 95% bootstrap interval of AuReC(s) - AuReC(E)
    excludes zero."""
    lo, hi = cell["scores"][s]["minus_E_ci"]
    return lo > 0 or hi < 0


def write(name, text):
    (TAB / name).write_text(text)
    print("wrote", name)


# ---------------------------------------------------------------- label shift
def table_labelshift(arm, scores, sizes, name, scale=1e3, with_random=True):
    """AuReC x 1e3 per dataset and adaptation size; best score in bold;
    a dagger marks scores whose difference to E is significant."""
    lines = []
    for d in DS:
        row = [SHORT[d]]
        for m in sizes:
            c = LS[d]["arms"][arm].get(str(m))
            if c is None:
                row += ["--"] * (len(scores) + with_random)
                continue
            vals = {s: c["scores"][s]["aurec"] * scale for s in scores}
            best = min(vals, key=lambda k_: (round(vals[k_], 2), k_ != "E"))  # ties -> E
            if with_random:
                row.append(fmt(c["scores"]["RANDOM"]["regret_full"] * scale))
            for s in scores:
                t = fmt(vals[s])
                if s == best:
                    t = f"\\best{{{t}}}"
                if s != "E" and sig(c, s):
                    t += "$^\\dagger$"
                row.append(t)
        lines.append(" & ".join(row) + " \\\\")
    # summary row: number of datasets on which E is significantly better/worse
    row = ["E wins / loses"]
    for m in sizes:
        if with_random:
            row.append("")
        for s in scores:
            if s == "E":
                row.append("")
                continue
            w = l = 0
            for d in DS:
                c = LS[d]["arms"][arm].get(str(m))
                if c is None:
                    continue
                lo, hi = c["scores"][s]["minus_E_ci"]
                w += lo > 0
                l += hi < 0
            row.append(f"{w}\\,/\\,{l}")
    lines.append("\\midrule")
    lines.append(" & ".join(row) + " \\\\")
    write(name, "\n".join(lines) + "\n")


def table_misspec(name, m=10):
    arms = ["prior_center", "prior_flat", "posterior"]
    lines = []
    for d in DS:
        row = [SHORT[d]]
        for arm in arms:
            c = LS[d]["arms"][arm][str(m)]
            e, t = c["scores"]["E"]["aurec"] * 1e3, c["scores"]["T"]["aurec"] * 1e3
            nd = 1 if max(abs(e), abs(t)) >= 100 else 2
            te, tt = fmt(e, nd), fmt(t, nd)
            if sig(c, "T"):
                if e < t:
                    te = f"\\best{{{te}}}"
                else:
                    tt = f"\\best{{{tt}}}"
            real = c["scores"]["E"]["regret_full"]
            row += [te, tt, fmt(c["mean_E"] / real) if real > 2e-3 else "--"]
        lines.append(" & ".join(row) + " \\\\")
    write(name, "\n".join(lines) + "\n")


def summary_labelshift():
    """Numbers quoted in the text."""
    out = {}
    for arm in LS[DS[0]]["arms"]:
        for s in ("T", "MI", "BR", "A", "MAP", "E01", "RANDOM"):
            w = l = n = 0
            ratios = []
            for d in DS:
                for m, c in LS[d]["arms"][arm].items():
                    lo, hi = c["scores"][s]["minus_E_ci"]
                    w += lo > 0
                    l += hi < 0
                    n += 1
                    e = c["scores"]["E"]["aurec"]
                    if e > 1e-5:
                        ratios.append(c["scores"][s]["aurec"] / e)
            out[f"{arm}/{s}"] = dict(E_sig_better=int(w), E_sig_worse=int(l), cells=n,
                                     median_ratio=float(np.median(ratios)))
    # calibration: predicted / realized regret at full coverage
    for arm in LS[DS[0]]["arms"]:
        r = []
        for d in DS:
            for m, c in LS[d]["arms"][arm].items():
                real = c["scores"]["E"]["regret_full"]
                if real > 2e-3:       # below this the realized regret is noise
                    r.append(c["mean_E"] / real)
        out[f"{arm}/off"] = float(np.exp(np.median(np.abs(np.log(r)))))
        out[f"{arm}/pred_over_real"] = dict(median=float(np.median(r)),
                                           lo=float(np.min(r)), hi=float(np.max(r)))
    (TAB / "summary_labelshift.json").write_text(json.dumps(out, indent=1))
    return out


def fig_labelshift():
    """(a,b) AuReC and AuRC vs m on two datasets; (c) predicted vs realized
    selective regret; (d) the same under misspecification."""
    show = [d for d in ["cifar100", "tissuemnist", "dermamnist"] if d in LS][:2]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.75),
                             gridspec_kw=dict(wspace=0.42))
    for ax, d in zip(axes[:2], show):
        cells = LS[d]["arms"]["correct"]
        ms = [int(m) for m in cells]
        xs = [max(m, 0.5) for m in ms]
        for s, lab in (("T", "Total (Bayesian)"), ("MI", "Mutual inf."),
                       ("MAP", "MAP plug-in"), ("E", "Epistemic")):
            v = np.array([cells[str(m)]["scores"][s]["aurec"] for m in ms]) * 1e3
            ci = np.array([cells[str(m)]["scores"][s]["aurec_ci"] for m in ms]) * 1e3
            ax.plot(xs, v, color=COL[s], label=lab, marker="o", ms=2.2)
            ax.fill_between(xs, ci[:, 0], ci[:, 1], color=COL[s], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 10, 100, 500])
        ax.set_xticklabels(["0", "1", "10", "100", "500"])
        ax.set_xlabel("adaptation set size $m$")
        ax.set_title(f"{PRETTY[d]}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("AuReC $\\times 10^3$")
    axes[1].legend(loc="upper right", handlelength=1.2, fontsize=6)

    # calibration panels: predicted vs realized selective regret (m = 10)
    def calib(ax, arm_list, title, m="10"):
        lim = 0
        for arm, ls, lab in arm_list:
            for i, d in enumerate(DS):
                if LS[d]["arms"][arm][m]["scores"]["E"]["regret_full"] < 2e-3:
                    continue      # regret too small to be measured reliably
                c = LS[d]["arms"][arm][m]["calib"]
                p, r = np.array(c["predicted"]) * 1e2, np.array(c["realized"]) * 1e2
                ax.plot(p, r, ls=ls, lw=0.9, color=COL["E"] if arm == "correct"
                        else {"prior_center": COL["T"], "prior_flat": COL["MI"],
                              "posterior": COL["A"]}[arm],
                        label=lab if d == "tissuemnist" else None, alpha=0.85)
                lim = max(lim, p.max(), r.max())
        ax.plot([0, lim], [0, lim], color="k", lw=0.5, ls=":")
        ax.set_xlabel("predicted sel. regret $\\times 10^2$")
        ax.set_title(title)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    calib(axes[2], [("correct", "-", "well specified")], "Calibration, $m{=}10$")
    axes[2].set_ylabel("realized sel. regret $\\times 10^2$")
    calib(axes[3], [("prior_center", "-", "wrong prior centre"),
                    ("prior_flat", "-", "flat prior"),
                    ("posterior", "-", "overconfident post.")],
          "Misspecified, $m{=}10$")
    axes[3].legend(loc="lower right", handlelength=1.2, fontsize=6)
    fig.savefig(FIG / "labelshift.pdf")
    print("saved labelshift.pdf")


def fig_labelshift_all():
    """Supplementary: AuReC and AuRC vs m for all datasets."""
    fig, axes = plt.subplots(4, 4, figsize=(7.0, 6.4),
                             gridspec_kw=dict(wspace=0.45, hspace=0.6))
    for i, d in enumerate(DS):
        cells = LS[d]["arms"]["correct"]
        ms = [int(m) for m in cells]
        xs = [max(m, 0.5) for m in ms]
        for j, key in enumerate(("aurec", "aurc")):
            ax = axes[i // 2, 2 * (i % 2) + j]
            for s, lab in (("T", "Total"), ("MI", "MI"), ("A", "Aleatoric"),
                           ("MAP", "MAP plug-in"), ("E", "Epistemic")):
                sc = 1e3 if key == "aurec" else 1.0
                v = np.array([cells[str(m)]["scores"][s][key] for m in ms]) * sc
                ax.plot(xs, v, color=COL[s], label=lab, marker="o", ms=2)
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 10, 100, 500])
            ax.set_xticklabels(["0", "1", "10", "100", "500"])
            ax.set_title(f"{PRETTY[d]}: " + ("AuReC $\\times 10^3$" if key == "aurec" else "AuRC"))
            ax.set_xlabel("$m$")
    axes[0, 0].legend(fontsize=6, handlelength=1.2)
    fig.savefig(FIG / "labelshift_all.pdf")
    print("saved labelshift_all.pdf")


# ---------------------------------------------------------------- local
LOCAL_SCORES = ("T", "E", "MI", "BR", "COUNT", "A")


def table_local(name, kind="01", data=None, scores=("T", "E", "MI", "COUNT")):
    data = data or LOC
    pcs = list(next(iter(data.values()))["losses"][kind])
    lines = []
    avg = {pc: {s: [] for s in scores} for pc in pcs}
    for d in data:
        row = [SHORT[d]]
        for pc in pcs:
            c = data[d]["losses"][kind][pc]["scores"]
            vals = {s: c[s]["naurec"][0] for s in scores}
            best = min(vals, key=vals.get)
            for s in scores:
                avg[pc][s].append(vals[s])
                t = fmt(vals[s], 3)
                row.append(f"\\best{{{t}}}" if s == best else t)
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\midrule")
    row = ["Mean"]
    for pc in pcs:
        means = {s: float(np.mean(avg[pc][s])) for s in scores}
        best = min(means, key=means.get)
        for s in scores:
            t = fmt(means[s], 3)
            row.append(f"\\best{{{t}}}" if s == best else t)
    lines.append(" & ".join(row) + " \\\\")
    write(name, "\n".join(lines) + "\n")


def table_compact(name):
    """Main-text summary: mean n-AuReC over the eight datasets of the local
    benchmark, for the 0/1 and the cost-sensitive loss."""
    pcs = list(LOC[ALL[0]]["losses"]["01"])
    lines = []
    for kind, scores, label in (("01", ("T", "E", "MI", "BR", "COUNT"), "0/1"),
                                ("cost", ("T", "E", "MI", "E01", "COUNT"), "cost")):
        for pc in pcs:
            means, wins = {}, {}
            for s in scores:
                v = [LOC[d]["losses"][kind][pc]["scores"][s]["naurec"][0] for d in ALL]
                means[s] = float(np.mean(v))
            e = np.array([LOC[d]["losses"][kind][pc]["scores"]["E"]["naurec"][0] for d in ALL])
            best = min(means, key=means.get)
            row = [label, pc]
            for s in scores:
                t = fmt(means[s], 3)
                row.append(f"\\best{{{t}}}" if s == best else t)
            lines.append(" & ".join(row) + " \\\\")
        if kind == "01":
            lines.append("\\midrule")
    write(name, "\n".join(lines) + "\n")


def summary_local():
    out = {}
    for kind in ("01", "cost"):
        for pc in LOC[ALL[0]]["losses"][kind]:
            e = np.array([LOC[d]["losses"][kind][pc]["scores"]["E"]["naurec"][0] for d in ALL])
            for s in ("T", "MI", "BR", "COUNT", "A", "E01"):
                v = np.array([LOC[d]["losses"][kind][pc]["scores"][s]["naurec"][0] for d in ALL])
                out[f"{kind}/{pc}/{s}"] = dict(mean=float(v.mean()), E_mean=float(e.mean()),
                                               E_better_datasets=int((e < v).sum()))
            pr = [LOC[d]["losses"][kind][pc]["pred_full"][0] / LOC[d]["losses"][kind][pc]["regret_full"][0] for d in ALL]
            out[f"{kind}/{pc}/pred_over_real"] = [float(np.min(pr)), float(np.median(pr)), float(np.max(pr))]
            if SYN:
                pr = [SYN[d]["losses"][kind][pc]["pred_full"][0] / SYN[d]["losses"][kind][pc]["regret_full"][0] for d in SYN]
                out[f"{kind}/{pc}/pred_over_real_synth"] = [float(np.min(pr)), float(np.median(pr)), float(np.max(pr))]
    (TAB / "summary_local.json").write_text(json.dumps(out, indent=1))
    return out


def table_base():
    lines = [f"{PRETTY[d]} & {LS[d]['num_classes']} & {LS[d]['eval_size']:,} & "
             f"{LS[d]['eval_error']:.3f} \\\\".replace(",", "{,}") for d in DS]
    write("base.tex", "\n".join(lines) + "\n")


def numbers(s1, s2):
    """In-text numbers as LaTeX macros, so the prose cannot drift from the data."""
    names = {"correct": "Corr", "cost": "Cost", "prior_center": "Centre",
             "prior_flat": "Flat", "posterior": "Post"}
    sc = {"T": "T", "MI": "MI", "BR": "Br", "MAP": "Map", "E01": "Zo", "A": "A"}
    out = []
    for arm, an in names.items():
        for s, sn in sc.items():
            v = s1[f"{arm}/{s}"]
            out.append(f"\\newcommand{{\\win{an}{sn}}}{{{v['E_sig_better']}}}")
            out.append(f"\\newcommand{{\\lose{an}{sn}}}{{{v['E_sig_worse']}}}")
            out.append(f"\\newcommand{{\\ratio{an}{sn}}}{{{v['median_ratio']:.2f}}}")
        out.append(f"\\newcommand{{\\cells{an}}}{{{s1[f'{arm}/T']['cells']}}}")
        out.append(f"\\newcommand{{\\calib{an}}}{{{s1[f'{arm}/pred_over_real']['median']:.2f}}}")
    for arm, an in names.items():
        out.append(f"\\newcommand{{\\off{an}}}{{{s1[f'{arm}/off']:.1f}}}")
    cc = [c for d in DS for c in LS[d]["arms"]["correct"].values()]
    out.append(f"\\newcommand{{\\aurcT}}{{{sum(c['scores']['T']['aurc'] < c['scores']['E']['aurc'] for c in cc)}}}")
    if SYN:
        allr = [SYN[d]["losses"][k][pc]["pred_full"][0] / SYN[d]["losses"][k][pc]["regret_full"][0]
                for d in SYN for k in ("01", "cost") for pc in ("2", "10", "50")]
        out.append(f"\\newcommand{{\\synthlo}}{{{min(allr):.2f}}}")
        out.append(f"\\newcommand{{\\synthhi}}{{{max(allr):.2f}}}")
    for kind, kn in (("01", "Zo"), ("cost", "Cost")):
        for pc, pn in (("2", "Two"), ("10", "Ten"), ("50", "Fifty")):
            lo, med, hi = s2[f"{kind}/{pc}/pred_over_real"]
            out.append(f"\\newcommand{{\\loccal{kn}{pn}}}{{{med:.2f}}}")
            out.append(f"\\newcommand{{\\locwin{kn}{pn}}}{{{s2[f'{kind}/{pc}/T']['E_better_datasets']}}}")
            k = f"{kind}/{pc}/pred_over_real_synth"
            if k in s2:
                out.append(f"\\newcommand{{\\synthcal{kn}{pn}}}{{{s2[k][1]:.2f}}}")
    write("numbers.tex", "\n".join(out).replace("\\\\", "\\") + "\n")


if __name__ == "__main__":
    table_base()
    table_labelshift("correct", ("T", "MI", "E"), (1, 10, 100), "labelshift_main.tex")
    table_labelshift("correct", ("T", "A", "MI", "BR", "MAP", "E"), (0, 1),
                     "labelshift_full_a.tex", with_random=True)
    table_labelshift("correct", ("T", "A", "MI", "BR", "MAP", "E"), (10, 100),
                     "labelshift_full_b.tex", with_random=True)
    table_misspec("labelshift_misspec100.tex", m=100)
    table_labelshift("cost", ("T", "E01", "MI", "E"), (1, 10, 100), "labelshift_cost.tex")
    table_misspec("labelshift_misspec.tex")
    fig_labelshift()
    fig_labelshift_all()
    table_local("local_01.tex", "01", scores=LOCAL_SCORES)
    table_local("local_cost.tex", "cost", scores=("T", "E", "E01", "MI", "COUNT"))
    if SYN:
        table_local("local_synth_01.tex", "01", data=SYN, scores=LOCAL_SCORES)
    table_compact("local_compact.tex")
    s1 = summary_labelshift()
    s2 = summary_local()
    numbers(s1, s2)
    # ---- checks of the claims made in the prose
    cells = [(d, m, c) for d in DS for m, c in LS[d]["arms"]["correct"].items()]
    tab = [(d, m, c) for d, m, c in cells if m in ("1", "10", "100")]
    print("CHECK E lowest AuReC among T, MI, E in table cells:",
          sum(c["scores"]["E"]["aurec"] <= min(c["scores"]["T"]["aurec"], c["scores"]["MI"]["aurec"]) for _, _, c in tab), "/", len(tab))
    print("CHECK T lower AuRC than E:", sum(c["scores"]["T"]["aurc"] < c["scores"]["E"]["aurc"] for _, _, c in cells), "/", len(cells),
          [(d, m) for d, m, c in cells if c["scores"]["T"]["aurc"] >= c["scores"]["E"]["aurc"]])
    print("CHECK MI worse than T (point):", sum(c["scores"]["MI"]["aurec"] > c["scores"]["T"]["aurec"] for _, _, c in cells), "/", len(cells))
    for d in DS:
        r = [c["mean_E"] / c["scores"]["E"]["regret_full"] for _, m, c in [x for x in cells if x[0] == d] if c["scores"]["E"]["regret_full"] > 2e-3]
        print("CHECK calib", d, "median pred/real %.2f (n=%d)" % (np.median(r), len(r)))
    for arm in ("prior_center", "prior_flat", "posterior"):
        r = [c["mean_E"] / c["scores"]["E"]["regret_full"] for d in DS for m, c in LS[d]["arms"][arm].items() if c["scores"]["E"]["regret_full"] > 2e-3]
        print("CHECK calib", arm, "frac pred<real %.2f" % np.mean(np.array(r) < 1))
    if SYN:
        allr = [SYN[d]["losses"][k][pc]["pred_full"][0] / SYN[d]["losses"][k][pc]["regret_full"][0] for d in SYN for k in ("01", "cost") for pc in ("2", "10", "50")]
        print("CHECK synth pred/real range %.2f-%.2f" % (min(allr), max(allr)))
        print("CHECK synth E best:", sum(min(SYN[d]["losses"][k][pc]["scores"], key=lambda s_: SYN[d]["losses"][k][pc]["scores"][s_]["naurec"][0] if s_ not in ("E01",) or k == "cost" else 9) in ("E",) for d in SYN for k in ("01", "cost") for pc in ("2", "10", "50")), "/", len(allr))
    for k, v in s1.items():
        print(k, v)
    for k, v in s2.items():
        print(k, v)
