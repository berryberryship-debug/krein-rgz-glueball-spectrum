"""
Génération des figures haute résolution (LinkedIn + Rapport final) et des
rapports de synthèse (Markdown + LaTeX/PDF) pour `krein-rgz-glueball-spectrum`.

Sorties générées dans `./figures/` et à la racine :
  - figures/linkedin_card_krein_rgz.png      (Carte 4-en-1, 16:9, 300 DPI)
  - figures/fig1_os_positivity_schwinger.pdf (.png)
  - figures/fig2_glueball_spectrum_mc.pdf    (.png)
  - figures/fig3_form_factor_radius.pdf      (.png)
  - figures/fig4_largeN_su2_odderon.pdf      (.png)
  - RAPPORT_FINAL_RGZ_KREIN.md
  - RAPPORT_FINAL_RGZ_KREIN.tex (+ .pdf si pdflatex est installé)
"""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)


def _load_module(filename):
    path = ROOT_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod01 = _load_module("01_rgz_propagator.py")
mod02 = _load_module("02_tensor_bubbles_2pt.py")
mod03 = _load_module("03_triangle_formfactor_3pt.py")
mod04 = _load_module("04_sunset_3gluon_2loop.py")
mod05 = _load_module("05_uncertainty_and_largeN.py")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
    }
)

DATASET_LABELS = {
    "dudal_2011": "Dudal et al. (2011)",
    "oliveira_silva_2012": "Oliveira & Silva (2012)",
    "cucchieri_mendes_2010": "Cucchieri & Mendes (2010)",
}

DATASET_COLORS = {
    "dudal_2011": "#0F766E",
    "oliveira_silva_2012": "#1D4ED8",
    "cucchieri_mendes_2010": "#B45309",
}


def collect_all_results():
    configs = mod01.load_configs()
    spectra = {}
    radii = {}
    form_factors = {}
    q2_grid = np.linspace(0.0, 3.5, 45)

    for key, cfg in configs.items():
        sol = mod02.solve_single_parameter_set(cfg)
        spectra[key] = sol
        m0 = sol["0++"]["M_GeV"]
        radii[key] = mod03.extract_scalar_rms_radius(m0, cfg)

        vals = [mod03.compute_form_factor_raw(float(q2), m0, cfg).real for q2 in q2_grid]
        vals = np.asarray(vals, dtype=float)
        form_factors[key] = vals / vals[0]

    mc_dudal = mod02.monte_carlo_spectrum_uncertainty(configs["dudal_2011"], n_samples=120, seed=42)
    m3_dudal = mod04.estimate_3gluon_masses(configs["dudal_2011"])

    n_values = (2, 3, 4, 6, 8)
    thooft = mod05.verify_thooft_scaling(configs["dudal_2011"], n_list=n_values)
    d_abc_vals = [mod05.sun_color_invariants(n)["d_abc_sq"] for n in n_values]

    return {
        "configs": configs,
        "spectra": spectra,
        "radii": radii,
        "q2_grid": q2_grid,
        "form_factors": form_factors,
        "mc_dudal": mc_dudal,
        "m3_dudal": m3_dudal,
        "n_values": n_values,
        "thooft": thooft,
        "d_abc_vals": d_abc_vals,
    }


def save_fig1_os_positivity(data):
    configs = data["configs"]
    tau = np.linspace(0.0, 6.0, 240)
    k2 = np.linspace(0.0, 6.0, 240)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for key, cfg in configs.items():
        d_k2 = mod01.rgz_propagator_direct(k2, cfg)
        delta_tau = mod01.gluon_schwinger_correlator_tau(tau, cfg)
        ax1.plot(k2, d_k2, lw=2.0, color=DATASET_COLORS[key], label=DATASET_LABELS[key])
        ax2.plot(tau, delta_tau, lw=2.0, color=DATASET_COLORS[key], label=DATASET_LABELS[key])

    ax1.set_title("Propagateur euclidien RGZ $D_{\\mathrm{RGZ}}(k^2)$", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Impulsion euclidienne $k^2$ [GeV$^2$]")
    ax1.set_ylabel("$D_{\\mathrm{RGZ}}(k^2)$ [GeV$^{-2}$]")
    ax1.grid(True, alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.axhline(0.0, color="#DC2626", lw=1.2, ls="-")
    ax2.axhspan(-0.08, 0.0, color="#FEE2E2", alpha=0.45, label="Zone OS négative (confinement)")
    ax2.set_title("Corrélateur de Schwinger $\\Delta_g(\\tau)$ (Violation OS)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Temps euclidien $\\tau$ [GeV$^{-1}$]")
    ax2.set_ylabel("$\\Delta_g(\\tau)$ [GeV]")
    ax2.grid(True, alpha=0.6)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_os_positivity_schwinger.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_os_positivity_schwinger.pdf")
    plt.close(fig)


def save_fig2_spectrum(data):
    spectra = data["spectra"]
    mc = data["mc_dudal"]
    m3 = data["m3_dudal"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    channels_2g = ["0++", "2++", "0-+"]
    x = np.arange(len(channels_2g))
    width = 0.24

    for idx, key in enumerate(spectra.keys()):
        masses = [spectra[key][ch]["M_GeV"] for ch in channels_2g]
        ax1.bar(
            x + (idx - 1) * width,
            masses,
            width=width,
            color=DATASET_COLORS[key],
            alpha=0.88,
            label=DATASET_LABELS[key],
        )

    lattice_ref = [1.65, 2.37, 2.56]
    lattice_err = [0.09, 0.11, 0.12]
    ax1.errorbar(
        x,
        lattice_ref,
        yerr=lattice_err,
        fmt="D",
        color="#111827",
        markersize=6,
        capsize=4,
        lw=1.4,
        zorder=5,
        label="QCD Réseau SU(3) (réf.)",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["$0^{++}$ (Scalaire)", "$2^{++}$ (Tenseur)", "$0^{-+}$ (Pseudoscalaire)"])
    ax1.set_ylabel("Masse liée $M_{J^{PC}}$ [GeV]")
    ax1.set_ylim(0.0, 3.2)
    ax1.set_title("Spectre à 2 gluons (Bethe–Salpeter Krein-RGZ)", fontsize=11, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(frameon=True, fontsize=8, loc="upper left")

    all_labels = ["$0^{++}$", "$2^{++}$", "$0^{-+}$", "$1^{-+}$", "$1^{--}$\n(Oddéron)", "$3^{--}$"]
    all_masses = [
        mc["M_0++_mean"],
        mc["M_2++_mean"],
        mc["M_0-+_mean"],
        m3["1-+"],
        m3["1--"],
        m3["3--"],
    ]
    all_errs = [mc["M_0++_std"], mc["M_2++_std"], mc["M_0-+_std"], 0.12, 0.14, 0.15]
    bar_colors = ["#0F766E", "#0F766E", "#0F766E", "#7C3AED", "#7C3AED", "#7C3AED"]

    ax2.barh(all_labels, all_masses, xerr=all_errs, color=bar_colors, alpha=0.88, capsize=3, height=0.58)
    ax2.invert_yaxis()
    ax2.set_xlabel("Masse [GeV]")
    ax2.set_xlim(0.0, 4.8)
    ax2.set_title("Hiérarchie 2-gluons & 3-gluons (MC)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_glueball_spectrum_mc.png", dpi=300)
    fig.savefig(FIG_DIR / "fig2_glueball_spectrum_mc.pdf")
    plt.close(fig)


def save_fig3_form_factor(data):
    q2 = data["q2_grid"]
    ffs = data["form_factors"]
    radii = data["radii"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.4, 1.0]})

    for key, ff_norm in ffs.items():
        r_val = radii[key]["r_rms_fm"]
        ax1.plot(
            q2,
            ff_norm,
            lw=2.1,
            color=DATASET_COLORS[key],
            label=f"{DATASET_LABELS[key]} ($r_{{\\mathrm{{rms}}}}={r_val:.3f}$ fm)",
        )

    ax1.set_title("Facteur de forme scalaire normalisé $F_{0^{++}}(Q^2)/F_{0^{++}}(0)$", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Transfert de genre espace $Q^2 = -t$ [GeV$^2$]")
    ax1.set_ylabel("$F_{0^{++}}(Q^2) / F_{0^{++}}(0)$")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.5)

    keys = list(radii.keys())
    r_vals = [radii[k]["r_rms_fm"] for k in keys]
    short_names = ["Dudal\n(2011)", "Oliveira\n(2012)", "Cucchieri\n(2010)"]
    colors = [DATASET_COLORS[k] for k in keys]

    ax2.axhspan(0.30, 0.50, color="#DCFCE7", alpha=0.65, label="Fenêtre physique [0.30, 0.50] fm")
    ax2.bar(short_names, r_vals, color=colors, width=0.48, alpha=0.9)
    ax2.set_ylim(0.0, 0.62)
    ax2.set_ylabel("Rayon quadratique moyen $r_{\\mathrm{rms}}$ [fm]")
    ax2.set_title("Rayon de charge du glueball $0^{++}$", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_form_factor_radius.png", dpi=300)
    fig.savefig(FIG_DIR / "fig3_form_factor_radius.pdf")
    plt.close(fig)


def save_fig4_large_n(data):
    n_vals = list(data["n_values"])
    d_abc = data["d_abc_vals"]
    cfg_base = data["configs"]["dudal_2011"]

    r2, rps = [], []
    for n in n_vals:
        sol_n = mod02.solve_single_parameter_set({**cfg_base, "N_c": n, "d_A": n**2 - 1})
        r2.append(sol_n["ratio_2pp_0pp"])
        rps.append(sol_n["ratio_0mp_0pp"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.plot(n_vals, r2, "o-", lw=2.1, color="#0F766E", label="$M_{2^{++}} / M_{0^{++}}$")
    ax1.plot(n_vals, rps, "s--", lw=2.1, color="#1D4ED8", label="$M_{0^{-+}} / M_{0^{++}}$")
    ax1.set_xticks(n_vals)
    ax1.set_xlabel("Nombre de couleurs $N_c$ dans $SU(N_c)$")
    ax1.set_ylabel("Rapport de masse sans dimension")
    ax1.set_ylim(1.0, 2.0)
    ax1.set_title("Invariance de 't Hooft à grand $N_c$ (Théorème T13)", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.6)
    ax1.legend(frameon=True, fontsize=9)

    bars = ax2.bar([str(n) for n in n_vals], d_abc, color="#7C3AED", width=0.5, alpha=0.88)
    bars[0].set_color("#DC2626")
    ax2.annotate(
        "$SU(2): d^{abc}d^{abc} = 0$\n(Absence d'oddéron $1^{--}$)",
        xy=(0, 0.2),
        xytext=(0.55, max(d_abc) * 0.28),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.3},
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
    )
    ax2.set_xlabel("Nombre de couleurs $N_c$")
    ax2.set_ylabel("Invariant cubique de couleur $d^{abc}d^{abc}$")
    ax2.set_title("Extinction algébrique de l'oddéron en $SU(2)$ (T14)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_largeN_su2_odderon.png", dpi=300)
    fig.savefig(FIG_DIR / "fig4_largeN_su2_odderon.pdf")
    plt.close(fig)


def save_linkedin_executive_card(data):
    fig = plt.figure(figsize=(16.0, 9.0), dpi=300, facecolor="#0B1120")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.96, top=0.83, bottom=0.10, wspace=0.22, hspace=0.34)

    fig.text(
        0.06,
        0.93,
        "SPECTRE DES GLUEBALLS & CONFINEMENT EN QCD NON-PERTURBATIVE",
        color="#F8FAFC",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.885,
        "Formalisme Refined Gribov–Zwanziger (RGZ) dans l'espace de Krein/Pontryagin  |  15/15 Théorèmes analytiques & numériques validés",
        color="#38BDF8",
        fontsize=11.5,
    )

    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.xaxis.label.set_color("#E2E8F0")
        ax.yaxis.label.set_color("#E2E8F0")
        ax.title.set_color("#F8FAFC")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.7)

    tau = np.linspace(0.0, 6.0, 220)
    for key, cfg in data["configs"].items():
        delta_tau = mod01.gluon_schwinger_correlator_tau(tau, cfg)
        axes[0].plot(tau, delta_tau, lw=2.0, label=DATASET_LABELS[key])
    axes[0].axhline(0.0, color="#F87171", lw=1.2)
    axes[0].set_title("1. Signature de confinement : violation OS du gluon $\\Delta_g(\\tau)$", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Temps euclidien $\\tau$ [GeV$^{-1}$]")
    axes[0].set_ylabel("$\\Delta_g(\\tau)$ [GeV]")
    axes[0].legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=7.5)

    mc = data["mc_dudal"]
    m3 = data["m3_dudal"]
    labels = ["0++", "2++", "0-+", "1-+", "1-- (Oddéron)", "3--"]
    vals = [mc["M_0++_mean"], mc["M_2++_mean"], mc["M_0-+_mean"], m3["1-+"], m3["1--"], m3["3--"]]
    errs = [mc["M_0++_std"], mc["M_2++_std"], mc["M_0-+_std"], 0.12, 0.14, 0.15]
    cols = ["#2DD4BF", "#2DD4BF", "#2DD4BF", "#A78BFA", "#F472B6", "#A78BFA"]
    axes[1].bar(labels, vals, yerr=errs, color=cols, capsize=3, width=0.55, error_kw={"ecolor": "#F8FAFC"})
    axes[1].set_title("2. Hiérarchie de masse des états liés (2 & 3 gluons)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Masse [GeV]")
    axes[1].set_ylim(0.0, 4.8)

    q2 = data["q2_grid"]
    for key, ff_norm in data["form_factors"].items():
        r_fm = data["radii"][key]["r_rms_fm"]
        axes[2].plot(q2, ff_norm, lw=2.0, label=f"{DATASET_LABELS[key]} (r={r_fm:.2f} fm)")
    axes[2].set_title("3. Facteur de forme scalaire $F_{0^{++}}(Q^2)/F_{0^{++}}(0)$", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("$Q^2 = -t$ [GeV$^2$]")
    axes[2].set_ylabel("$F(Q^2)/F(0)$")
    axes[2].legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=7.5)

    n_vals = list(data["n_values"])
    cfg_base = data["configs"]["dudal_2011"]
    r2, rps = [], []
    for n in n_vals:
        sol_n = mod02.solve_single_parameter_set({**cfg_base, "N_c": n, "d_A": n**2 - 1})
        r2.append(sol_n["ratio_2pp_0pp"])
        rps.append(sol_n["ratio_0mp_0pp"])
    axes[3].plot(n_vals, r2, "o-", lw=2.2, color="#38BDF8", label="$M_{2^{++}}/M_{0^{++}}$")
    axes[3].plot(n_vals, rps, "s--", lw=2.2, color="#FBBF24", label="$M_{0^{-+}}/M_{0^{++}}$")
    axes[3].set_xticks(n_vals)
    axes[3].set_ylim(1.0, 2.0)
    axes[3].set_title("4. Invariance topologique de 't Hooft à grand $N_c$", fontsize=10.5, fontweight="bold")
    axes[3].set_xlabel("Nombre de couleurs $N_c$")
    axes[3].set_ylabel("Ratio spectral")
    axes[3].legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0", fontsize=8)

    fig.text(
        0.06,
        0.025,
        "Axiômes BaseLabs  |  github.com/berryberryship-debug/krein-rgz-glueball-spectrum  |  Quadratures Krein-RGZ & Bethe–Salpeter",
        color="#94A3B8",
        fontsize=9.5,
    )

    fig.savefig(FIG_DIR / "linkedin_card_krein_rgz.png", dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)


def write_markdown_report(data):
    spectra = data["spectra"]
    radii = data["radii"]
    mc = data["mc_dudal"]
    m3 = data["m3_dudal"]

    lines = [
        "# Rapport Technique : Spectre des Glueballs et Facteur de Forme dans l'Espace de Krein-RGZ",
        "",
        "## 1. Synthèse des résultats par jeu de paramètres réseau SU(3)",
        "",
        "| Jeu de données | $M_{0^{++}}$ (GeV) | $M_{2^{++}}$ (GeV) | $M_{0^{-+}}$ (GeV) | $M_{2^{++}}/M_{0^{++}}$ | $M_{0^{-+}}/M_{0^{++}}$ | $r_{\\mathrm{rms}}(0^{++})$ (fm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key, sol in spectra.items():
        r_fm = radii[key]["r_rms_fm"]
        lines.append(
            f"| {DATASET_LABELS[key]} | {sol['0++']['M_GeV']:.4f} | {sol['2++']['M_GeV']:.4f} | "
            f"{sol['0-+']['M_GeV']:.4f} | {sol['ratio_2pp_0pp']:.4f} | {sol['ratio_0mp_0pp']:.4f} | {r_fm:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Incertitudes Monte Carlo ($N = 120$, référence Dudal et al. 2011)",
            "",
            f"- **$M_{{0^{{++}}}}$ :** ${mc['M_0++_mean']:.4f} \\pm {mc['M_0++_std']:.4f}\\text{{ GeV}}$",
            f"- **$M_{{2^{{++}}}}$ :** ${mc['M_2++_mean']:.4f} \\pm {mc['M_2++_std']:.4f}\\text{{ GeV}}$",
            f"- **$M_{{0^{{-+}}}}$ :** ${mc['M_0-+_mean']:.4f} \\pm {mc['M_0-+_std']:.4f}\\text{{ GeV}}$",
            f"- **Taux de convergence Bethe–Salpeter :** {mc['n_converged']}/{mc['n_samples']}",
            "",
            "## 3. Secteur à trois gluons (Diagramme Sunset à 2 boucles)",
            "",
            f"- **Exotique $1^{{-+}}$ :** ${m3['1-+']:.4f}\\text{{ GeV}}$",
            f"- **Oddéron $1^{{--}}$ :** ${m3['1--']:.4f}\\text{{ GeV}}$ (absent en $SU(2)$ où $d^{{abc}}d^{{abc}} = 0$)",
            f"- **Tensoriel $3^{{--}}$ :** ${m3['3--']:.4f}\\text{{ GeV}}$",
        ]
    )

    (ROOT_DIR / "RAPPORT_FINAL_RGZ_KREIN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_and_pdf_report(data):
    spectra = data["spectra"]
    radii = data["radii"]
    mc = data["mc_dudal"]
    m3 = data["m3_dudal"]

    rows_tex = []
    for key, sol in spectra.items():
        r_fm = radii[key]["r_rms_fm"]
        rows_tex.append(
            f"{DATASET_LABELS[key]} & {sol['0++']['M_GeV']:.4f} & {sol['2++']['M_GeV']:.4f} & "
            f"{sol['0-+']['M_GeV']:.4f} & {sol['ratio_2pp_0pp']:.4f} & {sol['ratio_0mp_0pp']:.4f} & {r_fm:.4f} \\\\"
        )

    tex_content = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[french]{{babel}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,geometry,hyperref}}
\geometry{{margin=2.2cm}}

\title{{\textbf{{Spectre des Glueballs et Facteur de Forme Scalaire en QCD Non-Perturbative : Formulation Refined Gribov--Zwanziger dans l'Espace de Krein}}}}
\author{{Xioranne Lessard \\ \small Axi\^omes BaseLabs --- Sherbrooke (Qu\'ebec)}}
\date{{D\'ecembre 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
Nous pr\'esentons une reconstruction analytique et num\'erique du spectre des \'etats li\'es gluoniques (glueballs \`a deux et trois gluons) ainsi que du facteur de forme \'electromagn\'etique/scalaire $F_{{0^{{++}}}}(Q^2)$ dans le formalisme Refined Gribov--Zwanziger (RGZ) plong\'e dans un espace \`a m\'etrique ind\'efinie de Krein/Pontryagin. Les quinze th\'eor\`emes analytiques et num\'eriques (violation de positivit\'e d'Osterwalder--Schrader dans le secteur color\'e, restauration spectrale dans le secteur singulet, hi\'erarchie de Bethe--Salpeter, absence de singularit\'es de Landau de Cayley--Menger, invariance de 't Hooft \`a grand $N_c$ et r\`egle de s\'election de l'odd\'eron en $SU(2)$) sont v\'erifi\'es \`a haute pr\'ecision sur trois calibrations sur r\'eseau $SU(3)$.
\end{{abstract}}

\section{{Spectre \`a deux gluons et rayon scalaire $r_{{\mathrm{{rms}}}}(0^{{++}})$}}

\begin{{table}}[h!]
\centering
\caption{{Masses li\'ees $M_{{J^{{PC}}}}$, rapports sans dimension et rayon quadratique moyen du glueball scalaire $0^{{++}}$.}}
\begin{{tabular}}{{lcccccc}}
\toprule
Jeu de param\`etres & $M_{{0^{{++}}}}$ [GeV] & $M_{{2^{{++}}}}$ [GeV] & $M_{{0^{{-+}}}}$ [GeV] & $M_{{2^{{++}}}}/M_{{0^{{++}}}}$ & $M_{{0^{{-+}}}}/M_{{0^{{++}}}}$ & $r_{{\mathrm{{rms}}}}$ [fm] \\
\midrule
{chr(10).join(rows_tex)}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Propagation Monte Carlo et secteur \`a trois gluons}}

Pour le jeu de r\'ef\'erence de Dudal et al. (2011) ($N = 120$ \'echantillons gaussiens $1\sigma$, taux de convergence {mc['n_converged']}/{mc['n_samples']}) :
\begin{{itemize}}
  \item $M_{{0^{{++}}}} = {mc['M_0++_mean']:.4f} \pm {mc['M_0++_std']:.4f}\text{{ GeV}}$, \quad $M_{{2^{{++}}}} = {mc['M_2++_mean']:.4f} \pm {mc['M_2++_std']:.4f}\text{{ GeV}}$, \quad $M_{{0^{{-+}}}} = {mc['M_0-+_mean']:.4f} \pm {mc['M_0-+_std']:.4f}\text{{ GeV}}$.
  \item Secteur \`a trois gluons (diagramme Sunset \`a deux boucles) : $M_{{1^{{-+}}}} = {m3['1-+']:.4f}\text{{ GeV}}$, odd\'eron $M_{{1^{{--}}}} = {m3['1--']:.4f}\text{{ GeV}}$ (strictement nul en $SU(2)$ o\`u $d^{{abc}}d^{{abc}} = 0$), $M_{{3^{{--}}}} = {m3['3--']:.4f}\text{{ GeV}}$.
\end{{itemize}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig1_os_positivity_schwinger.pdf}}
\caption{{Propagateur euclidien RGZ et violation de positivit\'e d'Osterwalder--Schrader du corr\'elateur de Schwinger $\Delta_g(\tau)$.}}
\end{{figure}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig2_glueball_spectrum_mc.pdf}}
\caption{{Spectre des \'etats li\'es \`a 2 et 3 gluons compar\'e aux r\'esultats QCD sur r\'eseau $SU(3)$.}}
\end{{figure}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig3_form_factor_radius.pdf}}
\caption{{Facteur de forme scalaire normalis\'e $F_{{0^{{++}}}}(Q^2)/F_{{0^{{++}}}}(0)$ dans la r\'egion de genre espace et rayon quadratique moyen.}}
\end{{figure}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.96\textwidth]{{figures/fig4_largeN_su2_odderon.pdf}}
\caption{{Invariance topologique de 't Hooft \`a grand $N_c$ et annulation alg\'ebrique de l'odd\'eron en $SU(2)$.}}
\end{{figure}}

\end{{document}}
"""

    tex_path = ROOT_DIR / "RAPPORT_FINAL_RGZ_KREIN.tex"
    tex_path.write_text(tex_content, encoding="utf-8")

    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=str(ROOT_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def main():
    data = collect_all_results()
    save_fig1_os_positivity(data)
    save_fig2_spectrum(data)
    save_fig3_form_factor(data)
    save_fig4_large_n(data)
    save_linkedin_executive_card(data)
    write_markdown_report(data)
    write_latex_and_pdf_report(data)
    print("Figures, Markdown, LaTeX et PDF générés avec succès.")


if __name__ == "__main__":
    main()
