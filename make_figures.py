"""
Génère les trois figures principales de l'étude dans le dossier figures/ :
  1. figures/fig1_spectrum_su3.png      : Masses 0++, 2++, 0-+ (GeV) par jeu réseau
  2. figures/fig2_formfactor_0pp.png    : Facteur de forme normalisé F(Q^2)/F(0)
  3. figures/fig3_large_n_scaling.png   : Évolution du spectre en fonction de N_c
"""

from pathlib import Path
import importlib
import numpy as np
import matplotlib.pyplot as plt

mod02 = importlib.import_module("02_tensor_bubbles_2pt")
mod03 = importlib.import_module("03_triangle_formfactor_3pt")
mod05 = importlib.import_module("05_uncertainty_and_largeN")


def main():
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    configs = mod02.load_configs()
    dataset_names = ["dudal_2011", "oliveira_silva_2012", "cucchieri_mendes_2010"]
    channels = ["0++", "2++", "0-+"]

    # --- Figure 1 : Spectre par jeu de paramètres réseau ---
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(dataset_names))
    width = 0.24

    for idx, ch in enumerate(channels):
        vals = [mod02.solve_single_parameter_set(configs[d])[ch]["M_GeV"] for d in dataset_names]
        ax.bar(x + (idx - 1) * width, vals, width=width, label=f"Canal ${ch}$")

    ax.set_xticks(x)
    ax.set_xticklabels(dataset_names)
    ax.set_ylabel("Masse du glueball $M_G$ (GeV)")
    ax.set_title("Spectre des glueballs $\\mathrm{SU}(3)$ selon les jeux RGZ sur réseau")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_spectrum_su3.png", dpi=200)
    plt.close(fig)

    # --- Figure 2 : Facteur de forme F_0++(Q^2) / F_0++(0) ---
    cfg_ref = configs["dudal_2011"]
    q2_vals = np.linspace(0.0, 6.0, 13)
    f0 = mod03.compute_form_factor_raw(0.0, 1.71, cfg_ref, epsrel=1e-7).real
    f_norm = [mod03.compute_form_factor_raw(q2, 1.71, cfg_ref, epsrel=1e-7).real / f0 for q2 in q2_vals]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(q2_vals, f_norm, "o-", lw=2)
    ax.set_xlabel("Impulsion transférée $Q^2$ ($\\mathrm{GeV}^2$)")
    ax.set_ylabel("$F_{0^{++}}(Q^2) / F_{0^{++}}(0)$")
    ax.set_title("Facteur de forme du glueball $0^{++}$ dans la région de genre espace")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_formfactor_0pp.png", dpi=200)
    plt.close(fig)

    # --- Figure 3 : Évolution avec N_c ---
    n_list = [2, 3, 4, 5, 8, 12]
    m0_list, m2_list, mps_list = [], [], []
    for n_c in n_list:
        m = mod05.predict_sun_spectrum(n_c, cfg_ref, limit=120, epsrel=1e-7)["masses_GeV"]
        m0_list.append(m["0++"])
        m2_list.append(m["2++"])
        mps_list.append(m["0-+"])

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(n_list, m0_list, "s-", label="$0^{++}$")
    ax.plot(n_list, m2_list, "o-", label="$2^{++}$")
    ax.plot(n_list, mps_list, "^-", label="$0^{-+}$")
    ax.set_xlabel("Nombre de couleurs $N_c$")
    ax.set_ylabel("Masse effective (GeV)")
    ax.set_title("Évolution du multiplet à 2 gluons dans $\\mathrm{SU}(N_c)$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_large_n_scaling.png", dpi=200)
    plt.close(fig)

    print("Figures enregistrées dans le dossier figures/.")


if __name__ == "__main__":
    main()
