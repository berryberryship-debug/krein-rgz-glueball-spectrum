# krein-rgz-glueball-spectrum

[![Verification Analytique et Numerique (T1-T15)](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/main.yml/badge.svg)](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/main.yml)
[![Generation Figures LinkedIn et Rapport PDF](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/generate_figures_and_pdf.yml/badge.svg)](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/generate_figures_and_pdf.yml)

Spectroscopie des glueballs ($2g$ et $3g$) et facteur de forme $F_{0^{++}}(Q^2)$ dans le formalisme Refined Gribov–Zwanziger (RGZ) en espace de Krein ($D=4$).

## Structure

- **Socle certifié (`T1`–`T15`)** : `01_rgz_propagator.py` (pôles complexes, $\rho \equiv 0$, violation OS) · `02_tensor_bubbles_2pt.py` (bulles $\overline{\mathrm{MS}}$, $Z_G > 0$, spectre $0^{++}, 2^{++}, 0^{-+}$) · `03_triangle_formfactor_3pt.py` (Cayley–Menger, réduction radiale $F_{0^{++}}(Q^2)$, $r_{\mathrm{rms}}$) · `04_sunset_3gluon_2loop.py` (Symanzik 2 boucles, $1^{-+}, 1^{--}, 3^{--}$) · `05_uncertainty_and_largeN.py` (échelle 't Hooft, extinction $d^{abc}$ en $\mathrm{SU}(2)$, convergence).
- **Branche B (exploratoire)** : `06_spontaneous_quartet_vev.py` (modèle jouet VEV / $\Delta_{\mathrm{quad}}$) · `07_brst_cohomology_toy_check.py` (nilpotence BRST $s^2=0$) · `rgz_param_bridge.py` (passerelle algébrique).
- **Données, tests et manuscrit** : `config_lattice_su3.json` · `tests/test_theorems.py` · `make_figures.py` · `generate_figures_and_report.py` · `krein-rgz-glueball-spectrum.tex`.

## Résultats $\mathrm{SU}(3)$ (Socle `01`–`05`)

| Calibration réseau | $M_{0^{++}}$ [GeV] | $M_{2^{++}}$ [GeV] | $M_{0^{-+}}$ [GeV] | $r_{\mathrm{rms}}$ [fm] |
|---|---:|---:|---:|---:|
| Dudal et al. (2011) | $1{,}5502$ | $2{,}2777$ | $2{,}4792$ | $0{,}4200$ |
| Oliveira & Silva (2012) | $1{,}6308$ | $2{,}3166$ | $2{,}5364$ | $0{,}4200$ |
| Cucchieri & Mendes (2010) | $1{,}6771$ | $2{,}3269$ | $2{,}5803$ | $0{,}4200$ |

- **Monte Carlo ($1\sigma$, $N=120$, Dudal 2011)** : $M_{0^{++}} = 1{,}5518 \pm 0{,}0526$, $M_{2^{++}} = 2{,}2797 \pm 0{,}0645$, $M_{0^{-+}} = 2{,}4843 \pm 0{,}0924\text{ GeV}$ (repère BESIII $X(2370)$ en $0^{-+}$).
- **Secteur $3g$ (noyau calibré $\alpha_s^{\mathrm{IR}}=0{,}52$)** : $M_{1^{-+}} = 2{,}6342$, $M_{1^{--}} = 2{,}9189$ (nul en $\mathrm{SU}(2)$), $M_{3^{--}} = 3{,}0380\text{ GeV}$.

## Exécution

```bash
pip install -r requirements.txt && pytest -v tests/test_theorems.py
