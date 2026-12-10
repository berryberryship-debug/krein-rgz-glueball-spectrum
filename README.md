# krein-rgz-glueball-spectrum

[![Verification Analytique et Numerique (T1-T15)](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/main.yml/badge.svg)](https://github.com/berryberryship-debug/krein-rgz-glueball-spectrum/actions/workflows/main.yml)

Banc d'essai numérique et analytique pour la spectroscopie des états liés de gluons (glueballs à deux et trois gluons) à partir du propagateur de gluon Refined Gribov–Zwanziger (RGZ) quantifié dans un espace de Krein à métrique indéfinie.

Le dépôt est structuré en **cinq modules autonomes** et une suite de validation continue (`pytest`) vérifiant **15 théorèmes et propriétés structurelles (T1–T15)** en unités physiques ($\text{GeV}$, $\text{fm}$).

---

## Architecture du dépôt

```text
krein-rgz-glueball-spectrum/
├── config_lattice_su3.json         # Paramètres RGZ SU(3) sur réseau (Dudal 2011, Oliveira 2012, Cucchieri 2010)
├── 01_rgz_propagator.py            # Décomposition spectrale de Krein, résidus R_± et réalité de D(k²) (T1–T3)
├── 02_tensor_bubbles_2pt.py        # Bulles renormalisées à 1 boucle, résidus Z_G > 0 et spectre 0++, 2++, 0-+ (T4–T6)
├── 03_triangle_formfactor_3pt.py   # Verrou de Cayley–Menger, facteur de forme F_0++(Q²) et rayon RMS (T7–T9)
├── 04_sunset_3gluon_2loop.py       # Sunset à 2 boucles, quotient de Symanzik, exotique 1-+ et oddéron 1--, 3-- (T10–T12)
├── 05_uncertainty_and_largeN.py    # Limite de 't Hooft, annulation d^{abc} en SU(2) et convergence numérique (T13–T15)
├── make_figures.py                 # Génération des figures de synthèse
├── requirements.txt                # Dépendances Python (numpy, scipy, matplotlib, pytest)
└── tests/
    └── test_theorems.py            # Suite de validation automatisée CI/CD (T1–T15)
