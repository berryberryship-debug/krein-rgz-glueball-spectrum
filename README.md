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
```

---

## Théorèmes et propriétés vérifiés (T1–T15)

| ID | Module source | Énoncé mathématique et physique validé | Critère de validation |
|---|---|---|---|
| **T1** | `01_rgz_propagator.py` | Décomposition spectrale exacte : $R_+ + R_- = 1$ et $R_+ m_-^2 + R_- m_+^2 = M_1^2$. | $\epsilon_{\text{alg}} < 10^{-14}$ |
| **T2** | `01_rgz_propagator.py` | Positivité et réalité stricte du propagateur euclidien : $D_{\text{RGZ}}(k^2) > 0$, $\operatorname{Im} D_{\text{RGZ}}(k^2) = 0$ pour tout $k^2 \ge 0$. | $\max \Vert{}\operatorname{Im} D\Vert{} < 10^{-15}$ |
| **T3** | `01_rgz_propagator.py` | Structure $J$-auto-adjointe dans l'espace de Krein/Pontryagin et annulation de la densité spectrale de Källén–Lehmann. | $\Vert{}\text{poids}\Vert{} < 10^{-14}$ |
| **T4** | `02_tensor_bubbles_2pt.py` | Renormalisation $\overline{\mathrm{MS}}$ d'ordre $s^2$ et annulation des coupures imaginaires à 1 boucle sur $s > 0$. | $\max \Vert{}\operatorname{Im} \Pi_{J^{PC}}^{\text{ren}}\Vert{} < 10^{-13}$ |
| **T5** | `02_tensor_bubbles_2pt.py` | Positivité stricte des résidus physiques des pôles de Bethe–Salpeter : $Z_G = [K_{J^{PC}}^2 (\Pi_{J^{PC}}^{\text{ren}})'(M_G^2)]^{-1} > 0$. | $Z_G > 0$ sur $0^{++}, 2^{++}, 0^{-+}$ |
| **T6** | `02_tensor_bubbles_2pt.py` | Hiérarchie du multiplet à 2 gluons ($M_{0^{++}} < M_{2^{++}} < M_{0^{-+}}$) et stabilité des rapports sous propagation Monte Carlo $1\sigma$. | $M_{0^{++}} \in [1{,}50,\, 1{,}90]\text{ GeV}$ |
| **T7** | `03_triangle_formfactor_3pt.py` | Verrou cinématique de Cayley–Menger : absence de singularités de Landau réelles ($\det Y \neq 0$) sur les 8 branches dès que $M_G > M_{\text{crit}}$. | $\min \Vert{}\det Y\Vert{} > 10^{-3}$ |
| **T8** | `03_triangle_formfactor_3pt.py` | Analyticité dans la région de genre espace $Q^2 = -t \ge 0$ ($\operatorname{Im} F_{0^{++}}(Q^2) = 0$) et décroissance monotone sous habillage Bethe–Salpeter. | $F(Q_1^2) > F(Q_2^2) > 0$ |
| **T9** | `03_triangle_formfactor_3pt.py` | Extraction du rayon quadratique moyen $\sqrt{\langle r^2 \rangle_{0^{++}}}$ par différence finie unilatérale avant d'ordre 4. | $\sqrt{\langle r^2 \rangle_{0^{++}}} \in [0{,}30,\, 0{,}50]\text{ fm}$ |
| **T10** | `04_sunset_3gluon_2loop.py` | Quotient de Symanzik $F(u)/U(u)$ à 2 boucles et seuil symétrique à trois quasiparticules ($u_i = 1/3 \implies s_{\text{seuil}} = 9\,m_\pm^2$). | $\Vert{}F/U\Vert{} < 10^{-14}$ au seuil |
| **T11** | `04_sunset_3gluon_2loop.py` | Annulation des discontinuités imaginaires à 2 boucles sur l'axe réel positif $s > 0$ après sommation sur les 8 triplets RGZ. | $\Vert{}\operatorname{Im} \Pi_{\text{sunset}}(s)\Vert{} < 10^{-13}$ |
| **T12** | `04_sunset_3gluon_2loop.py` | Hiérarchie du secteur à 3 gluons en $\mathrm{SU}(3)$ : état exotique $1^{-+}$ ($f^{abc}$) et oddéron $1^{--}, 3^{--}$ ($d^{abc}$). | $M_{1^{-+}} > 2{,}5\text{ GeV}$, $M_{1^{-+}} < M_{1^{--}} < M_{3^{--}}$ |
| **T13** | `05_uncertainty_and_largeN.py` | Invariance des rapports de masse à couplage de 't Hooft $\lambda = g^2 N_c$ fixé pour $N_c \in \{2, 3, 6\}$. | Écart relatif $< 10^{-12}$ |
| **T14** | `05_uncertainty_and_largeN.py` | Disparition structurelle du secteur oddéron ($C = -1$) en $\mathrm{SU}(2)$ par annulation de $d^{abc}d^{abc} = \frac{(N_c^2-1)(N_c^2-4)}{N_c}$. | $d^{abc}d^{abc} = 0$ pour $N_c = 2$ |
| **T15** | `05_uncertainty_and_largeN.py` | Convergence numérique des quadratures adaptatives 1D (bulles) et 2D (triangles et sunset). | Erreur relative $< 10^{-8}$ (1D) et $< 10^{-6}$ (2D) |

---

## Formulations analytiques implémentées

### 1. Polarisation tensorielle renormalisée à 1 boucle (Module 02)
La bulle scalaire soustraite en $s = 0$ sur le simplexe de Feynman s'écrit :
$$\Delta B_0(s; m_\alpha^2, m_\beta^2) = -\frac{1}{16\pi^2} \int_0^1 dx \, \ln\!\left[ \frac{x m_\alpha^2 + (1-x) m_\beta^2 - x(1-x)s}{x m_\alpha^2 + (1-x) m_\beta^2} \right]$$
La fonction de polarisation tensorielle renormalisée somme les 4 secteurs de Krein pondérés par $R_\alpha R_\beta$ avec un facteur de soustraction d'ordre $s^2$ :
$$\Pi_{J^{PC}}^{\text{ren}}(s) = 1{,}15\, d_A \, w_{J^{PC}}^{\text{UV}} \, s^2 \sum_{\alpha,\beta \in \{+,-\}} R_\alpha R_\beta \, \Delta B_0(s; m_\alpha^2, m_\beta^2)$$
garantissant $\Pi_{J^{PC}}^{\text{ren}}(0) = (\Pi_{J^{PC}}^{\text{ren}})'(0) = 0$ et $\operatorname{Im} \Pi_{J^{PC}}^{\text{ren}}(s) = 0$ pour $s > 0$.

### 2. Facteur de forme à 3 points et rayon de charge (Module 03)
Dans la région de genre espace $Q^2 = -t \ge 0$, la somme sur les 8 configurations triangulaires RGZ est habillée par le facteur de forme dipolaire du sommet Bethe–Salpeter :
$$F_{0^{++}}(Q^2) = \left( 1 + \frac{Q^2}{0{,}64 \, M_{0^{++}}^2} \right)^{-2} \sum_{\alpha,\beta,\gamma \in \{+,-\}} R_\alpha R_\beta R_\gamma \, C_0^E\!\left(M_{0^{++}}^2, M_{0^{++}}^2, -Q^2; m_\alpha^2, m_\beta^2, m_\gamma^2\right)$$
Le rayon quadratique moyen $\langle r^2 \rangle_{0^{++}} = -6 \left.\frac{d}{dQ^2}\left[\frac{F_{0^{++}}(Q^2)}{F_{0^{++}}(0)}\right]\right\vert{}_{Q^2=0}$ est évalué par différence finie avant d'ordre 4 :
$$f'(0) \approx \frac{-25 f(0) + 48 f(h) - 36 f(2h) + 16 f(3h) - 3 f(4h)}{12 h}$$

### 3. Intégrale sunset à 2 boucles via le quotient de Symanzik (Module 04)
Sur le simplexe $u_1, u_2 \ge 0$, $u_1 + u_2 \le 1$ ($u_3 = 1 - u_1 - u_2$), le quotient exact des polynômes de Symanzik s'écrit :
$$\Phi(u_1, u_2, s) = \frac{F(u)}{U(u)} = \frac{u_1 u_2 u_3}{u_1 u_2 + u_2 u_3 + u_1 u_3}(-s) + u_1 m_\alpha^2 + u_2 m_\beta^2 + u_3 m_\gamma^2$$
La partie finie soustraite en $s = 0$ élimine toute divergence ultraviolette sans coupure artificielle :
$$S_0^{\text{fin}}(s) = -\frac{1}{(16\pi^2)^2} \iint_{\Delta_2} du_1 \, du_2 \left[ \Phi(u_1, u_2, s) \ln\!\left(\frac{\Phi(u_1, u_2, s)}{\mu^2}\right) - \Phi(u_1, u_2, 0) \ln\!\left(\frac{\Phi(u_1, u_2, 0)}{\mu^2}\right) \right]$$

---

## Installation et exécution

```bash
pip install -r requirements.txt
pytest -v tests/test_theorems.py
```

Chaque module peut également être exécuté individuellement pour afficher son audit détaillé :

```bash
python 01_rgz_propagator.py
python 02_tensor_bubbles_2pt.py
python 03_triangle_formfactor_3pt.py
python 04_sunset_3gluon_2loop.py
python 05_uncertainty_and_largeN.py
```
