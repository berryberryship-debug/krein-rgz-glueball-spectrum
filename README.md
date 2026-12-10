# krein-rgz-glueball-spectrum

**Restauration de la positivité spectrale, spectre des glueballs $\mathrm{SU}(3)$ et analyticité des facteurs de forme en $D = 4$ dans l'espace de Krein.**

Ce dépôt contient les dérivations formelles et le banc d'essai numérique reproductible associés à l'étude de la transmutation des degrés de liberté confinants (gluons de Gribov–Zwanziger à pôles complexes conjugués) en états physiques composites invariants de jauge en théorie de Yang–Mills pure $D = 4$.

---

## 1. Problème physique et mécanisme étudié

En jauge de Landau, la restriction de l'intégrale fonctionnelle à la région de Gribov et la condensation de dimension 2 ($\langle A_\mu^a A_\mu^a \rangle$) conduisent au propagateur raffiné de Gribov–Zwanziger (RGZ) :

$$D_{\mu\nu}^{ab}(k) = \delta^{ab} \left(\delta_{\mu\nu} - \frac{k_\mu k_\nu}{k^2}\right) D_{\text{RGZ}}(k^2), \qquad D_{\text{RGZ}}(k^2) = Z \, \frac{k^2 + M_1^2}{(k^2 + a)^2 + b^2}$$

Ce propagateur possède deux pôles complexes conjugués $m_\pm^2 = a \pm ib$ associés à des résidus complexes conjugués $R_\pm = \frac{1}{2} \pm i\frac{M_1^2 - a}{2b}$. L'état élémentaire à un gluon viole la positivité de réflexion d'Osterwalder–Schrader et évolue dans un espace de Krein $\mathcal{K} = \mathcal{K}_+ \oplus \mathcal{K}_-$ à métrique indéfinie.

Ce projet établit explicitement en $D = 4$ comment la projection sur des opérateurs singulets de couleur restaure l'unitarité spectrale :
1. **Fonctions à 2 points (1 boucle) :** Annulation exacte des coupures imaginaires des quatre secteurs $(++), (--), (+-), (-+)$ sur tout l'axe réel positif $s > 0$ ($\operatorname{Im}\Pi(s) \equiv 0$) après soustraction $\overline{\mathrm{MS}}$.
2. **Resommation de Bethe–Salpeter :** Émergence de pôles réels simples de résidu strictement positif ($Z_G > 0$) reproduisant la hiérarchie $M_{0^{++}} < M_{2^{++}} < M_{0^{-+}}$, l'interdiction à 2 gluons du canal exotique $1^{-+}$ (théorème de Landau–Yang) et le secteur de l'oddéron ($1^{--}, 3^{--}$) à 3 gluons via $d^{abc}$.
3. **Fonctions à 3 points (facteur de forme $F_{0^{++}}(Q^2)$) :** Exclusion algébrique des coupures anomales de Landau sur l'axe réel via le déterminant de Cayley–Menger $\det(Y) = 0$ pour les 8 branches triangulaires dès que $M_G > 2^{1/4}\gamma$, garantissant l'analyticité dans la région de genre espace ($Q^2 \ge 0$).
4. **Diagrammes *sunset* à 2 boucles (3 gluons) :** Annulation des discontinuités complexes sur les 8 triplets de pôles $(\eta_1, \eta_2, \eta_3) \in \{+, -\}^3$.

---

## 2. Architecture du dépôt

```text
krein-rgz-glueball-spectrum/
├── README.md                     # Documentation générale et cadre épistémique
├── config_lattice_su3.json       # Paramètres RGZ sur réseau SU(3) (Dudal, Oliveira, Cucchieri)
├── 01_rgz_propagator.py          # Décomposition spectrale RGZ, résidus complexes et réalité élémentaire
├── 02_tensor_bubbles_2pt.py      # Bulles tensorielles exactes (0++, 2++, 0-+) et résidus Z_G > 0
├── 03_triangle_formfactor_3pt.py # Intégrale triangulaire C_0, facteur de forme F_0++(Q²) et rayon RMS
├── 04_sunset_3gluon_2loop.py     # Audit d'analyticité à 2 boucles (secteur à 3 gluons : 1-+, 1--, 3--)
└── 05_uncertainty_and_largeN.py  # Noyaux analytiques K_JPC, sensibilité Monte Carlo et limite SU(N)
