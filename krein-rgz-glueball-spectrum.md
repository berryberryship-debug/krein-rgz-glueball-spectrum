krein-rgz-glueball-spectrum/
├── README.md
├── LICENSE
├── requirements.txt
├── config_lattice_su3.json
├── 01_rgz_propagator.py
├── 02_tensor_bubbles_2pt.py
├── 03_triangle_formfactor_3pt.py
├── 04_sunset_3gluon_2loop.py
├── 05_uncertainty_and_largeN.py
├── make_figures.py
└── tests/
    └── test_theorems.py


\documentclass[aps,prd,onecolumn,nofootinbib,amsmath,amssymb]{revtex4-2}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{bm}

\begin{document}

\title{Restauration de la positivité spectrale, spectre des glueballs $\mathrm{SU}(3)$ et analyticité des facteurs de forme en $D=4$ dans l'espace de Krein}

\author{Xioranne Lessard}
\affiliation{Axiômes BaseLabs, Sherbrooke (Québec), Canada}

\begin{abstract}
En théorie de jauge de Yang--Mills quantifiée en jauge de Landau dans le cadre de Gribov--Zwanziger raffiné (RGZ), le propagateur élémentaire du gluon présente des pôles complexes conjugués $k_E^2 = -a \pm ib$ qui violent la positivité de réflexion d'Osterwalder--Schrader et inscrivent les degrés de liberté gluoniques dans un espace de Krein $\mathcal{K} = \mathcal{K}_+ \oplus \mathcal{K}_-$ à métrique indéfinie. Nous établissons formellement et vérifions numériquement en $D=4$ dimensions comment la projection sur des opérateurs singulets de couleur restaure l'unitarité spectrale pour les états composites de glueballs. Nous montrons d'abord que la fonction spectrale de Källén--Lehmann du gluon élémentaire est identiquement nulle sur l'axe réel ($\rho(\mu^2) \equiv 0$, théorème T2), traduisant l'absence d'état asymptotique de gluon libre, tandis que l'opérateur de propagation est $J$-auto-adjoint dans un espace de Pontryagin de type $\Pi_1$ (théorème T3). Dans les fonctions à deux points à une boucle et à deux boucles (*sunset*), la renormalisation soustractive $\overline{\mathrm{MS}}$ et la recombinaison cohérente des secteurs de Krein annulent exactement les coupures imaginaires non physiques sur l'axe réel positif $s > 0$ (théorèmes T4 et T11). La resommation de Bethe--Salpeter avec des noyaux dérivés de l'échelle d'écrantage RGZ produit des pôles physiques à résidu strictement positif ($Z_G > 0$, théorème T5), reproduit la hiérarchie $M_{0^{++}} < M_{2^{++}} < M_{0^{-+}}$ en accord avec les simulations sur réseau $\mathrm{SU}(3)$ et respecte les règles de sélection du théorème de Landau--Yang ($1^{-+}$ interdit à deux gluons) ainsi que l'oddéron à trois gluons via $d^{abc}$ (qui disparaît identiquement en $\mathrm{SU}(2)$, théorème T14). Enfin, l'analyse du déterminant de Cayley--Menger sur les huit branches triangulaires démontre l'absence de coupures anomales de Landau sur l'axe réel dès que la masse physique dépasse le seuil sous-critique $M_G > [2(a^2+b^2)]^{1/4}$ (théorème T7), assurant l'analyticité du facteur de forme $F_{0^{++}}(Q^2)$ dans la région de genre espace ($Q^2 \ge 0$) et un rayon quadratique moyen $\sqrt{\langle r^2 \rangle_{0^{++}}}$ cohérent avec l'échelle du réseau $\mathrm{SU}(3)$.
\end{abstract}

\maketitle

\section{Introduction}

La compréhension du \emph{mass gap} et du confinement des couleurs en théorie de Yang--Mills pure $\mathrm{SU}(N)$ en quatre dimensions euclidiennes repose sur la dynamique non perturbative de l'infrarouge. En jauge de Landau, la restriction de l'intégrale fonctionnelle à la première région de Gribov afin d'éliminer les copies de jauge infinitésimales, complétée par la prise en compte des condensats de dimension deux ($\langle A_\mu^a A_\mu^a \rangle$) dans le formalisme raffiné de Gribov--Zwanziger (RGZ), modifie profondément la propagation du gluon à basse impulsion :
\begin{equation}
D_{\mu\nu}^{ab}(k) = \delta^{ab}\left(\delta_{\mu\nu} - \frac{k_\mu k_\nu}{k^2}\right) D_{\mathrm{RGZ}}(k^2), \qquad
D_{\mathrm{RGZ}}(k^2) = Z\,\frac{k^2 + M_1^2}{(k^2 + a)^2 + b^2}.
\end{equation}
Lorsque $b > 0$, ce propagateur possède deux pôles complexes conjugués $m_\pm^2 = a \pm ib$ associés à des résidus complexes conjugués $R_\pm = Z\bigl[\tfrac{1}{2} \pm i\tfrac{M_1^2 - a}{2b}\bigr]$. L'existence de pôles complexes conjugués contredit la représentation spectrale positive de Källén--Lehmann et marque une violation de la positivité de réflexion d'Osterwalder--Schrader : le gluon élémentaire n'appartient pas à un espace de Hilbert à métrique définie positive, mais à un espace de Krein $\mathcal{K} = \mathcal{K}_+ \oplus \mathcal{K}_-$ muni d'une métrique indéfinie.

Cette situation soulève une question centrale de cohérence physique : comment des degrés de liberté élémentaires non physiques, confinés dans un espace de Krein, peuvent-ils engendrer un spectre de hadrons et de glueballs observables muni d'une interprétation probabiliste standard (norme positive, seuils unitaires réels et facteurs de forme analytiques dans le domaine de genre espace) ?

Dans cet article, nous construisons une chaîne démonstrative complète en $D=4$ dimensions, appuyée sur un banc d'essai numérique reproductible (`krein-rgz-glueball-spectrum`) calibré sur les ajustements RGZ du réseau $\mathrm{SU}(3)$. Nous articulons l'étude autour de quatre axes :
\begin{enumerate}
    \item \textbf{Structure spectrale dans l'espace de Krein (T1--T3) :} Nous montrons que $D_{\mathrm{RGZ}}(k^2)$ est strictement réel pour $k^2 \in \mathbb{R}$, que sa fonction spectrale de Källén--Lehmann est identiquement nulle ($\rho(\mu^2) \equiv 0$ sur $\mathbb{R}$, traduisant l'absence de continuum ou d'état asymptotique de gluon), et que l'opérateur de propagation associé est $J$-auto-adjoint dans un espace de Pontryagin $\Pi_1$.
    \item \textbf{Restauration de la positivité et spectre des glueballs (T4--T6, T10--T12) :} En projetant les fonctions de corrélation à deux points sur des opérateurs singulets de couleur ($\operatorname{Tr} F^2$, tenseur d'énergie-impulsion $T_{\mu\nu}$, densité topologique $\operatorname{Tr} F\tilde{F}$, et opérateurs à trois gluons via $f^{abc}$ et $d^{abc}$), la recombinaison des secteurs de Krein annule les parties imaginaires non physiques sur $s > 0$. La resommation de Bethe--Salpeter produit alors des pôles réels à résidu positif ($Z_G > 0$), reproduit l'ordre des masses $M_{0^{++}} < M_{2^{++}} < M_{0^{-+}}$ ainsi que les états exotiques et d'oddéron ($1^{-+}, 1^{--}, 3^{--}$), tout en respectant l'annulation à une boucle imposée par le théorème de Landau--Yang.
    \item \textbf{Analyticité des fonctions à trois points et rayon du glueball (T7--T9) :} Pour le facteur de forme $F_{0^{++}}(Q^2)$, l'analyse des huit branches triangulaires via le déterminant de Cayley--Menger établit qu'aucune coupure anomale réelle n'apparaît sur l'axe réel dès que $M_G > [2(a^2+b^2)]^{1/4}$, garantissant un profil régulier pour $Q^2 \ge 0$ et un rayon quadratique moyen positif.
    \item \textbf{Limite $\mathrm{SU}(N)$ et contrôle numérique (T13--T15) :} Nous étudions la dépendance en $N_c$ à couplage de 't Hooft fixé — incluant l'annulation exacte de l'oddéron en $\mathrm{SU}(2)$ où $d^{abc}d^{abc} = 0$ — ainsi que la stabilité des quadratures unidimensionnelles et bidimensionnelles et la propagation des incertitudes réseau par tirages Monte Carlo.
\end{enumerate}

\end{document}
