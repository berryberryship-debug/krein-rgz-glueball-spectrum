import json
import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RGZParams:
    """Paramètres du propagateur RGZ en espace euclidien."""
    a: float
    b: float
    Z: float = 1.0
    m1_sq: Optional[float] = None  # Correspond à M_1^2 (en GeV^2)

    def validate(self) -> None:
        if self.b <= 0.0:
            raise ValueError("Le paramètre b doit être strictement positif (b > 0).")
        if self.Z <= 0.0:
            raise ValueError("Le facteur de renormalisation Z doit être strictement positif.")

    def poles_and_residues(self) -> dict[str, complex]:
        """Retourne m_+^2, m_-^2 ainsi que R_+ et R_- si M_1^2 est fourni."""
        self.validate()
        m_plus_sq = complex(self.a, self.b)
        m_minus_sq = complex(self.a, -self.b)

        out: dict[str, complex] = {
            "m_plus_sq": m_plus_sq,
            "m_minus_sq": m_minus_sq,
        }

        if self.m1_sq is not None:
            r_plus = self.Z * complex(0.5, (self.m1_sq - self.a) / (2.0 * self.b))
            out["R_plus"] = r_plus
            out["R_minus"] = r_plus.conjugate()

        return out

    def propagator_euclidean(self, k_sq: float) -> float:
        """Évalue D_RGZ(k^2) directement si M_1^2 est défini."""
        self.validate()
        if self.m1_sq is None:
            raise ValueError("M_1^2 (m1_sq) est requis pour évaluer D_RGZ(k^2).")
        denom = (k_sq + self.a) ** 2 + self.b ** 2
        return self.Z * (k_sq + self.m1_sq) / denom

    def partial_fractions_sum(self, k_sq: float) -> complex:
        """Évalue R_+/(k^2 + m_+^2) + R_-/(k^2 + m_-^2) si M_1^2 est défini."""
        poles = self.poles_and_residues()
        if "R_plus" not in poles:
            raise ValueError("M_1^2 (m1_sq) est requis pour évaluer la somme en fractions partielles.")
        term_plus = poles["R_plus"] / (k_sq + poles["m_plus_sq"])
        term_minus = poles["R_minus"] / (k_sq + poles["m_minus_sq"])
        return term_plus + term_minus

    def re_r_plus_m_plus_sq_squared(self) -> Optional[float]:
        """Calcule Re[R_+ * (m_+^2)^2] = (Z / 2) * (3a^2 - b^2 - 2a M_1^2)."""
        if self.m1_sq is None:
            return None
        self.validate()
        return 0.5 * self.Z * (3.0 * self.a ** 2 - self.b ** 2 - 2.0 * self.a * self.m1_sq)

    def delta_quad(self) -> Optional[float]:
        """Écart relatif |3a^2 - b^2 - 2a M_1^2| / (a^2 + b^2)."""
        if self.m1_sq is None:
            return None
        self.validate()
        num = abs(3.0 * self.a ** 2 - self.b ** 2 - 2.0 * self.a * self.m1_sq)
        den = self.a ** 2 + self.b ** 2
        return num / den


def verifier_identite_fractions_partielles(params: RGZParams, k_sq_values: list[float]) -> float:
    """Retourne l'erreur absolue maximale entre D_RGZ(k^2) et ses fractions partielles."""
    max_err = 0.0
    for k_sq in k_sq_values:
        d_direct = params.propagator_euclidean(k_sq)
        d_pf = params.partial_fractions_sum(k_sq)
        err = abs(complex(d_direct, 0.0) - d_pf)
        if err > max_err:
            max_err = err
    return max_err


def run_check(datasets: dict[str, RGZParams]) -> dict[str, dict]:
    """Exécute la vérification algébrique sur chaque jeu de paramètres."""
    k_grid = [0.0, 0.05, 0.25, 1.0, 4.0, 25.0]
    rapport: dict[str, dict] = {}

    for nom, p in datasets.items():
        poles = p.poles_and_residues()
        entry: dict = {
            "a": p.a,
            "b": p.b,
            "Z": p.Z,
            "m1_sq": p.m1_sq,
            "m_plus_sq": [poles["m_plus_sq"].real, poles["m_plus_sq"].imag],
        }

        if p.m1_sq is not None:
            entry["max_pf_error"] = verifier_identite_fractions_partielles(p, k_grid)
            entry["re_R_plus_m_plus_sq2"] = p.re_r_plus_m_plus_sq_squared()
            entry["delta_quad"] = p.delta_quad()
        else:
            entry["statut_m1_sq"] = "non fourni (à renseigner depuis les données/config)"

        rapport[nom] = entry

    return rapport


if __name__ == "__main__":
    # Exemple : laisse m1_sq=None tant que tu n'as pas mis la valeur exacte de ton fichier
    jeux_test = {
        "exemple_incomplet": RGZParams(a=0.352, b=0.513, Z=1.0, m1_sq=None),
        "exemple_analytique_b2_eq_a_3a_2m1": RGZParams(
            a=0.5,
            b=math.sqrt(0.5 * (3.0 * 0.5 - 2.0 * 0.25)),
            Z=1.0,
            m1_sq=0.25,
        ),
    }
    print(json.dumps(run_check(jeux_test), indent=2, ensure_ascii=False))
