"""
MODULE 2 – Modélisation des données en finance
Chapitre 5 – Prévision financière par régression linéaire

Objectif : prédire le chiffre d'affaires du mois suivant (mai)
à partir de l'historique janvier → avril.

Relation étudiée :  Temps (t)  →  Chiffre d'affaires (CA)
Modèle            :  CA = a × t + b

Prérequis : pip install numpy pandas scikit-learn matplotlib
Exécution : python regression_ca.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# ---------------------------------------------------------------
# 1. Données historiques
# ---------------------------------------------------------------
donnees = pd.DataFrame({
    "mois": ["Janvier", "Février", "Mars", "Avril"],
    "t":    [1, 2, 3, 4],                       # le temps codé en numéro de mois
    "ca":   [15000, 16500, 17200, 18000],       # chiffre d'affaires
})
print("Données historiques :")
print(donnees.to_string(index=False), "\n")

# ---------------------------------------------------------------
# 2. Calcul "à la main" (méthode des moindres carrés)
#    a = Σ(t - t̄)(y - ȳ) / Σ(t - t̄)²      b = ȳ - a × t̄
# ---------------------------------------------------------------
t = donnees["t"].to_numpy()
y = donnees["ca"].to_numpy()
t_moy, y_moy = t.mean(), y.mean()
a_main = ((t - t_moy) * (y - y_moy)).sum() / ((t - t_moy) ** 2).sum()
b_main = y_moy - a_main * t_moy
print(f"Calcul manuel   : CA = {a_main:.2f} × t + {b_main:.2f}")

# ---------------------------------------------------------------
# 3. Même calcul avec scikit-learn (Machine Learning)
# ---------------------------------------------------------------
X = donnees[["t"]]          # variable explicative (2D pour sklearn)
modele = LinearRegression()
modele.fit(X, y)
a, b = modele.coef_[0], modele.intercept_
print(f"scikit-learn    : CA = {a:.2f} × t + {b:.2f}\n")

# ---------------------------------------------------------------
# 4. Qualité de l'ajustement
# ---------------------------------------------------------------
y_pred = modele.predict(X)
print(f"R²  (part de la variation expliquée) : {r2_score(y, y_pred):.4f}")
print(f"MAE (erreur absolue moyenne)          : {mean_absolute_error(y, y_pred):.2f}\n")

# ---------------------------------------------------------------
# 5. Prévision du mois suivant (mai, t = 5)
# ---------------------------------------------------------------
t_mai = pd.DataFrame({"t": [5]})
prevision_mai = modele.predict(t_mai)[0]
print(f"Prévision du CA pour mai (t = 5) : {prevision_mai:,.0f}".replace(",", " "))
print(f"Interprétation : le CA augmente en moyenne de {a:,.0f} par mois.".replace(",", " "))

# ---------------------------------------------------------------
# 6. Graphique
# ---------------------------------------------------------------
t_ligne = np.linspace(1, 5, 50).reshape(-1, 1)
plt.figure(figsize=(8, 5))
plt.scatter(t, y, color="#1f77b4", s=70, zorder=3, label="CA observé")
plt.plot(t_ligne, modele.predict(pd.DataFrame(t_ligne, columns=["t"])),
         color="#555555", linestyle="--", label=f"Droite : CA = {a:.0f}·t + {b:.0f}")
plt.scatter([5], [prevision_mai], color="#d62728", s=90, marker="D", zorder=3,
            label=f"Prévision mai : {prevision_mai:,.0f}".replace(",", " "))
plt.xticks([1, 2, 3, 4, 5], ["Janvier", "Février", "Mars", "Avril", "Mai"])
plt.ylabel("Chiffre d'affaires")
plt.title("Prévision du chiffre d'affaires par régression linéaire")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("prevision_ca.png", dpi=150)
print("\nGraphique enregistré : prevision_ca.png")
