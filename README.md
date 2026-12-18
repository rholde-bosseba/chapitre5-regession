# Prévision du chiffre d'affaires par régression linéaire

Travail réalisé dans le cadre du cours **Modélisation des données (application finance et santé)** à l'**ESMT**, Module 2, chapitre 5 : *Modélisation et prévision financière*.

L'objectif est de **prévoir le chiffre d'affaires du mois de mai** à partir de l'historique de janvier à avril, avec une **régression linéaire simple** en Python.

![Prévision du chiffre d'affaires](prevision_ca.png)

---

## Sommaire

- [Données](#données)
- [Méthode](#méthode)
- [Résultats](#résultats)
- [Contenu du dossier](#contenu-du-dossier)
- [Installation et exécution](#installation-et-exécution)
- [Limites et améliorations](#limites-et-améliorations)

---

## Données

| Mois | t | Chiffre d'affaires |
|---|---|---|
| Janvier | 1 | 15 000 |
| Février | 2 | 16 500 |
| Mars | 3 | 17 200 |
| Avril | 4 | 18 000 |

Le temps est codé par le numéro du mois (`t`), ce qui permet d'étudier la relation **Temps → Chiffre d'affaires**.

---

## Méthode

On cherche la droite :

$$\widehat{CA} = a \times t + b$$

par la **méthode des moindres carrés** :

$$a = \frac{\sum (t_i - \bar{t})(y_i - \bar{y})}{\sum (t_i - \bar{t})^2} \qquad b = \bar{y} - a\,\bar{t}$$

Le notebook suit sept étapes :

1. Chargement et visualisation des données
2. Présentation du modèle de régression linéaire
3. Calcul des coefficients **à la main**, avec le tableau des étapes
4. Même calcul avec **scikit-learn** et vérification que les résultats sont identiques
5. Évaluation : R², MAE, RMSE et analyse des résidus
6. Prévision pour mai et graphique
7. Limites du modèle et pistes d'amélioration

---

## Résultats

| Élément | Valeur | Interprétation |
|---|---|---|
| Modèle | **CA = 970 × t + 14 250** | Le CA augmente en moyenne de 970 par mois |
| R² | 0,97 | Le temps explique environ 97 % des variations du CA |
| MAE | 175 | La droite se trompe en moyenne de 175 |
| RMSE | 202 | Erreur moyenne qui pénalise davantage les grands écarts |
| **Prévision pour mai (t = 5)** | **19 100** | Si la tendance se maintient |

---

## Contenu du dossier

| Fichier | Description |
|---|---|
| `regression_ca.ipynb` | Notebook documenté et déjà exécuté (explications, code, tableaux, graphiques) |
| `regression_ca.py` | Version script du même calcul, à lancer en ligne de commande |
| `prevision_ca.png` | Graphique : points observés, droite de régression et prévision de mai |
| `README.md` | Ce fichier |

---

## Installation et exécution

**Prérequis** : Python 3.9 ou plus récent.

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

**Ouvrir le notebook**

```bash
jupyter notebook regression_ca.ipynb
```

Le notebook peut aussi être ouvert dans **VS Code** ou **Google Colab**. GitHub l'affiche directement avec ses résultats.

**Lancer le script**

```bash
python regression_ca.py
```

Le script affiche les coefficients, les indicateurs et la prévision, puis enregistre le graphique `prevision_ca.png`.

---

## Limites et améliorations

**Limites**

- Seulement 4 observations : le modèle est fragile.
- Le modèle suppose une croissance constante, ce qui est rarement vrai sur le long terme.
- La saisonnalité n'est pas prise en compte.
- Le temps est la seule variable explicative.
- Le modèle est évalué sur les données qui ont servi à l'entraîner.

**Améliorations possibles**

- Utiliser un historique plus long (2 à 3 ans de données mensuelles).
- Passer à une **régression linéaire multiple** avec d'autres variables : nombre de clients, dépenses publicitaires, saison, taux d'intérêt.
- Séparer les données en jeu d'apprentissage et jeu de test.
- Tester des modèles de séries temporelles (lissage exponentiel, ARIMA).
- Donner un intervalle de prévision plutôt qu'une valeur unique.

---

## Technologies

- **Python** : pandas, NumPy, scikit-learn, Matplotlib
- **Jupyter Notebook**

## Auteur

*Ton nom* – ESMT, 2026

> Les données sont fictives et proviennent de l'exemple du cours.
