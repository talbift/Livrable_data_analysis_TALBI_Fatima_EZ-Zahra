# %% [markdown]
# # PROJET : Analyse de données · régression linéaire, ANOVA, khi-2
# Nom, prénom : Talbi Fatima Ez-zahra     Groupe : Licence d'exellence en intelligence artificielle / GRP2
# Bibliothèques : pandas, numpy, scipy, matplotlib, seaborn (statsmodels autorisé en option).
#
# Démarche suivie (celle du cours) :
#   nettoyage -> description -> visualisation -> hypothèses H0/H1 -> vérification des conditions
#   -> formule + calcul "à la main" -> comparaison avec la fonction scipy -> décision (α = 0,05)
#   -> interprétation (ce que le résultat dit, et ce qu'il ne dit pas).
# Les figures sont enregistrées dans le dossier figures/ (pour le rapport).

# %%
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
ALPHA = 0.05
os.makedirs("figures", exist_ok=True)


def montrer(nom):
    """Enregistre la figure courante dans figures/ puis l'affiche."""
    plt.tight_layout()
    plt.savefig(f"figures/{nom}.png", dpi=150)
    plt.show()
    plt.close()


def decision(p_value, alpha=ALPHA):
    """Règle de décision du cours : p <= α -> on rejette H0."""
    if p_value <= alpha:
        return f"p = {p_value:.4g} <= {alpha} -> on REJETTE H0"
    return f"p = {p_value:.4g} > {alpha} -> on NE REJETTE PAS H0"


def titre(texte):
    print("\n" + "=" * 80 + f"\n{texte}\n" + "=" * 80)


# %% PARTIE 0 : chargement et nettoyage (2 pts)
df = pd.read_csv("donnees_projet.csv")
df_brut = df.copy()  # on garde une copie du fichier d'origine (bonne pratique du TP COVID)

# ---------------------------------------------------------------------------
# TODO 0.1 : dimensions, types, valeurs manquantes par variable
# ---------------------------------------------------------------------------
titre("0.1 Structure du fichier")
print("Dimensions :", df.shape, "(lignes, colonnes)")
print("\nTypes :\n", df.dtypes)

manquants = pd.DataFrame({
    "nb_NaN": df.isna().sum(),
    "pct_NaN": (df.isna().mean() * 100).round(2),
})
print("\nValeurs manquantes par variable :\n", manquants)

# Carte des valeurs manquantes (comme dans le TP : sns.heatmap(df.isna()))
plt.figure(figsize=(9, 4))
sns.heatmap(df.isna(), cbar=False, cmap="Greys")
plt.title("Carte des valeurs manquantes (trait = NaN)")
plt.xlabel("Variable"); plt.ylabel("Ligne (étudiant)")
montrer("00_carte_nan")

# Contrôles de cohérence complémentaires
print("\nDoublons (lignes entières) :", df.duplicated().sum(), "| doublons d'id :", df["id"].duplicated().sum())
for col in ["filiere", "sexe", "logement", "assiduite", "reussite"]:
    print(f"Modalités de {col} :", sorted(df[col].unique()))
print("Notes hors [0 ; 20] :", ((df["note_stat"] < 0) | (df["note_stat"] > 20)).sum(),
      "| moyennes bac hors [0 ; 20] :", ((df["moyenne_bac"] < 0) | (df["moyenne_bac"] > 20)).sum())
incoherences = ((df["note_stat"] >= 10) != (df["reussite"] == "Admis")).sum()
print("Incohérences entre note_stat et reussite (Admis si note >= 10) :", incoherences)

# Interprétation 0.1 :
# 300 étudiants, 10 variables : 5 qualitatives (filiere, sexe, logement, assiduite, reussite),
# 4 quantitatives + l'identifiant. Seules 2 variables ont des NaN : heures_etude (6, soit 2 %)
# et heures_sommeil (4, soit 1,3 %). La carte montre des NaN isolés, sans motif particulier.
# Pas de doublon, pas de faute de frappe dans les modalités, notes et moyennes dans [0;20],
# et la variable reussite est cohérente avec la règle "Admis si note >= 10".

# ---------------------------------------------------------------------------
# TODO 0.2 : repérer une valeur aberrante dans heures_etude (describe, boxplot)
# ---------------------------------------------------------------------------
titre("0.2 Valeur aberrante dans heures_etude")
print(df["heures_etude"].describe())

Q1, Q3 = df["heures_etude"].quantile([0.25, 0.75])
IQR = Q3 - Q1
borne_inf, borne_sup = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
print(f"\nQ1 = {Q1:.2f} | Q3 = {Q3:.2f} | IQR = {IQR:.2f}")
print(f"Moustaches du boxplot (règle 1,5 x IQR) : [{borne_inf:.2f} ; {borne_sup:.2f}]")
hors_moustaches = df[(df["heures_etude"] < borne_inf) | (df["heures_etude"] > borne_sup)]
print("\nObservations au-delà des moustaches :\n",
      hors_moustaches[["id", "filiere", "heures_etude", "heures_sommeil", "note_stat"]])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
sns.boxplot(x=df["heures_etude"], ax=axes[0], color="lightsteelblue")
axes[0].set_title("Avant nettoyage")
axes[0].set_xlabel("Heures d'étude par semaine (h)")
sns.boxplot(x=df.loc[df["heures_etude"] <= 60, "heures_etude"], ax=axes[1], color="lightsteelblue")
axes[1].set_title("Sans la valeur 95 h")
axes[1].set_xlabel("Heures d'étude par semaine (h)")
montrer("01_boxplot_heures_etude")

# Effet de cette seule valeur sur la corrélation (le cours : "r n'est pas robuste aux valeurs extrêmes")
tmp = df.dropna(subset=["heures_etude"])
r_avec = stats.pearsonr(tmp["heures_etude"], tmp["note_stat"])[0]
tmp = tmp[tmp["heures_etude"] != 95]
r_sans = stats.pearsonr(tmp["heures_etude"], tmp["note_stat"])[0]
print(f"\nr(heures_etude, note_stat) AVEC 95 h : {r_avec:.3f} | SANS 95 h : {r_sans:.3f}")

# Décision : l'étudiant id = 18 déclare 95 h d'étude par semaine, soit 13,6 h par jour, 7 jours sur 7,
# en plus des cours, avec 5,2 h de sommeil. C'est matériellement impossible : il s'agit très
# probablement d'une erreur de saisie (virgule oubliée, 9,5 h ?). On ne peut pas en être sûr, donc on
# n'invente pas de valeur : on la remplace par NaN, ce qui exclut cet étudiant des analyses utilisant
# heures_etude. Cette seule valeur fait chuter r de 0,68 à 0,40 : la garder fausserait toute la Partie 2.
# Les 5 autres points au-delà de la moustache (18 à 25 h) sont élevés mais réalistes et cohérents
# (ce sont des étudiants avec de très bonnes notes) : ce sont des valeurs extrêmes, pas des erreurs.
# On les CONSERVE : les supprimer reviendrait à retirer de l'information vraie.
# Vérification de l'hypothèse "erreur de virgule" : si la vraie valeur était 9,5 h, où tomberait ce point ?
reg_tmp = stats.linregress(tmp["heures_etude"], tmp["note_stat"])
pred_95 = reg_tmp.slope * 9.5 + reg_tmp.intercept
note_18 = df.loc[df["id"] == 18, "note_stat"].iloc[0]
print(f"Si id 18 avait étudié 9,5 h : note prédite = {pred_95:.2f}, note réelle = {note_18:.2f}, "
      f"résidu = {note_18 - pred_95:+.2f} (écart-type des résidus ≈ 2,1)")
# -> le point tomberait presque exactement sur la droite : l'hypothèse de la virgule oubliée est très crédible.
#    On ne l'impute pas pour autant (ce serait une supposition), mais cela confirme qu'il s'agit d'une erreur.
df.loc[df["heures_etude"] > 60, "heures_etude"] = np.nan

# ---------------------------------------------------------------------------
# TODO 0.3 : construire le tableau d'analyse "d" sans valeurs manquantes sur les variables utilisées
# ---------------------------------------------------------------------------
titre("0.3 Tableau d'analyse d")
variables_utilisees = ["filiere", "sexe", "logement", "assiduite",
                       "moyenne_bac", "heures_etude", "note_stat"]
d = df.dropna(subset=variables_utilisees).copy()
print(f"Lignes : {len(df)} au départ -> {len(d)} dans d ({len(df) - len(d)} retirées)")
print("NaN restants dans les variables utilisées :", d[variables_utilisees].isna().sum().sum())
print("NaN restants dans heures_sommeil (non utilisée, donc non filtrée) :", d["heures_sommeil"].isna().sum())
s_ok = df.dropna(subset=["heures_sommeil", "note_stat"])
r_som, p_som = stats.pearsonr(s_ok["heures_sommeil"], s_ok["note_stat"])
print(f"Contrôle : r(heures_sommeil, note_stat) = {r_som:.3f} (p = {p_som:.2f}) -> aucun lien, la variable peut être écartée")
# reussite est calculée à partir de note_stat (Admis si note >= 10) : l'utiliser pour "expliquer" la note serait
# une tautologie. Elle sert seulement de contrôle de cohérence (0.1).

# Interprétation 0.3 :
# On retire 7 étudiants (6 NaN + la valeur aberrante devenue NaN), soit 2,3 % de l'échantillon :
# la perte est faible et le hasard des NaN ne crée pas de biais visible. On ne filtre PAS sur
# heures_sommeil, qui n'est utilisée dans aucune analyse : cela évite de perdre 4 étudiants pour rien.
# Le même tableau d (n = 293) est utilisé pour toutes les parties, pour que les résultats soient comparables.
# Pas d'imputation par la moyenne : avec 2 % de NaN, elle n'apporterait rien et réduirait artificiellement la variance.


# %% PARTIE 1 : analyse descriptive (2 pts)
# ---------------------------------------------------------------------------
# TODO 1.1 : moyenne, écart-type, min, max de moyenne_bac, heures_etude, note_stat
# ---------------------------------------------------------------------------
titre("1.1 Indicateurs des variables quantitatives")
quanti = ["moyenne_bac", "heures_etude", "note_stat"]
resume = d[quanti].agg(["mean", "std", "min", "median", "max"]).T
resume["etendue"] = resume["max"] - resume["min"]
resume["CV_%"] = resume["std"] / resume["mean"] * 100
print(resume.round(2))

# Interprétation 1.1 :
# - moyenne_bac : environ 12,9/20, écart-type 1,3 : groupe assez homogène à l'entrée (CV ≈ 10 %).
# - heures_etude : 8,95 h/semaine en moyenne (écart-type 3,55), de 2,5 à 24,9 h : forte variabilité
#   (CV ≈ 40 %) ; la moyenne dépasse la médiane (8,5), la distribution est étirée vers la droite.
# - note_stat : 11,08/20 en moyenne (médiane 11,03), écart-type 2,86 : la note varie beaucoup plus
#   que le bac (CV ≈ 26 %). C'est cette variabilité que les parties 2 et 3 cherchent à expliquer.

# ---------------------------------------------------------------------------
# TODO 1.2 : moyenne de note_stat par filière ; effectifs de chaque modalité qualitative
# ---------------------------------------------------------------------------
titre("1.2 Note moyenne par filière et effectifs")
print(d.groupby("filiere")["note_stat"].agg(["count", "mean", "std", "median"]).round(2))

for col in ["filiere", "sexe", "logement", "assiduite", "reussite"]:
    tab = pd.DataFrame({"effectif": d[col].value_counts(),
                        "pourcentage": (d[col].value_counts(normalize=True) * 100).round(1)})
    print(f"\n{col} :\n{tab}")

# Interprétation 1.2 :
# L'Informatique a la note moyenne la plus élevée (12,75), devant la Biologie (10,95) et la Chimie
# (9,90, sous la moyenne de passage). Les écarts-types sont proches (2,47 à 2,81) : la dispersion est
# comparable entre filières. Tous les effectifs sont suffisants (au moins 66 par modalité) ; la Chimie
# est la plus représentée (39 %). Le taux de réussite global est de 63,8 %. La Partie 3 dira si l'écart entre filières est significatif.

# ---------------------------------------------------------------------------
# TODO 1.3 : 2 graphiques commentés (histogramme et boxplot par exemple)
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 4.5))
sns.histplot(d["note_stat"], bins=18, kde=True, color="steelblue")
plt.axvline(d["note_stat"].mean(), color="black", ls="--", label=f"moyenne = {d['note_stat'].mean():.2f}")
plt.axvline(10, color="firebrick", ls=":", label="seuil de réussite (10)")
plt.title("Distribution de la note de statistique (n = %d)" % len(d))
plt.xlabel("Note en statistique (/20)"); plt.ylabel("Nombre d'étudiants")
plt.legend()
montrer("02_hist_note_stat")
# Commentaire : distribution unimodale, à peu près symétrique et en cloche autour de 11 ;
# pas de valeur impossible. 36 % des étudiants sont sous le seuil de 10 (ajournés).

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
unites = {"moyenne_bac": "Moyenne au bac (/20)",
          "heures_etude": "Heures d'étude / semaine (h)",
          "note_stat": "Note en statistique (/20)"}
for ax, var in zip(axes, quanti):
    sns.boxplot(y=d[var], ax=ax, color="lightsteelblue")
    ax.set_title(var); ax.set_ylabel(unites[var])
plt.suptitle("Boîtes à moustaches des variables quantitatives (après nettoyage)")
montrer("03_boxplots_quanti")
# Commentaire : moyenne_bac et note_stat ont des boîtes symétriques. heures_etude a une boîte
# resserrée (IQR ≈ 4,6 h : la moitié centrale étudie entre 6 et 11 h) mais une longue moustache
# haute avec quelques gros travailleurs (18 à 25 h) : distribution asymétrique à droite.


# %% PARTIE 2 : régression linéaire simple, note_stat ~ heures_etude (6 pts)
x = d["heures_etude"].to_numpy()
y = d["note_stat"].to_numpy()
n = len(x)

# ---------------------------------------------------------------------------
# TODO 2.1 : nuage de points. La relation semble-t-elle linéaire ?
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(x=x, y=y, alpha=0.7)
plt.title("Note en statistique en fonction des heures d'étude")
plt.xlabel("Heures d'étude par semaine (h)"); plt.ylabel("Note en statistique (/20)")
montrer("04_nuage_points")
# Interprétation 2.1 : le nuage monte de gauche à droite et prend la forme d'une ellipse allongée,
# sans courbure visible : une relation linéaire positive est plausible. La dispersion verticale est
# assez forte, la relation n'est donc pas parfaite. Les points au-delà de 18 h suivent la tendance.

# ---------------------------------------------------------------------------
# TODO 2.2 : coefficient de corrélation r et son test
# ---------------------------------------------------------------------------
titre("2.2 Corrélation de Pearson")
# Formule du cours : r = Σ(xi - x̄)(yi - ȳ) / sqrt( Σ(xi - x̄)² · Σ(yi - ȳ)² )
x_bar, y_bar = x.mean(), y.mean()
Sxy = np.sum((x - x_bar) * (y - y_bar))
Sxx = np.sum((x - x_bar) ** 2)
Syy = np.sum((y - y_bar) ** 2)
r_main = Sxy / np.sqrt(Sxx * Syy)

# Test de H0 : ρ = 0 (pas de corrélation linéaire) contre H1 : ρ ≠ 0
# Statistique : t = r·sqrt(n-2) / sqrt(1-r²), qui suit une loi de Student à n-2 ddl sous H0
t_r = r_main * np.sqrt(n - 2) / np.sqrt(1 - r_main ** 2)
p_r = 2 * stats.t.sf(abs(t_r), df=n - 2)
r_scipy, p_scipy = stats.pearsonr(x, y)
print(f"r (à la main) = {r_main:.4f} | r (scipy.pearsonr) = {r_scipy:.4f}")
print(f"t = {t_r:.3f} avec {n - 2} ddl | p (à la main) = {p_r:.3e} | p (scipy) = {p_scipy:.3e}")
force = "faible" if abs(r_main) < 0.3 else ("modérée" if abs(r_main) < 0.7 else "forte")
print(f"H0 : ρ = 0 | H1 : ρ ≠ 0 -> {decision(p_r)}. Corrélation positive {force}.")
# Interprétation 2.2 : r = 0,68 > 0 : plus un étudiant étudie, plus sa note tend à être élevée.
# Selon la grille du cours (faible < 0,3 < modérée < 0,7 < forte), la liaison est modérée, proche du
# seuil de "forte". p est quasi nul : cette corrélation n'est pas due au hasard de l'échantillonnage.
# Attention : corrélation ≠ causalité (voir conclusion).

# ---------------------------------------------------------------------------
# TODO 2.3 : estimer la droite (stats.linregress) ; écrire l'équation ; interpréter pente et ordonnée
# ---------------------------------------------------------------------------
titre("2.3 Droite de régression (moindres carrés ordinaires)")
reg = stats.linregress(x, y)
a, b = reg.slope, reg.intercept
print(f"Équation : note_stat = {a:.4f} × heures_etude + {b:.4f}")

plt.figure(figsize=(8, 5))
sns.scatterplot(x=x, y=y, alpha=0.6, label="étudiants")
xx = np.linspace(x.min(), x.max(), 100)
plt.plot(xx, a * xx + b, color="firebrick", lw=2, label=f"ŷ = {a:.3f}x + {b:.2f}")
plt.title("Droite de régression : note_stat ~ heures_etude")
plt.xlabel("Heures d'étude par semaine (h)"); plt.ylabel("Note en statistique (/20)")
plt.legend()
montrer("05_droite_regression")
# Interprétation 2.3 :
# - Pente a ≈ 0,544 : chaque heure d'étude hebdomadaire supplémentaire est associée, en moyenne,
#   à environ +0,54 point sur la note (≈ +2,7 points pour 5 h de plus).
# - Ordonnée b ≈ 6,20 : note moyenne prédite pour 0 h d'étude. C'est surtout un paramètre de calage :
#   aucun étudiant n'étudie 0 h (minimum observé 2,5 h), on l'interprète donc avec prudence.

# ---------------------------------------------------------------------------
# TODO 2.4 : R², p-value de la pente, intervalle de confiance de la pente
# ---------------------------------------------------------------------------
titre("2.4 Qualité du modèle et test de la pente")
y_chap = a * x + b
SST = np.sum((y - y_bar) ** 2)        # variation totale
SSM = np.sum((y_chap - y_bar) ** 2)   # variation expliquée par le modèle
SSR = np.sum((y - y_chap) ** 2)       # variation inexpliquée (résidus)
R2 = SSM / SST
print(f"SST = {SST:.2f} | SSM = {SSM:.2f} | SSR = {SSR:.2f} | SSM + SSR = {SSM + SSR:.2f}")
print(f"R² = SSM/SST = {R2:.4f} | r² (linregress) = {reg.rvalue ** 2:.4f}")

# Test de la pente : H0 : a = 0 (heures_etude n'explique pas la note) ; H1 : a ≠ 0
# t = a / SE(a), loi de Student à n-2 ddl
t_a = a / reg.stderr
t_crit = stats.t.ppf(1 - ALPHA / 2, df=n - 2)
IC_a = (a - t_crit * reg.stderr, a + t_crit * reg.stderr)
print(f"SE(pente) = {reg.stderr:.4f} | t = {t_a:.3f} | t critique (α/2, {n - 2} ddl) = {t_crit:.3f}")
print(f"p-value de la pente = {reg.pvalue:.3e} -> {decision(reg.pvalue)}")
print(f"IC à 95 % de la pente : [{IC_a[0]:.4f} ; {IC_a[1]:.4f}]")
print(f"Cohérence : R² = {R2:.4f} = r² = {r_main ** 2:.4f} | t(pente) = {t_a:.3f} = t(r) = {t_r:.3f} "
      f"| F de la régression = t² = {t_a ** 2:.1f}")
# En régression simple, tester r, tester la pente et faire le F global sont TROIS écritures du MÊME test.
# Interprétation 2.4 :
# R² = 0,46 : les heures d'étude expliquent 46 % de la variabilité des notes ; les 54 % restants (SSR) vient d'autres facteurs absents du modèle (niveau initial, filière, méthode de travail...).
# La pente est très significative (t = 15,7 >> 1,97). Avec 95 % de confiance, une heure de plus est
# associée à un gain compris entre 0,48 et 0,61 point : l'intervalle ne contient pas 0, ce qui
# confirme le rejet de H0.

# ---------------------------------------------------------------------------
# TODO 2.5 : retrouver pente et ordonnée "à la main" (formules du cours) et comparer
# ---------------------------------------------------------------------------
titre("2.5 Pente et ordonnée à la main")
# Moindres carrés : a = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)² = Cov(x,y)/Var(x) ; b = ȳ - a·x̄
a_main = Sxy / Sxx
b_main = y_bar - a_main * x_bar
# Erreur-type de la pente : SE(a) = sqrt( SSR/(n-2) / Σ(xi - x̄)² )
se_main = np.sqrt(SSR / (n - 2) / Sxx)
comparaison = pd.DataFrame({
    "à la main": [a_main, b_main, se_main],
    "linregress": [reg.slope, reg.intercept, reg.stderr],
}, index=["pente a", "ordonnée b", "SE(a)"])
comparaison["écart"] = comparaison["à la main"] - comparaison["linregress"]
print(comparaison)
print("Résultats identiques :", np.allclose(comparaison["à la main"], comparaison["linregress"]))
# Interprétation 2.5 : les formules du cours redonnent exactement les valeurs de linregress
# (écarts de l'ordre de 1e-15, simples erreurs d'arrondi machine).

# ---------------------------------------------------------------------------
# TODO 2.6 : prédire la note pour 10 h d'étude par semaine ; peut-on prédire pour 40 h ? pourquoi ?
# ---------------------------------------------------------------------------
titre("2.6 Prédiction")
x0 = 10
y0 = a * x0 + b
s_res = np.sqrt(SSR / (n - 2))
# Intervalle de prédiction à 95 % pour UN étudiant : ŷ0 ± t · s · sqrt(1 + 1/n + (x0-x̄)²/Sxx)
marge = t_crit * s_res * np.sqrt(1 + 1 / n + (x0 - x_bar) ** 2 / Sxx)
print(f"Note prédite pour {x0} h : {y0:.2f}/20")
print(f"Intervalle de prédiction à 95 % pour un étudiant : [{y0 - marge:.2f} ; {y0 + marge:.2f}]")
print(f"Plage observée des heures d'étude : [{x.min()} ; {x.max()}] h")
print(f"Valeur que donnerait la formule pour 40 h : {a * 40 + b:.2f}/20 (non valable)")
# Interprétation 2.6 :
# Pour 10 h/semaine, la note moyenne prédite est de 11,65/20. 10 h est au centre des données,
# la prédiction est donc fiable pour une moyenne ; pour un étudiant donné, l'incertitude reste large
# (entre 7,5 et 15,8 à 95 %), car R² n'est que de 0,46.
# Pour 40 h : NON. 40 h est très loin de la plage observée (2,5 à 24,9 h) : ce serait une extrapolation.
# Rien ne garantit que la relation reste linéaire au-delà (fatigue, rendements décroissants), et la
# formule donnerait d'ailleurs ≈ 28/20, une note impossible.

# ---------------------------------------------------------------------------
# TODO 2.7 : résidus : graphique résidus vs ajustées, QQ-plot, test de Shapiro ; conditions respectées ?
# ---------------------------------------------------------------------------
titre("2.7 Analyse des résidus")
residus = y - y_chap
print(f"Moyenne des résidus = {residus.mean():.2e} (≈ 0 par construction)")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_chap, residus, alpha=0.6)
axes[0].axhline(0, color="firebrick", ls="--")
axes[0].set_title("Résidus en fonction des valeurs ajustées")
axes[0].set_xlabel("Note ajustée ŷ (/20)"); axes[0].set_ylabel("Résidu y - ŷ (points)")
stats.probplot(residus, dist="norm", plot=axes[1])
axes[1].set_title("QQ-plot des résidus (loi normale)")
axes[1].set_xlabel("Quantiles théoriques"); axes[1].set_ylabel("Quantiles observés (points)")
montrer("06_residus")

W, p_shapiro = stats.shapiro(residus)
print(f"Shapiro-Wilk sur les résidus : W = {W:.4f}")
print(f"H0 : les résidus suivent une loi normale -> {decision(p_shapiro)}")
# Interprétation 2.7 :
# - Linéarité / homoscédasticité : les résidus forment une bande horizontale autour de 0, sans
#   courbure ni effet "entonnoir" : la variance semble constante.
# - Normalité : les points du QQ-plot suivent la droite et le test de Shapiro ne rejette pas la
#   normalité (W = 0,995 ; p = 0,49) : condition respectée.
# - Indépendance : chaque ligne est un étudiant différent, on peut la supposer.
# Les conditions du modèle linéaire sont donc respectées : les tests et l'IC de la partie 2.4 sont valides.

# ---------------------------------------------------------------------------
# BONUS 2.8 : régression multiple (heures_etude + moyenne_bac) ; comparer les R²
# ---------------------------------------------------------------------------
titre("2.8 BONUS : régression multiple note_stat ~ heures_etude + moyenne_bac")
try:
    import statsmodels.api as sm
    X_multi = sm.add_constant(d[["heures_etude", "moyenne_bac"]])
    modele_multi = sm.OLS(d["note_stat"], X_multi).fit()
    print(modele_multi.summary().tables[1])
    R2_multi, R2_adj = modele_multi.rsquared, modele_multi.rsquared_adj
    coefs = modele_multi.params
except ImportError:
    # Solution de secours sans statsmodels : moindres carrés matriciels β = (X'X)^-1 X'y
    X_multi = np.column_stack([np.ones(n), d["heures_etude"], d["moyenne_bac"]])
    beta, *_ = np.linalg.lstsq(X_multi, y, rcond=None)
    coefs = pd.Series(beta, index=["const", "heures_etude", "moyenne_bac"])
    print(coefs)
    SSR_multi = np.sum((y - X_multi @ beta) ** 2)
    R2_multi = 1 - SSR_multi / SST
    R2_adj = 1 - (1 - R2_multi) * (n - 1) / (n - 3)
print(f"\nÉquation : note = {coefs['const']:.3f} + {coefs['heures_etude']:.3f}·heures "
      f"+ {coefs['moyenne_bac']:.3f}·bac")
print(f"R² simple = {R2:.4f} | R² multiple = {R2_multi:.4f} | R² ajusté multiple = {R2_adj:.4f}")
# Interprétation 2.8 : ajouter la moyenne au bac fait passer R² de 0,46 à 0,51 : le niveau initial
# explique une part supplémentaire de la note (+0,49 point par point de bac, p < 0,001). Le R² ajusté
# (0,507, qui pénalise l'ajout de variables) augmente aussi : le gain est réel. À bac égal, la pente des
# heures d'étude reste quasiment la même (0,546 contre 0,544) : l'effet des heures n'est pas un simple reflet du niveau au bac.


# %% PARTIE 3 : ANOVA à un facteur, note_stat ~ filiere (5 pts)
groupes = {f: g["note_stat"].to_numpy() for f, g in d.groupby("filiere")}
noms = list(groupes)

# ---------------------------------------------------------------------------
# TODO 3.1 : H0 et H1 ; boxplot de la note par filière
# ---------------------------------------------------------------------------
titre("3.1 Hypothèses")
print("H0 : μ_Biologie = μ_Chimie = μ_Informatique (la filière n'a pas d'effet sur la note moyenne)")
print("H1 : au moins une moyenne de filière est différente des autres")

plt.figure(figsize=(8, 5))
sns.boxplot(data=d, x="filiere", y="note_stat", order=noms, hue="filiere", palette="Set2", legend=False)
sns.pointplot(data=d, x="filiere", y="note_stat", order=noms, color="black",
              linestyle="none", markers="D", errorbar=None)
plt.title("Note en statistique par filière (losange = moyenne)")
plt.xlabel("Filière"); plt.ylabel("Note en statistique (/20)")
montrer("07_boxplot_filiere")
# Commentaire : la boîte de l'Informatique est nettement plus haute (sa médiane dépasse le Q3 de la
# Chimie), la Chimie est la plus basse et la Biologie intermédiaire. Les boîtes ont des hauteurs
# voisines : la variabilité semble comparable entre filières.

# ---------------------------------------------------------------------------
# TODO 3.2 : vérifier les conditions : normalité par groupe (Shapiro), égalité des variances (Levene)
# ---------------------------------------------------------------------------
titre("3.2 Conditions d'application de l'ANOVA")
lignes = []
for f, v in groupes.items():
    W_g, p_g = stats.shapiro(v)
    lignes.append([f, len(v), v.mean(), v.std(ddof=1), W_g, p_g, "oui" if p_g > ALPHA else "non"])
tab_cond = pd.DataFrame(lignes, columns=["filiere", "n", "moyenne", "écart-type",
                                         "W Shapiro", "p Shapiro", "normalité ok"])
print(tab_cond.round(4))
lev_stat, p_lev = stats.levene(*groupes.values())
print(f"\nLevene : H0 : variances égales | stat = {lev_stat:.3f} -> {decision(p_lev)}")
print("Rapport plus grand / plus petit écart-type :",
      round(tab_cond["écart-type"].max() / tab_cond["écart-type"].min(), 2))
# Interprétation 3.2 :
# 1) Normalité : Shapiro ne rejette pas H0 dans aucun des trois groupes (toutes les p > 0,05).
# 2) Homogénéité des variances : Levene ne rejette pas l'égalité des variances (p = 0,65) ; le rapport
#    des écarts-types (1,14) est très inférieur à 2.
# 3) Indépendance : chaque étudiant n'appartient qu'à une filière, les groupes sont indépendants.
# Les trois conditions du cours sont réunies : l'ANOVA classique est applicable.

# ---------------------------------------------------------------------------
# TODO 3.3 : calculer SC_entre, SC_intra, CM, F, ddl à la main puis comparer avec stats.f_oneway
# ---------------------------------------------------------------------------
titre("3.3 ANOVA à la main")
y_all = d["note_stat"].to_numpy()
N, k = len(y_all), len(groupes)
moy_gen = y_all.mean()
SC_entre = sum(len(v) * (v.mean() - moy_gen) ** 2 for v in groupes.values())   # Σ nj (ȳj - ȳ)²
SC_intra = sum(np.sum((v - v.mean()) ** 2) for v in groupes.values())          # Σj Σi (yij - ȳj)²
SC_tot = np.sum((y_all - moy_gen) ** 2)
ddl_entre, ddl_intra = k - 1, N - k
CM_entre, CM_intra = SC_entre / ddl_entre, SC_intra / ddl_intra
F_main = CM_entre / CM_intra
p_main = stats.f.sf(F_main, ddl_entre, ddl_intra)

table_anova = pd.DataFrame({
    "SC": [SC_entre, SC_intra, SC_tot],
    "ddl": [ddl_entre, ddl_intra, N - 1],
    "CM": [CM_entre, CM_intra, np.nan],
    "F": [F_main, np.nan, np.nan],
    "p-value": [p_main, np.nan, np.nan],
}, index=["Entre (filière)", "Intra (résiduelle)", "Total"])
print(table_anova.round(4))
print(f"Vérification SC_tot = SC_entre + SC_intra : {SC_tot:.4f} = {SC_entre + SC_intra:.4f}")

F_scipy, p_scipy_anova = stats.f_oneway(*groupes.values())
print(f"\nF à la main = {F_main:.4f} | F (f_oneway) = {F_scipy:.4f}")
print(f"p à la main = {p_main:.3e} | p (f_oneway) = {p_scipy_anova:.3e}")
# Interprétation 3.3 : la décomposition SC_tot = SC_entre + SC_intra est vérifiée, et le calcul
# manuel donne exactement les mêmes F et p que f_oneway.

# ---------------------------------------------------------------------------
# TODO 3.4 : F critique (stats.f.ppf) ; décision par comparaison F / F critique ET par la p-value
# ---------------------------------------------------------------------------
titre("3.4 Décision")
F_crit = stats.f.ppf(1 - ALPHA, ddl_entre, ddl_intra)
print(f"F critique F(0,05 ; {ddl_entre} ; {ddl_intra}) = {F_crit:.3f}")
print(f"Par la statistique : F0 = {F_main:.2f} {'>=' if F_main >= F_crit else '<'} {F_crit:.2f} "
      f"-> {'on rejette H0' if F_main >= F_crit else 'on ne rejette pas H0'}")
print(f"Par la p-value : {decision(p_main)}")
# Interprétation 3.4 : F0 = 29,5 est très supérieur à F critique ≈ 3,03 et p est quasi nul : les deux
# règles concordent, on rejette H0. La note moyenne en statistique dépend de la filière :
# au moins une filière a une moyenne différente des autres.

# ---------------------------------------------------------------------------
# TODO 3.5 : taille d'effet η² ; interprétation
# ---------------------------------------------------------------------------
titre("3.5 Taille d'effet")
eta2 = SC_entre / SC_tot
taille = "faible" if eta2 < 0.06 else ("moyen" if eta2 < 0.14 else "grand")
print(f"η² = SC_entre / SC_tot = {eta2:.4f} -> effet {taille} (repères de Cohen : 0,01 / 0,06 / 0,14)")
# Interprétation 3.5 : η² = 0,17 : la filière explique 17 % de la variabilité des notes. C'est un
# effet "grand" selon les repères usuels, mais 83 % des différences de notes s'expliquent par autre
# chose (les heures d'étude, à elles seules, en expliquent 46 %).
# Significatif ne veut pas dire "énorme" : p dit si l'effet existe, η² dit s'il est important.

# ---------------------------------------------------------------------------
# TODO 3.6 : comparaisons par paires (stats.tukey_hsd) : quelles filières diffèrent ?
# ---------------------------------------------------------------------------
titre("3.6 Comparaisons par paires (Tukey HSD)")
tukey = stats.tukey_hsd(*groupes.values())
ic_tukey = tukey.confidence_interval(confidence_level=1 - ALPHA)
paires = []
for i in range(k):
    for j in range(i + 1, k):
        paires.append([f"{noms[i]} - {noms[j]}", tukey.statistic[i, j],
                       ic_tukey.low[i, j], ic_tukey.high[i, j], tukey.pvalue[i, j],
                       "OUI" if tukey.pvalue[i, j] <= ALPHA else "non"])
print(pd.DataFrame(paires, columns=["paire", "écart moyen", "IC95 bas", "IC95 haut",
                                    "p ajustée", "différence significative"]).round(4))
# Interprétation 3.6 : les trois paires diffèrent significativement (p ajustées <= 0,012).
# Informatique > Biologie (+1,80 point) > Chimie (+1,05 point) ; l'écart le plus marqué oppose
# l'Informatique à la Chimie (+2,85 points). L'écart Biologie-Chimie est le plus faible (IC [0,19 ; 1,92]). Tukey corrige les comparaisons multiples :
# faire 3 tests t séparés à 5 % gonflerait le risque global de première espèce.

# ---------------------------------------------------------------------------
# BONUS 3.7 : test non paramétrique (stats.kruskal) ; conclusion identique ?
# ---------------------------------------------------------------------------
titre("3.7 BONUS : Kruskal-Wallis")
H_kw, p_kw = stats.kruskal(*groupes.values())
print(f"H0 : les distributions des notes sont identiques dans les 3 filières")
print(f"H = {H_kw:.3f} -> {decision(p_kw)}")
# Interprétation 3.7 : Kruskal-Wallis (fondé sur les rangs, sans hypothèse de normalité) rejette
# aussi H0 : la conclusion est identique. Le résultat de l'ANOVA est donc robuste.


# %% PARTIE 4 : khi-2 d'indépendance (5 pts)
# Deux couples à tester : (logement, assiduite) et (sexe, filiere)
def analyse_khi2(data, var_ligne, var_col, ordre_col=None):
    """Déroule l'algorithme du khi-2 du cours pour un couple de variables qualitatives."""
    titre(f"KHI-2 : {var_ligne} × {var_col}")

    # 4.1 Hypothèses et tableau observé
    print(f"H0 : {var_ligne} et {var_col} sont indépendantes")
    print(f"H1 : {var_ligne} et {var_col} sont liées (dépendantes)")
    O = pd.crosstab(data[var_ligne], data[var_col])
    if ordre_col is not None:
        O = O[ordre_col]
    O_marges = O.copy()
    O_marges["Total"] = O_marges.sum(axis=1)
    O_marges.loc["Total"] = O_marges.sum(axis=0)
    print("\nTableau observé O (avec marges) :\n", O_marges)

    # 4.2 Effectifs théoriques : E_ij = (total ligne i × total colonne j) / total général
    tot_lig, tot_col, N_tot = O.sum(axis=1), O.sum(axis=0), O.to_numpy().sum()
    E = pd.DataFrame(np.outer(tot_lig, tot_col) / N_tot, index=O.index, columns=O.columns)
    print("\nEffectifs théoriques E (sous H0) :\n", E.round(2))

    # 4.3 Contributions (O - E)² / E et χ² total
    contrib = (O - E) ** 2 / E
    chi2_main = contrib.to_numpy().sum()
    print("\nContributions (O - E)²/E :\n", contrib.round(3))
    print(f"χ² calculé = Σ (O - E)²/E = {chi2_main:.4f}")

    # 4.4 ddl, χ² critique, p-value ; comparaison avec chi2_contingency
    l, c = O.shape
    ddl = (l - 1) * (c - 1)
    chi2_crit = stats.chi2.ppf(1 - ALPHA, ddl)
    p_main_k = stats.chi2.sf(chi2_main, ddl)
    chi2_sp, p_sp, ddl_sp, E_sp = stats.chi2_contingency(O, correction=False)
    print(f"ddl = ({l}-1)×({c}-1) = {ddl} | χ² critique (α = 0,05) = {chi2_crit:.3f}")
    print(f"À la main : χ² = {chi2_main:.4f}, p = {p_main_k:.4f}")
    print(f"scipy     : χ² = {chi2_sp:.4f}, p = {p_sp:.4f}, ddl = {ddl_sp} | "
          f"mêmes E : {np.allclose(E.to_numpy(), E_sp)}")

    # 4.5 Condition E >= 5, décision, conclusion
    print(f"\nCondition : plus petit effectif théorique = {E.to_numpy().min():.2f} "
          f"-> {'respectée (toutes les cases E >= 5)' if (E.to_numpy() >= 5).all() else 'NON respectée'}")
    rejet = chi2_main > chi2_crit
    print(f"Par la statistique : χ² = {chi2_main:.3f} {'>' if rejet else '<='} {chi2_crit:.3f} "
          f"-> {'on rejette H0' if rejet else 'on ne rejette pas H0'}")
    print(f"Par la p-value : {decision(p_main_k)}")

    # 4.6 V de Cramér : V = sqrt( χ² / (n × (min(l, c) - 1)) )
    V = np.sqrt(chi2_main / (N_tot * (min(l, c) - 1)))
    print(f"V de Cramér = {V:.4f}")

    pct = pd.crosstab(data[var_ligne], data[var_col], normalize="index") * 100
    if ordre_col is not None:
        pct = pct[ordre_col]
    print(f"\nProfils-lignes (% de {var_col} dans chaque {var_ligne}) :\n", pct.round(1))
    ax = pct.plot(kind="bar", stacked=True, figsize=(8, 5), colormap="Set2", edgecolor="white")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f%%", label_type="center", fontsize=9)
    ax.set_title(f"Répartition de {var_col} selon {var_ligne} (%)")
    ax.set_xlabel(var_ligne); ax.set_ylabel("Pourcentage des étudiants (%)")
    ax.legend(title=var_col, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    montrer(f"08_barres_{var_ligne}_{var_col}")
    return {"chi2": chi2_main, "ddl": ddl, "p": p_main_k, "V": V}


# ----- Couple 1 : (logement, assiduite) -----
res_log = analyse_khi2(d, "logement", "assiduite", ordre_col=["Faible", "Moyenne", "Forte"])
# Interprétation (logement, assiduite) :
# 4.1 Le tableau croisé montre que les étudiants en cité universitaire sont surtout en assiduité "Forte"
#     (52 sur 79), ceux en location surtout en "Moyenne" ou "Faible".
# 4.2-4.3 Les plus grosses contributions viennent de la cité universitaire : trop de "Forte"
#     (52 observés pour 29,9 attendus, contribution 16,3) et pas assez de "Faible" (6 pour 17,8 ; 7,8),
#     puis de la location (trop peu de "Forte" : 7,1). Ces cases "font" l'essentiel du khi-2.
# 4.4-4.5 Le plus petit E vaut 17,8 >= 5 : le test est valide. χ² = 40,3 > 9,49 (ddl = 4),
#     p ≈ 4e-08 : on rejette H0. Conclusion : l'assiduité des étudiants dépend de leur type de logement.
# 4.6 V = 0,26 : liaison significative mais d'intensité modérée ; le graphique montre que 66 % des
#     étudiants en cité U ont une assiduité forte, contre 33 % en famille et 23 % en location.

# ----- Couple 2 : (sexe, filiere) -----
res_sexe = analyse_khi2(d, "sexe", "filiere")
# Interprétation (sexe, filiere) :
# 4.1-4.3 Les répartitions par filière sont proches chez les femmes et chez les hommes (seule
#     l'Informatique est un peu plus masculine : 34 % des hommes contre 26 % des femmes) ; les écarts
#     O - E sont petits et toutes les contributions sont faibles (aucune ne dépasse 1).
# 4.4-4.5 Toutes les cases ont E >= 5 (minimum 39,8). χ² = 2,55 < 5,99 (ddl = 2), p = 0,28 > 0,05 :
#     on ne rejette pas H0. Conclusion : on n'a pas mis en évidence de lien entre sexe et filière dans cet échantillon.
#     Cela ne PROUVE pas l'indépendance : c'est seulement l'absence de preuve suffisante d'un lien.
# 4.6 V = 0,09 : liaison quasi nulle, cohérente avec la décision.

# Question de réflexion : pourquoi un khi-2 significatif ne prouve-t-il pas une relation de cause à effet ?
# Le khi-2 mesure seulement un écart entre ce qu'on observe et ce qu'on attendrait si les deux variables
# étaient indépendantes : il dit qu'il existe une ASSOCIATION, pas son sens ni son mécanisme.
# Ici, on ne sait pas si vivre en cité U rend plus assidu (proximité du campus), si ce sont les étudiants
# déjà assidus qui choisissent la cité U, ou si une variable cachée agit sur les deux (distance au
# domicile familial, bourse, filière...). Comme le rappelle le cours (glaces et coups de soleil), il faut
# en plus l'antériorité de la cause, un mécanisme plausible et l'élimination des variables confondantes,
# ce qu'une étude observationnelle ne permet pas : seule une expérience contrôlée le pourrait.


# %% PARTIE 4 bis : croisement des méthodes (initiative personnelle)
# Chaque méthode a été appliquée à une question isolée. On vérifie ici que leurs conclusions tiennent ensemble.
titre("4 bis. Croisement des méthodes")

# (a) L'effet filière est-il un effet "heures d'étude" ou "niveau au bac" déguisé ? (variable confondante)
print(d.groupby("filiere")[["heures_etude", "moyenne_bac", "note_stat"]].mean().round(2))
for var in ["heures_etude", "moyenne_bac"]:
    F_v, p_v = stats.f_oneway(*[g[var] for _, g in d.groupby("filiere")])
    print(f"ANOVA {var} ~ filiere : F = {F_v:.2f}, p = {p_v:.2f}")
# -> les filières ne diffèrent ni par le temps d'étude ni par le niveau au bac : ce ne sont pas des confondants.


def r2_ols(colonnes):
    """R² d'une régression linéaire par moindres carrés (X'X)β = X'y, filière codée en indicatrices."""
    X = pd.get_dummies(d[colonnes], drop_first=False, dtype=float)
    X = X.drop(columns=[c for c in X.columns if c == "filiere_Chimie"])  # Chimie = référence
    X.insert(0, "const", 1.0)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y, rcond=None)
    res = y - X.to_numpy() @ beta
    return 1 - np.sum(res ** 2) / SST, pd.Series(beta, index=X.columns)


modeles = {"heures seules": ["heures_etude"], "filière seule": ["filiere"],
           "heures + filière": ["heures_etude", "filiere"],
           "heures + bac + filière": ["heures_etude", "moyenne_bac", "filiere"]}
for nom, cols in modeles.items():
    r2_m, beta_m = r2_ols(cols)
    print(f"R² ({nom}) = {r2_m:.3f}")
print("Coefficients du modèle complet :\n", r2_ols(modeles["heures + bac + filière"])[1].round(3))
# -> heures (0,46) et filière (0,17) se cumulent presque (0,59) car elles sont indépendantes ;
#    le modèle complet explique 64 % de la variance. À heures et bac égaux, l'Informatique garde ≈ +2,5 points
#    sur la Chimie : l'effet filière est réel et distinct.

# (b) Le lien logement -> assiduité se répercute-t-il sur la note ?
for var in ["assiduite", "logement"]:
    F_v, p_v = stats.f_oneway(*[g["note_stat"] for _, g in d.groupby(var)])
    print(f"ANOVA note_stat ~ {var} : F = {F_v:.2f}, p = {p_v:.3f} | moyennes :",
          d.groupby(var)["note_stat"].mean().round(2).to_dict())
print("Heures d'étude moyennes par assiduité :", d.groupby("assiduite")["heures_etude"].mean().round(2).to_dict())
# -> le logement est lié à l'assiduité (khi-2), mais l'assiduité n'est liée ni à la note (p = 0,23) ni au temps
#    d'étude : dans cet échantillon, être présent en cours ne suffit pas, c'est le travail personnel qui compte.
#    Un lien significatif entre deux variables ne se "transmet" donc pas forcément à une troisième.


# %% PARTIE 5 : synthèse (clarté, 0 pt ici, évalué dans le rapport)
titre("SYNTHÈSE DES RÉSULTATS")
synthese = pd.DataFrame([
    ["Régression note ~ heures", "t pente", f"{t_a:.2f}", f"{reg.pvalue:.1e}", f"R² = {R2:.2f}", "rejet H0"],
    ["ANOVA note ~ filière", "F", f"{F_main:.2f}", f"{p_main:.1e}", f"η² = {eta2:.2f}", "rejet H0"],
    ["Khi-2 logement × assiduité", "χ²", f"{res_log['chi2']:.2f}", f"{res_log['p']:.1e}",
     f"V = {res_log['V']:.2f}", "rejet H0" if res_log["p"] <= ALPHA else "non-rejet"],
    ["Khi-2 sexe × filière", "χ²", f"{res_sexe['chi2']:.2f}", f"{res_sexe['p']:.3f}",
     f"V = {res_sexe['V']:.2f}", "rejet H0" if res_sexe["p"] <= ALPHA else "non-rejet"],
], columns=["analyse", "statistique", "valeur", "p-value", "taille d'effet", "décision (α=0,05)"])
print(synthese.to_string(index=False))

# Conclusion (10 lignes, à reprendre dans le rapport) :
# Après un nettoyage justifié des données (6 valeurs manquantes et une durée d'étude impossible de 95 h
# écartées, n = 293), les trois méthodes du cours se complètent. La régression linéaire montre que le temps
# d'étude est le facteur le plus lié à la note : environ +0,54 point par heure hebdomadaire, pour 46 % de la
# variance expliquée, avec des résidus conformes aux conditions du modèle. L'ANOVA montre que la filière joue
# aussi un rôle (Informatique > Biologie > Chimie ; η² = 0,17), et le croisement des méthodes (Partie 4 bis)
# prouve que cet effet n'est pas un reflet du temps d'étude ni du niveau au bac : ensemble, heures, bac et
# filière expliquent 64 % des différences de notes. Le khi-2 met en évidence un lien modéré entre logement et
# assiduité, mais aucun entre sexe et filière ; et l'assiduité, elle, n'est pas liée à la note.
# Ces résultats décrivent des associations, non des causes.
