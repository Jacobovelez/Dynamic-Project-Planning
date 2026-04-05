"""
Application Streamlit pour le pilotage de portefeuilles de projets semi‑conducteurs.

Cette version inclut :
 - Lecture de données historiques CSV/Excel avec harmonisation des colonnes.
 - Détection de valeurs manquantes et de points atypiques (outliers).
 - Construction d'un modèle gaussien par complexité avec mise à jour des paramètres
   à partir de valeurs optimales calculées via le test de normalité Shapiro‑Wilk.
 - Affichage d'un tableau « Valeurs optimales » contenant : nombre d'observations,
   moyenne, médiane, écart‑type et p‑value par variable et par classe de complexité.
 - Estimation de la durée et de l'effort en fonction d'un niveau de succès cible.
 - Ajout de nouveaux projets, y compris des projets déjà démarrés (ajustement de la
   durée et de l'effort restants en fonction des mois déjà réalisés).
 - Planification du portefeuille sous contrainte de capacité et visualisation de la
   charge agrégée (en FTE – Full Time Employees per month). Les charges positives
   inférieures à 1 FTE sont arrondies à 1 pour refléter une activité minimale.
 - Simulation Monte Carlo et analyse de sensibilité.
 - Génération d'un résumé PDF lorsque la bibliothèque reportlab est disponible ;
   sinon, un message informe l'utilisateur que cette fonctionnalité requiert
   l'installation de reportlab.
"""

import io
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import streamlit as st

# Détection de la disponibilité de la bibliothèque ``reportlab`` pour la
# génération de PDF. On ne tente pas d'importer directement les sous‑modules
# ici afin d'éviter les erreurs ``ModuleNotFoundError`` sur certains
# environnements utilisateur. La variable ``REPORTLAB_AVAILABLE`` est
# initialisée en essayant d'importer le module racine via ``importlib``. Les
# importations spécifiques (pagesizes, canvas) ne sont effectuées qu'au
# moment de la génération du PDF, si la bibliothèque est disponible.
import importlib
try:
    importlib.import_module("reportlab")
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# -----------------------------------------------------------------------------
# Fonctions utilitaires pour le nettoyage et la normalisation
# -----------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Nettoie un texte : supprime les accents, passe en minuscules et normalise les espaces."""
    text = str(text).strip().lower()
    replacements = {
        "à": "a", "â": "a", "ä": "a",
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "ï": "i", "î": "i",
        "ô": "o", "ö": "o",
        "ù": "u", "û": "u", "ü": "u",
        "ç": "c",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return " ".join(text.split())


def _normaliser_complexite(valeur: str) -> str:
    """Normalise les catégories de complexité en supprimant les variantes et en uniformisant l'écriture."""
    valeur = _clean_text(valeur).replace("_", " ").replace("-", " ")
    mapping = {
        "1st in family": "1st-in-family",
        "first in family": "1st-in-family",
        "1st family": "1st-in-family",
        "1stinfamily": "1st-in-family",
        "innovative": "innovative",
        "innovation": "innovative",
        "follower": "follower",
        "follow": "follower",
    }
    return mapping.get(valeur, valeur)


# -----------------------------------------------------------------------------
# Lecture et nettoyage des données historiques
# -----------------------------------------------------------------------------

def lire_donnees_historiques(file_buffer: io.BytesIO) -> pd.DataFrame:
    """Lit un fichier CSV ou Excel et harmonise les colonnes attendues.

    Les colonnes reconnues sont converties en :
    - complexite
    - duree
    - effort
    - revisions
    - cout

    Toute ligne manquant l'une des trois premières colonnes (complexité, durée,
    effort) est supprimée. Les valeurs non numériques sont converties en NaN et
    supprimées. Si une colonne optionnelle n'est pas présente, elle est créée et
    remplie avec des zéros.
    """
    try:
        df = pd.read_csv(file_buffer)
    except Exception:
        try:
            df = pd.read_excel(file_buffer)
        except Exception as exc:
            st.error(f"Impossible de lire le fichier : {exc}")
            return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # Harmonisation des noms de colonnes
    new_cols: Dict[str, str] = {}
    for col in df.columns:
        col_clean = _clean_text(col)
        if "complex" in col_clean:
            new_cols[col] = "complexite"
        elif "duration" in col_clean or "duree" in col_clean:
            new_cols[col] = "duree"
        elif "effort" in col_clean:
            new_cols[col] = "effort"
        elif "revision" in col_clean:
            new_cols[col] = "revisions"
        elif "cost" in col_clean or "cout" in col_clean:
            new_cols[col] = "cout"
        else:
            new_cols[col] = col
    df = df.rename(columns=new_cols)

    # Conserver uniquement les colonnes utiles
    colonnes_utiles = ["complexite", "duree", "effort", "revisions", "cout"]
    present_cols = [c for c in colonnes_utiles if c in df.columns]
    df = df[present_cols].copy()

    # Vérifier les colonnes obligatoires
    for col in ["complexite", "duree", "effort"]:
        if col not in df.columns:
            st.error(f"Colonne obligatoire absente : {col}")
            return pd.DataFrame()

    # Colonnes optionnelles
    if "revisions" not in df.columns:
        df["revisions"] = 0.0
    if "cout" not in df.columns:
        df["cout"] = 0.0

    # Nettoyage de la complexité
    df["complexite"] = df["complexite"].astype(str).map(_normaliser_complexite)

    # Conversion numérique et suppression des lignes invalides
    for col in ["duree", "effort", "revisions", "cout"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["complexite", "duree", "effort"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Modèle gaussien et fonctions associées
# -----------------------------------------------------------------------------

def construire_modele_gaussien(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les statistiques gaussiennes (moyenne, écart‑type) par classe de complexité."""
    if df.empty:
        return pd.DataFrame()
    stats_df = df.groupby("complexite").agg(
        nb_projets=("complexite", "count"),
        moyenne_duree=("duree", "mean"),
        ecart_duree=("duree", "std"),
        moyenne_effort=("effort", "mean"),
        ecart_effort=("effort", "std"),
        moyenne_revisions=("revisions", "mean"),
        ecart_revisions=("revisions", "std"),
        moyenne_cout=("cout", "mean"),
        ecart_cout=("cout", "std"),
    )
    stats_df["marge_erreur"] = 1.0 / np.sqrt(stats_df["nb_projets"])
    stats_df["spread_duree"] = np.where(
        stats_df["moyenne_duree"] != 0,
        stats_df["ecart_duree"] / stats_df["moyenne_duree"],
        0.0,
    )
    stats_df["spread_effort"] = np.where(
        stats_df["moyenne_effort"] != 0,
        stats_df["ecart_effort"] / stats_df["moyenne_effort"],
        0.0,
    )
    return stats_df.fillna(0.0)


def quantile_gaussien(mean: float, std: float, prob: float) -> float:
    """Retourne le quantile d'une distribution normale tronquée à 0."""
    if std <= 0 or np.isnan(std):
        return max(mean, 0.0)
    z = stats.norm.ppf(prob)
    return max(mean + z * std, 0.0)


def determiner_parametres_projet(complexite: str, cible_succes: float, modele: pd.DataFrame) -> Tuple[float, float]:
    """Estime la durée et l'effort pour une classe de complexité et un pourcentage de succès donné."""
    prob = cible_succes / 100.0
    complexite = _normaliser_complexite(complexite)
    if not modele.empty and complexite in modele.index:
        ligne = modele.loc[complexite]
        duree = quantile_gaussien(ligne["moyenne_duree"], ligne["ecart_duree"], prob)
        effort = quantile_gaussien(ligne["moyenne_effort"], ligne["ecart_effort"], prob)
        return duree, effort
    # Valeurs par défaut si la complexité n'existe pas dans le modèle
    return 14.0, 12.0


# -----------------------------------------------------------------------------
# Profil de charge et planification du portefeuille
# -----------------------------------------------------------------------------

def creer_profil_charge(duree: float, effort: float) -> Dict[str, List[float]]:
    """
    Génère un profil de charge par compétence en répartissant la durée en trois phases :
    - Pré‑silicon (50 %) pour DV, PD et DFT
    - Fabrication (30 %) pour PSV
    - Post‑silicon (20 %) pour Test

    Chaque phase est divisée en mois et la charge totale est répartie uniformément
    entre les compétences de la phase. La fonction retourne un dictionnaire
    {compétence : [charge mensuelle, ...]}.
    """
    # Définitions des phases : (nom, proportion de la durée, compétences concernées)
    phase_defs = [
        ("pre", 0.5, ["DV", "PD", "DFT"]),
        ("fab", 0.3, ["PSV"]),
        ("post", 0.2, ["Test"]),
    ]
    skills_all = ["DV", "PD", "DFT", "PSV", "Test"]
    charges: Dict[str, List[float]] = {skill: [] for skill in skills_all}
    for _, proportion, skills in phase_defs:
        # Nombre de mois dans la phase (basé sur la durée totale et la proportion)
        mois_phase = max(int(np.ceil(duree * proportion)), 1)
        # Le paramètre "effort" représente un effectif moyen (FTE) pour l'ensemble du projet.
        # On répartit cet effectif par phase en fonction de la proportion de la phase, puis
        # uniformément sur les compétences de la phase. On ne divise pas par le nombre de
        # mois, car l'effectif représente des personnes et non un volume d'heures.
        charge_par_skill = (effort * proportion) / len(skills) if len(skills) > 0 else 0.0
        # Affecter la même charge à chaque mois de la phase pour les compétences concernées
        for _ in range(mois_phase):
            for skill in skills_all:
                if skill in skills:
                    charges[skill].append(charge_par_skill)
                else:
                    charges[skill].append(0.0)
    # S'assurer que toutes les listes ont la même longueur
    max_len = max(len(lst) for lst in charges.values())
    for skill in charges:
        charges[skill] = charges[skill][:max_len]
    return charges


def planifier_portefeuille(
    projets: List[Dict[str, object]],
    capacity: Dict[str, float],
    seuil: float,
) -> Tuple[pd.DataFrame, Dict[str, List[float]]]:
    """
    Planifie un portefeuille de projets sous contrainte de capacité.

    Pour chaque projet, calcule le premier mois de démarrage disponible en vérifiant que
    la charge cumulée par compétence ne dépasse pas « seuil × capacité ».

    Retourne un DataFrame listant pour chaque projet ses dates de début et de fin,
    ainsi qu'un dictionnaire des charges agrégées par compétence et par mois.
    """
    # Initialise les charges agrégées par compétence
    aggregate: Dict[str, List[float]] = {skill: [] for skill in capacity.keys()}
    records: List[Dict[str, object]] = []

    # Pré‑calcul des seuils par compétence pour éviter de le refaire à chaque itération
    seuils_par_skill: Dict[str, float] = {skill: seuil * capacity.get(skill, 0.0) for skill in capacity.keys()}

    for proj in projets:
        # Génère le profil de charge pour le projet (liste de charges mensuelles par compétence)
        profil = creer_profil_charge(float(proj["duree"]), float(proj["effort"]))
        skills = list(profil.keys())
        longueur = len(profil[skills[0]]) if skills else 0
        # Vérifie si le projet peut potentiellement être planifié (la charge maximale ne dépasse pas les seuils)
        impossible = False
        for skill in skills:
            # Charge maximale sur cette compétence
            max_load = max(profil[skill]) if profil[skill] else 0.0
            if max_load > seuils_par_skill.get(skill, 0.0):
                impossible = True
                break
        if impossible:
            # On enregistre un projet non planifiable
            records.append({
                "nom": proj["nom"],
                "mois_debut": None,
                "mois_fin": None,
                "duree": proj["duree"],
                "effort": proj["effort"],
                "probabilite_succes": proj.get("probabilite_succes", np.nan),
                "complexite": proj.get("complexite"),
            })
            continue
        # Cherche le premier mois de démarrage permettant de respecter les capacités.
        start_month = 0
        max_search = 240  # Limite de recherche pour éviter les boucles infinies
        trouve_place = False
        while start_month <= max_search:
            peut_placer = True
            for skill in skills:
                capacite_skill = seuils_par_skill.get(skill, 0.0)
                # S'assurer que la liste agrégée est assez longue
                if len(aggregate[skill]) < start_month + longueur:
                    aggregate[skill].extend([0.0] * (start_month + longueur - len(aggregate[skill])))
                # Vérifie la contrainte pour chaque mois de la fenêtre
                for i in range(longueur):
                    charge_existante = aggregate[skill][start_month + i]
                    charge_projet = profil[skill][i]
                    if charge_existante + charge_projet > capacite_skill:
                        peut_placer = False
                        break
                if not peut_placer:
                    break
            if peut_placer:
                # On a trouvé un créneau pour placer le projet
                for skill in skills:
                    for i in range(longueur):
                        aggregate[skill][start_month + i] += profil[skill][i]
                records.append({
                    "nom": proj["nom"],
                    "mois_debut": start_month,
                    "mois_fin": start_month + longueur - 1,
                    "duree": proj["duree"],
                    "effort": proj["effort"],
                    "probabilite_succes": proj.get("probabilite_succes", np.nan),
                    "complexite": proj.get("complexite"),
                })
                trouve_place = True
                break
            start_month += 1
        if not trouve_place:
            # Si aucun créneau trouvé, on enregistre le projet comme non planifié
            records.append({
                "nom": proj["nom"],
                "mois_debut": None,
                "mois_fin": None,
                "duree": proj["duree"],
                "effort": proj["effort"],
                "probabilite_succes": proj.get("probabilite_succes", np.nan),
                "complexite": proj.get("complexite"),
            })
            # On ne modifie pas l'agrégat si on ne peut pas placer le projet
    # Retourne le calendrier et les charges agrégées
    return pd.DataFrame(records), aggregate


# -----------------------------------------------------------------------------
# Simulation Monte Carlo et analyse de sensibilité
# -----------------------------------------------------------------------------

def simuler_monte_carlo(modele_df: pd.DataFrame, complexite: str, n_simulations: int = 1000) -> pd.DataFrame:
    """Exécute une simulation Monte Carlo simple pour une classe de complexité donnée."""
    complexite = _normaliser_complexite(complexite)
    if modele_df.empty or complexite not in modele_df.index:
        return pd.DataFrame()
    ligne = modele_df.loc[complexite]
    resultats = {
        "effort": np.maximum(np.random.normal(ligne["moyenne_effort"], max(ligne["ecart_effort"], 1e-6), n_simulations), 0),
        "duree": np.maximum(np.random.normal(ligne["moyenne_duree"], max(ligne["ecart_duree"], 1e-6), n_simulations), 0),
        "revisions": np.maximum(np.random.normal(ligne["moyenne_revisions"], max(ligne["ecart_revisions"], 1e-6), n_simulations), 0),
        "cout": np.maximum(np.random.normal(ligne["moyenne_cout"], max(ligne["ecart_cout"], 1e-6), n_simulations), 0),
    }
    return pd.DataFrame(resultats)


def analyser_sensibilite(df_simulation: pd.DataFrame) -> pd.DataFrame:
    """Calcule la corrélation entre chaque variable simulée et la durée."""
    if df_simulation.empty or "duree" not in df_simulation.columns:
        return pd.DataFrame()
    correlations: Dict[str, float] = {}
    for col in df_simulation.columns:
        if col != "duree":
            correlations[col] = df_simulation[col].corr(df_simulation["duree"])
    return pd.DataFrame.from_dict(correlations, orient="index", columns=["correlation"])


# -----------------------------------------------------------------------------
# Calcul des valeurs optimales par classe de complexité
# -----------------------------------------------------------------------------

def calculer_valeurs_optimales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule, pour chaque classe de complexité, le nombre d'observations (n), la
    moyenne, la médiane, l'écart‑type et la p‑value du test de normalité de
    Shapiro‑Wilk pour les variables : durée, effort, révisions et coût.
    """
    if df.empty:
        return pd.DataFrame()
    variables = ["duree", "effort", "revisions", "cout"]
    records: Dict[str, Dict[str, float]] = {}
    for comp, group in df.groupby("complexite"):
        rec: Dict[str, float] = {}
        for var in variables:
            series = group[var].dropna() if var in group.columns else pd.Series([], dtype=float)
            n = len(series)
            mean_val = series.mean() if n > 0 else np.nan
            median_val = series.median() if n > 0 else np.nan
            std_val = series.std(ddof=1) if n > 1 else (0.0 if n == 1 else np.nan)
            # Calcul de la p‑value du test de Shapiro‑Wilk. Le test nécessite au
            # moins 3 observations.
            try:
                p_value = stats.shapiro(series)[1] if n >= 3 else np.nan
            except Exception:
                p_value = np.nan
            rec[f"n_{var}"] = n
            rec[f"mean_{var}"] = mean_val
            rec[f"median_{var}"] = median_val
            rec[f"std_{var}"] = std_val
            rec[f"pvalue_{var}"] = p_value
        records[comp] = rec
    return pd.DataFrame.from_dict(records, orient="index")


# -----------------------------------------------------------------------------
# Génération d'un résumé PDF
# -----------------------------------------------------------------------------

def generer_resume_pdf(
    schedule_df: pd.DataFrame,
    aggr_load: Dict[str, List[float]],
    capacity: Dict[str, float],
    seuil: float,
) -> bytes:
    """Génère un résumé PDF simple à partir du calendrier et des charges agrégées.

    Le module ``reportlab`` est importé dynamiquement au moment de l'appel afin
    d'éviter toute erreur d'importation si la bibliothèque n'est pas
    installée. Si ``reportlab`` n'est pas disponible, une ``RuntimeError`` est
    levée.
    """
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError(
            "La bibliothèque reportlab n'est pas disponible pour la génération de PDF."
        )
    # Importations reportlab spécifiques seulement si nécessaire
    from reportlab.lib.pagesizes import letter  # type: ignore
    from reportlab.pdfgen import canvas  # type: ignore

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter  # type: ignore
    # Titre
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, "Résumé du portefeuille de projets")
    c.setFont("Helvetica", 10)
    y = height - 80
    # Calendrier des projets
    c.drawString(50, y, "Calendrier des projets :")
    y -= 15
    for _, row in schedule_df.iterrows():
        debut = row["date_debut"].strftime("%Y-%m-%d")
        fin = row["date_fin"].strftime("%Y-%m-%d")
        c.drawString(60, y, f"- {row['nom']} : début {debut}, fin {fin}")
        y -= 12
        if y < 100:
            c.showPage()
            y = height - 80
    # KPI global
    depassement_global = False
    for skill, series in aggr_load.items():
        capacite_max = capacity.get(skill, 0.0)
        seuil_cap = seuil * capacite_max
        # Arrondir les charges positives inférieures à 1
        series_display = [1.0 if (val > 0 and val < 1.0) else val for val in series]
        if any(val > seuil_cap for val in series_display):
            depassement_global = True
            break
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Statut :")
    y -= 15
    c.setFont("Helvetica", 12)
    statut = "Not on track ❌" if depassement_global else "On track ✅"
    c.drawString(60, y, statut)
    y -= 20
    # Aperçu de la charge
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Aperçu des charges (premiers mois) :")
    y -= 15
    c.setFont("Helvetica", 10)
    max_len = max(len(v) for v in aggr_load.values()) if aggr_load else 0
    max_months = min(max_len, 5)
    for skill, series in aggr_load.items():
        padded = series + [0.0] * (max_len - len(series))
        # Correction : si la charge est positive mais inférieure à 1, afficher 1 FTE
        display_vals = [1.0 if (val > 0 and val < 1.0) else val for val in padded]
        apercu = ", ".join(f"{display_vals[i]:.1f}" for i in range(max_months))
        c.drawString(60, y, f"{skill} : {apercu}")
        y -= 12
        if y < 50:
            c.showPage()
            y = height - 80
    c.showPage()
    c.save()
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# -----------------------------------------------------------------------------
# Interface Streamlit principale
# -----------------------------------------------------------------------------

def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    st.set_page_config(page_title="Planification de portefeuille semi‑conducteur", layout="wide")
    st.title("Planification dynamique de projets pour les semi‑conducteurs")
    st.write(
        """
        Cette application vous permet d'importer des données historiques de projets,
        de construire un modèle gaussien par complexité et de planifier de nouveaux
        projets selon un niveau de succès visé et des contraintes de capacité. Des
        fonctionnalités supplémentaires permettent de détecter les valeurs
        manquantes et les points atypiques, de calculer des valeurs optimales par
        classe de complexité, d'intégrer des projets déjà démarrés, et de générer
        un résumé PDF (si la bibliothèque reportlab est disponible).
        """
    )

    # Étape 1 : Import des données historiques
    st.sidebar.header("1. Importer les données historiques")
    file = st.sidebar.file_uploader("Choisissez un fichier CSV ou Excel", type=["csv", "xlsx"])
    if file is not None:
        hist_df = lire_donnees_historiques(file)
    else:
        hist_df = pd.DataFrame()

    # Affichage et contrôle des données historiques
    if not hist_df.empty:
        st.subheader("Données historiques chargées")
        st.dataframe(hist_df.head())
        st.write("Complexités normalisées détectées : ", sorted(hist_df["complexite"].unique().tolist()))
        # Contrôle des données (valeurs manquantes et points atypiques)
        st.subheader("Contrôle des données : valeurs manquantes et points atypiques")
        na_counts = hist_df.isna().sum()
        # Initialisation d'un masque pour les outliers
        numeric_cols = [c for c in ["duree", "effort", "revisions", "cout"] if c in hist_df.columns]
        outlier_flags = pd.DataFrame(index=hist_df.index)
        for col in numeric_cols:
            col_mean = hist_df[col].mean()
            col_std = hist_df[col].std(ddof=0) + 1e-6
            zscores = np.abs((hist_df[col] - col_mean) / col_std)
            outlier_flags[col] = zscores > 3
        outliers = outlier_flags.any(axis=1)
        # Messages utilisateur
        if na_counts.any():
            cols_na = [col for col, n in na_counts.items() if n > 0]
            st.warning(f"Valeurs manquantes détectées dans les colonnes : {', '.join(cols_na)}")
        else:
            st.success("Aucune valeur manquante détectée dans les colonnes principales.")
        if outliers.any():
            st.warning(f"Des points atypiques ont été détectés dans {int(outliers.sum())} lignes. Elles sont affichées ci‑dessous :")
            st.dataframe(hist_df.loc[outliers])
        else:
            st.success("Aucun point atypique détecté selon le critère du score Z.")
        # Suppression des outliers et des valeurs manquantes pour la modélisation
        if na_counts.any() or outliers.any():
            st.info(
                "Les lignes comportant des valeurs manquantes ou des points atypiques ont été supprimées du jeu de données pour la modélisation."
            )
        # On élimine les lignes contenant des valeurs NaN dans les colonnes principales et les lignes d'outliers
        hist_df = hist_df.loc[~outliers].dropna().reset_index(drop=True)
    else:
        st.info(
            "Aucune donnée historique chargée. Vous pouvez quand même tester l'application avec les valeurs par défaut."
        )

    # Calcul du modèle gaussien initial
    modele_df = construire_modele_gaussien(hist_df) if not hist_df.empty else pd.DataFrame()

    # Calcul des valeurs optimales par complexité
    valeurs_optimales_df = calculer_valeurs_optimales(hist_df) if not hist_df.empty else pd.DataFrame()

    # Remplacement des paramètres (moyenne et écart‑type) du modèle par les valeurs optimales si disponibles
    if not modele_df.empty and not valeurs_optimales_df.empty:
        for comp in modele_df.index:
            if comp in valeurs_optimales_df.index:
                # Mise à jour durée
                if "mean_duree" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "moyenne_duree"] = valeurs_optimales_df.at[comp, "mean_duree"]
                if "std_duree" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "ecart_duree"] = valeurs_optimales_df.at[comp, "std_duree"]
                # Mise à jour effort
                if "mean_effort" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "moyenne_effort"] = valeurs_optimales_df.at[comp, "mean_effort"]
                if "std_effort" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "ecart_effort"] = valeurs_optimales_df.at[comp, "std_effort"]
                # Révisions
                if "mean_revisions" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "moyenne_revisions"] = valeurs_optimales_df.at[comp, "mean_revisions"]
                if "std_revisions" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "ecart_revisions"] = valeurs_optimales_df.at[comp, "std_revisions"]
                # Coût
                if "mean_cout" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "moyenne_cout"] = valeurs_optimales_df.at[comp, "mean_cout"]
                if "std_cout" in valeurs_optimales_df.columns:
                    modele_df.at[comp, "ecart_cout"] = valeurs_optimales_df.at[comp, "std_cout"]

    # Afficher le modèle et les valeurs optimales
    if not modele_df.empty:
        st.subheader("Modèle gaussien par complexité")
        st.dataframe(modele_df)
    if not valeurs_optimales_df.empty:
        st.subheader("Valeurs optimales par classe de complexité")
        st.dataframe(valeurs_optimales_df)

    # Étape 2 : Définir la capacité et le seuil
    st.sidebar.header("2. Définir la capacité et le seuil")
    seuil = st.sidebar.slider(
        "Seuil d'utilisation maximale (fraction de la capacité)",
        0.5,
        1.0,
        0.8,
        0.05,
    )
    st.sidebar.markdown("Capacité mensuelle par compétence (FTE)")
    default_caps = {"DV": 10.0, "PD": 8.0, "DFT": 5.0, "PSV": 6.0, "Test": 4.0}
    capacity: Dict[str, float] = {}
    for skill, val in default_caps.items():
        capacity[skill] = st.sidebar.number_input(
            f"{skill}",
            min_value=0.0,
            value=val,
            step=1.0,
        )

    # Étape 3 : Ajouter des projets à simuler
    st.sidebar.header("3. Ajouter des projets à simuler")
    nb_projects = st.sidebar.number_input(
        "Nombre de projets", min_value=1, max_value=10, value=1, step=1
    )
    nouveaux_projets: List[Dict[str, object]] = []
    liste_complexites = list(modele_df.index) if not modele_df.empty else ["1st-in-family", "innovative", "follower"]
    for i in range(int(nb_projects)):
        st.sidebar.subheader(f"Projet {i + 1}")
        nom = st.sidebar.text_input(f"Nom du projet {i + 1}", value=f"Projet {i + 1}")
        complexite = st.sidebar.selectbox(
            f"Complexité {i + 1}", liste_complexites, index=0, key=f"complexite_{i}"
        )
        cible = st.sidebar.slider(
            f"Succès visé (%) {i + 1}",
            50,
            99,
            80,
            1,
            key=f"succes_{i}",
        )
        # Estimation initiale selon le modèle mis à jour
        duree_estimee, effort_estime = determiner_parametres_projet(complexite, cible, modele_df)
        # Projet déjà démarré ?
        deja_demarre = st.sidebar.checkbox(
            f"Projet {i + 1} déjà démarré ?", value=False, key=f"started_{i}"
        )
        mois_realises = 0
        if deja_demarre:
            mois_realises = st.sidebar.number_input(
                f"Mois déjà réalisés pour le projet {i + 1}",
                min_value=0,
                max_value=int(max(duree_estimee, 1)),
                value=0,
                step=1,
                key=f"mois_realises_{i}",
            )
        # Ajustement de la durée et de l'effort restants
        if deja_demarre and duree_estimee > 0:
            duree_restante = max(duree_estimee - mois_realises, 1.0)
            ratio = duree_restante / duree_estimee
            effort_estime = max(effort_estime * ratio, 0.0)
            duree_estimee = duree_restante
        else:
            mois_realises = 0
        nouveaux_projets.append({
            "nom": nom,
            "complexite": complexite,
            "duree": duree_estimee,
            "effort": effort_estime,
            "probabilite_succes": cible / 100.0,
            "mois_realises": mois_realises,
        })

    # Séparation de l'espace en deux colonnes : planification et simulation Monte Carlo
    col1, col2 = st.columns(2)

    # Colonne 1 : planification
    with col1:
        if st.button("Lancer la planification"):
            schedule_df, aggr_load = planifier_portefeuille(nouveaux_projets, capacity, seuil)
            if schedule_df.empty:
                st.warning("La planification n'a pas pu être calculée. Vérifiez vos paramètres.")
            else:
                st.subheader("Calendrier des projets")
                # Conversion des indices en dates à partir d'aujourd'hui (date courante)
                base_date = pd.to_datetime("today").normalize()
                # Convertir les indices en dates si le projet est planifié (mois_debut non nul)
                def to_date(month):
                    if month is None or pd.isna(month):
                        return pd.NaT
                    try:
                        return base_date + pd.DateOffset(months=int(month))
                    except Exception:
                        return pd.NaT
                schedule_df["date_debut"] = schedule_df["mois_debut"].apply(to_date)
                schedule_df["date_fin"] = schedule_df["mois_fin"].apply(to_date)
                # Arrondir les valeurs d'effort à deux décimales pour un affichage plus lisible
                if "effort" in schedule_df.columns:
                    schedule_df["effort"] = schedule_df["effort"].round(2)
                st.dataframe(schedule_df)
                # Affichage des charges agrégées
                st.subheader("Charge agrégée vs capacité")
                max_len = max(len(v) for v in aggr_load.values()) if aggr_load else 0
                if max_len > 0:
                    depassement_global = False
                    for skill, series in aggr_load.items():
                        padded = series + [0.0] * (max_len - len(series))
                        # Correction pour ne pas afficher des charges < 1 FTE lorsque la charge est positive
                        padded_display = [1.0 if (val > 0 and val < 1.0) else val for val in padded]
                        capacite_max = capacity.get(skill, 0.0)
                        seuil_cap = seuil * capacite_max
                        if any(val > seuil_cap for val in padded_display):
                            depassement_global = True
                        # Tracé du graphique
                        fig, ax = plt.subplots(figsize=(8, 4))
                        ax.plot(np.arange(max_len), padded_display, label=f"Charge {skill}", linewidth=2)
                        ax.axhline(y=capacite_max, color="green", linestyle="-", linewidth=2, label=f"Capacité {skill}")
                        ax.axhline(y=seuil_cap, color="red", linestyle="--", linewidth=2, label=f"Seuil {int(seuil*100)}% {skill}")
                        ax.set_title(f"Charge agrégée vs capacité — {skill}")
                        ax.set_xlabel("Mois")
                        ax.set_ylabel("FTE (Full Time Employees per month)")
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        st.pyplot(fig)
                    # Alerte & KPI
                    st.subheader("⚠️ Surveillance de charge")
                    if depassement_global:
                        st.error(f"⚠️ Surcharge détectée : certaines compétences dépassent {int(seuil*100)}% de la capacité")
                    else:
                        st.success("✅ Charge maîtrisée : aucune surcharge détectée")
                    # Note : La section KPI a été retirée à la demande de l'utilisateur.
                    # Génération du résumé PDF
                    st.subheader("📝 Génération d'un résumé PDF")
                    if REPORTLAB_AVAILABLE:
                        if st.button("Télécharger le résumé PDF"):
                            try:
                                pdf_bytes = generer_resume_pdf(schedule_df, aggr_load, capacity, seuil)
                                st.download_button(
                                    label="Télécharger le PDF",
                                    data=pdf_bytes,
                                    file_name="resume_projets.pdf",
                                    mime="application/pdf",
                                )
                            except Exception as err:
                                st.error(f"Erreur lors de la génération du PDF : {err}")
                    else:
                        st.info(
                            "La génération de PDF requiert la bibliothèque reportlab. Veuillez l'installer "
                            "(ex. : pip install reportlab) pour activer cette fonctionnalité."
                        )

    # Colonne 2 : simulation Monte Carlo
    with col2:
        st.subheader("Simulation Monte Carlo")
        complexite_mc = st.selectbox("Complexité à simuler", liste_complexites, key="mc_complexite")
        nb_mc = st.number_input(
            "Nombre d'itérations Monte Carlo", min_value=100, max_value=20000, value=1000, step=100
        )
        if st.button("Lancer Monte Carlo"):
            df_mc = simuler_monte_carlo(modele_df, complexite_mc, int(nb_mc))
            if df_mc.empty:
                st.warning("Simulation impossible pour cette complexité.")
            else:
                st.dataframe(df_mc.describe())
                st.subheader("Histogrammes")
                colonnes_hist = ["duree", "effort", "revisions", "cout"]
                for col in colonnes_hist:
                    if col in df_mc.columns:
                        fig, ax = plt.subplots()
                        ax.hist(df_mc[col], bins=30, edgecolor="black")
                        ax.set_title(f"Distribution simulée de {col}")
                        ax.set_xlabel(col.capitalize())
                        ax.set_ylabel("Fréquence")
                        st.pyplot(fig)
                st.subheader("Analyse de sensibilité")
                sens_df = analyser_sensibilite(df_mc)
                st.dataframe(sens_df)


if __name__ == "__main__":
    main()