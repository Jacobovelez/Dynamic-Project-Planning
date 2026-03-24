"""
Application Streamlit pour le pilotage de portefeuilles de projets semi-conducteurs.

Version finale :
- lecture Excel/CSV avec harmonisation automatique des colonnes ;
- normalisation robuste des valeurs de complexité (majuscules/minuscules) ;
- construction d'un modèle gaussien par complexité ;
- estimation durée/effort selon un niveau de succès cible ;
- planification simple de portefeuille sous contrainte de capacité ;
- simulation Monte Carlo ;
- analyse de sensibilité.
"""

import io
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import streamlit as st


# -----------------------------------------------------------------------------
# Lecture et nettoyage des données historiques
# -----------------------------------------------------------------------------

def _clean_text(text: str) -> str:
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


def lire_donnees_historiques(file_buffer: io.BytesIO) -> pd.DataFrame:
    """Lit un fichier CSV ou Excel et harmonise les colonnes."""
    try:
        df = pd.read_csv(file_buffer)
    except Exception:
        try:
            df = pd.read_excel(file_buffer)
        except Exception as exc:
            st.error(f"Impossible de lire le fichier : {exc}")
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

    # Garder seulement les colonnes utiles si elles existent
    colonnes_utiles = ["complexite", "duree", "effort", "revisions", "cout"]
    present_cols = [c for c in colonnes_utiles if c in df.columns]
    df = df[present_cols].copy()

    for col in ["complexite", "duree", "effort"]:
        if col not in df.columns:
            st.error(f"Colonne obligatoire absente : {col}")
            return pd.DataFrame()

    if "revisions" not in df.columns:
        df["revisions"] = 0.0
    if "cout" not in df.columns:
        df["cout"] = 0.0

    # Nettoyage de la complexité
    df["complexite"] = df["complexite"].astype(str).map(_normaliser_complexite)

    for col in ["duree", "effort", "revisions", "cout"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["complexite", "duree", "effort"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Modèle gaussien
# -----------------------------------------------------------------------------

def construire_modele_gaussien(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les statistiques gaussiennes par complexité."""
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
    if std <= 0 or np.isnan(std):
        return max(mean, 0.0)
    z = stats.norm.ppf(prob)
    return max(mean + z * std, 0.0)


def determiner_parametres_projet(complexite: str, cible_succes: float, modele: pd.DataFrame) -> Tuple[float, float]:
    """Estime durée et effort selon la complexité et le pourcentage de succès."""
    prob = cible_succes / 100.0
    complexite = _normaliser_complexite(complexite)

    if not modele.empty and complexite in modele.index:
        ligne = modele.loc[complexite]
        duree = quantile_gaussien(ligne["moyenne_duree"], ligne["ecart_duree"], prob)
        effort = quantile_gaussien(ligne["moyenne_effort"], ligne["ecart_effort"], prob)
        return duree, effort

    return 14.0, 12.0


# -----------------------------------------------------------------------------
# Profil de charge et planification
# -----------------------------------------------------------------------------

def creer_profil_charge(duree: float, effort: float) -> Dict[str, List[float]]:
    phase_defs = [
        ("pre", 0.5, ["DV", "PD", "DFT"]),
        ("fab", 0.3, ["PSV"]),
        ("post", 0.2, ["Test"]),
    ]

    skills_all = ["DV", "PD", "DFT", "PSV", "Test"]
    charges: Dict[str, List[float]] = {skill: [] for skill in skills_all}

    for _, proportion, skills in phase_defs:
        mois_phase = max(int(np.ceil(duree * proportion)), 1)
        effort_phase = effort * proportion
        charge_mensuelle_totale = effort_phase / mois_phase if mois_phase > 0 else 0.0

        for _ in range(mois_phase):
            for skill in skills_all:
                if skill in skills:
                    charges[skill].append(charge_mensuelle_totale / len(skills))
                else:
                    charges[skill].append(0.0)

    max_len = max(len(v) for v in charges.values())
    for skill in charges:
        charges[skill] = charges[skill][:max_len]

    return charges


def planifier_portefeuille(
    projets: List[Dict[str, object]],
    capacity: Dict[str, float],
    seuil: float,
) -> Tuple[pd.DataFrame, Dict[str, List[float]]]:
    """Calcule les créneaux de démarrage pour une liste de projets."""
    aggregate: Dict[str, List[float]] = {skill: [] for skill in capacity.keys()}
    records: List[Dict[str, object]] = []

    for proj in projets:
        profil = creer_profil_charge(float(proj["duree"]), float(proj["effort"]))
        start_month = 0
        done = False

        while not done:
            can_fit = True
            for skill, load_series in profil.items():
                for i, load in enumerate(load_series):
                    month_idx = start_month + i
                    while month_idx >= len(aggregate[skill]):
                        aggregate[skill].append(0.0)
                    if aggregate[skill][month_idx] + load > seuil * capacity.get(skill, 0.0):
                        can_fit = False
                        break
                if not can_fit:
                    break

            if can_fit:
                for skill, load_series in profil.items():
                    for i, load in enumerate(load_series):
                        month_idx = start_month + i
                        aggregate[skill][month_idx] += load

                records.append({
                    "nom": proj["nom"],
                    "mois_debut": start_month,
                    "mois_fin": start_month + len(next(iter(profil.values()))) - 1,
                    "duree": proj["duree"],
                    "effort": proj["effort"],
                    "probabilite_succes": proj.get("probabilite_succes", np.nan),
                    "complexite": proj.get("complexite"),
                })
                done = True
            else:
                start_month += 1

    return pd.DataFrame(records), aggregate


# -----------------------------------------------------------------------------
# Monte Carlo et sensibilité
# -----------------------------------------------------------------------------

def simuler_monte_carlo(modele_df: pd.DataFrame, complexite: str, n_simulations: int = 1000) -> pd.DataFrame:
    """Exécute une simulation Monte Carlo simple pour une complexité donnée."""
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

    correlations = {}
    for col in df_simulation.columns:
        if col != "duree":
            correlations[col] = df_simulation[col].corr(df_simulation["duree"])
    return pd.DataFrame.from_dict(correlations, orient="index", columns=["correlation"])


# -----------------------------------------------------------------------------
# Interface Streamlit
# -----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Planification de portefeuille semiconducteur", layout="wide")
    st.title("Planification dynamique de projets pour les semi-conducteurs")
    st.write(
        """
        Cette application vous permet d'importer des données historiques de projets,
        de construire un modèle gaussien par complexité, de normaliser correctement
        les catégories de complexité, puis de planifier de nouveaux projets selon un
        niveau de succès visé et des contraintes de capacité.
        """
    )

    st.sidebar.header("1. Importer les données historiques")
    file = st.sidebar.file_uploader("Choisissez un fichier CSV ou Excel", type=["csv", "xlsx"])

    if file is not None:
        hist_df = lire_donnees_historiques(file)
    else:
        hist_df = pd.DataFrame()

    if not hist_df.empty:
        st.subheader("Données historiques chargées")
        st.dataframe(hist_df.head())
        st.write("Complexités normalisées détectées :", sorted(hist_df["complexite"].unique().tolist()))
    else:
        st.info("Aucune donnée historique chargée. Vous pouvez quand même tester l'application avec les valeurs par défaut.")

    modele_df = construire_modele_gaussien(hist_df) if not hist_df.empty else pd.DataFrame()

    if not modele_df.empty:
        st.subheader("Modèle gaussien par complexité")
        st.dataframe(modele_df)

    st.sidebar.header("2. Définir la capacité et le seuil")
    seuil = st.sidebar.slider("Seuil d'utilisation maximale (fraction de la capacité)", 0.5, 1.0, 0.8, 0.05)

    st.sidebar.markdown("Capacité mensuelle par compétence (FTE)")
    default_caps = {"DV": 10.0, "PD": 8.0, "DFT": 5.0, "PSV": 6.0, "Test": 4.0}
    capacity: Dict[str, float] = {}
    for skill, val in default_caps.items():
        capacity[skill] = st.sidebar.number_input(f"{skill}", min_value=0.0, value=val, step=1.0)

    st.sidebar.header("3. Ajouter des projets à simuler")
    nb_projects = st.sidebar.number_input("Nombre de projets", min_value=1, max_value=10, value=1)
    nouveaux_projets: List[Dict[str, object]] = []

    liste_complexites = list(modele_df.index) if not modele_df.empty else ["1st-in-family", "innovative", "follower"]

    for i in range(nb_projects):
        st.sidebar.subheader(f"Projet {i + 1}")
        nom = st.sidebar.text_input(f"Nom du projet {i + 1}", value=f"Projet {i + 1}")
        complexite = st.sidebar.selectbox(f"Complexité {i + 1}", liste_complexites, index=0, key=f"complexite_{i}")
        cible = st.sidebar.slider(f"Succès visé (%) {i + 1}", 50, 99, 80, 1, key=f"succes_{i}")

        duree_estimee, effort_estime = determiner_parametres_projet(complexite, cible, modele_df)

        nouveaux_projets.append({
            "nom": nom,
            "complexite": complexite,
            "duree": duree_estimee,
            "effort": effort_estime,
            "probabilite_succes": cible / 100.0,
        })

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Lancer la planification"):
            schedule_df, aggr_load = planifier_portefeuille(nouveaux_projets, capacity, seuil)
            if schedule_df.empty:
                st.warning("La planification n'a pas pu être calculée. Vérifiez vos paramètres.")
            else:
                st.subheader("Calendrier des projets")
                base_date = pd.to_datetime("today").normalize()
                schedule_df["date_debut"] = schedule_df["mois_debut"].apply(lambda m: base_date + pd.DateOffset(months=int(m)))
                schedule_df["date_fin"] = schedule_df["mois_fin"].apply(lambda m: base_date + pd.DateOffset(months=int(m)))
                st.dataframe(schedule_df)

                st.subheader("Charge agrégée vs capacité")
                max_len = max(len(v) for v in aggr_load.values()) if aggr_load else 0
            if max_len > 0:
                depassement_global = False

                for skill, series in aggr_load.items():
                    padded = series + [0.0] * (max_len - len(series))

                    capacite_max = capacity[skill]
                    seuil_80 = seuil * capacite_max  # en pratique seuil = 0.8

                    # Détection surcharge
                    if any(val > seuil_80 for val in padded):
                        depassement_global = True

                    # Graphique individuel par compétence
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(np.arange(max_len), padded, label=f"Charge {skill}", linewidth=2)
                    ax.axhline(y=capacite_max, color="green", linestyle="-", linewidth=2, label=f"Capacité {skill}")
                    ax.axhline(y=seuil_80, color="red", linestyle="--", linewidth=2, label=f"Seuil 80% {skill}")

                    ax.set_title(f"Charge agrégée vs capacité — {skill}")
                    ax.set_xlabel("Mois")
                    ax.set_ylabel("FTE")
                    ax.legend()
                    ax.grid(True, alpha=0.3)

                    st.pyplot(fig)

                # Alerte automatique
                st.subheader("⚠️ Surveillance de charge")
                if depassement_global:
                    st.error("⚠️ Surcharge détectée : certaines compétences dépassent 80% de la capacité")
                else:
                    st.success("✅ Charge maîtrisée : aucune surcharge détectée")

                # KPI global
                st.subheader("📊 KPI Projet")
                if depassement_global:
                    st.metric("Statut", "Not on track ❌")
                else:
                    st.metric("Statut", "On track ✅")

    with col2:
        st.subheader("Simulation Monte Carlo")
        complexite_mc = st.selectbox("Complexité à simuler", liste_complexites, key="mc_complexite")
        nb_mc = st.number_input("Nombre d'itérations Monte Carlo", min_value=100, max_value=20000, value=1000, step=100)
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
