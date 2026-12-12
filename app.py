import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
st.set_page_config(page_title="ACV – Développement web avec/sans IA", layout="wide")

st.title("ACV – Développement d'une application web avec/sans IA")
st.markdown(
    "Dashboard interactif pour comparer les impacts climatiques (PRG) et "
    "énergétiques (énergie primaire) de deux scénarios de développement."
)

# ============================================================
# PARAMÈTRES DANS LA BARRE LATÉRALE
# ============================================================
st.sidebar.header("Paramètres du scénario avec IA")

g = st.sidebar.slider(
    "Gain de temps g (%)", min_value=-25, max_value=50, value=25, step=5
) / 100.0

modele = st.sidebar.selectbox(
    "Modèle d'IA (inférence)",
    ["GPT-4.1 nano", "GPT-4o (mars 2025)", "Claude 3.7 Sonnet"],
    index=1,
)

# Valeurs S4 (Wh/appel) selon le modèle
VALEURS_S4 = {
    "GPT-4.1 nano": {"court": 0.207, "moyen": 0.575},
    "GPT-4o (mars 2025)": {"court": 0.423, "moyen": 1.215},
    "Claude 3.7 Sonnet": {"court": 0.950, "moyen": 2.989},
}
wh_court = VALEURS_S4[modele]["court"]
wh_moyen = VALEURS_S4[modele]["moyen"]

nb_appels_courts = st.sidebar.number_input(
    "Appels courts", min_value=0, max_value=1000, value=200, step=10
)
nb_appels_moyens = st.sidebar.number_input(
    "Appels moyens", min_value=0, max_value=1000, value=100, step=10
)

tokens_vie_modele = st.sidebar.selectbox(
    "Tokens servis sur la vie du modèle",
    [10_000_000_000, 100_000_000_000, 1_000_000_000_000],
    index=1,
    format_func=lambda x: f"{x:,} tokens".replace(",", " "),
)

st.sidebar.header("Paramètres PC")
puissance_pc = st.sidebar.number_input("Puissance PC (W)", value=30, step=5)
duree_vie_pc_ans = st.sidebar.number_input("Durée de vie PC (ans)", value=5, step=1)
heures_an = st.sidebar.number_input("Heures par an", value=1500, step=100)

st.sidebar.header("Paramètres web (scénario avec IA)")
nb_recherches_ia = st.sidebar.number_input("Recherches web", value=300, step=50)
nb_pages_ia = st.sidebar.number_input("Pages documentation", value=600, step=50)
volume_reseau_ia = st.sidebar.number_input("Volume réseau (Go)", value=4.5, step=0.5)

st.sidebar.header("Paramètres web (scénario sans IA)")
nb_recherches_sans = st.sidebar.number_input("Recherches web", value=800, step=50)
nb_pages_sans = st.sidebar.number_input("Pages documentation", value=1200, step=50)
volume_reseau_sans = st.sidebar.number_input("Volume réseau (Go)", value=8.0, step=0.5)

# ============================================================
# CONSTANTES (fiche sources)
# ============================================================
NB_DEVELOPPEURS = 5
HEURES_SANS_IA_PAR_DEV = 200
NB_PC = 5

FAB_PC_KGCO2E = 181
FAB_PC_MJ = 3543
FE_CLIMAT_PC = 0.050
FE_PRIMAIRE_PC = 9.3135
FE_CLIMAT_DISTANT = 0.400
FE_PRIMAIRE_DISTANT = 9.6884

TOKENS_PROJET = 280_000
GPU_H_ENTRAINEMENT_MODELE = 1_000_000
PUISSANCE_GPU_ENTRAINEMENT_KW = 0.400
PUISSANCE_GPU_INFERENCE_KW = 0.125
SURCONSOMMATION_SERVEUR = 0.30
PUE = 1.2
KGCO2E_GPU_H = 0.00479 + 0.000508 + 0.000083
PART_MATERIEL_HOTE = 0.50
EMPREINTE_PRODUCTION_DC_KGCO2E = 4_914_000
PUISSANCE_IT_DC_KW = 5_000
DUREE_VIE_DC_H = 20 * 8760
TAUX_OCCUPATION_DC = 0.70

# ============================================================
# FONCTION DE CALCUL
# ============================================================
def calculer_scenario(
    g, avec_ia,
    wh_court, wh_moyen, nb_courts, nb_moyens, tokens_vie,
    puissance_pc, duree_vie_pc_h,
    nb_recherches, nb_pages, volume_reseau,
):
    heures_par_dev = HEURES_SANS_IA_PAR_DEV * (1 - g)
    heures_equipe = NB_DEVELOPPEURS * heures_par_dev

    # PC fabrication
    part_vie = heures_par_dev / duree_vie_pc_h
    pc_fab_climat = NB_PC * part_vie * FAB_PC_KGCO2E
    pc_fab_primaire = NB_PC * part_vie * FAB_PC_MJ

    # PC utilisation
    pc_kwh = NB_PC * puissance_pc * heures_par_dev / 1000
    pc_util_climat = pc_kwh * FE_CLIMAT_PC
    pc_util_primaire = pc_kwh * FE_PRIMAIRE_PC

    # Services web
    recherche_kwh = (nb_recherches * 0.30) / 1000
    doc_kwh = (nb_pages * 0.10) / 1000
    reseau_kwh = volume_reseau * 0.010

    recherche_climat = recherche_kwh * FE_CLIMAT_DISTANT
    recherche_primaire = recherche_kwh * FE_PRIMAIRE_DISTANT
    doc_climat = doc_kwh * FE_CLIMAT_DISTANT
    doc_primaire = doc_kwh * FE_PRIMAIRE_DISTANT
    reseau_climat = reseau_kwh * FE_CLIMAT_DISTANT
    reseau_primaire = reseau_kwh * FE_PRIMAIRE_DISTANT

    if avec_ia:
        ia_wh = nb_courts * wh_court + nb_moyens * wh_moyen
        ia_kwh = ia_wh / 1000
        gpu_h_inf = ia_kwh / (PUISSANCE_GPU_INFERENCE_KW * (1 + SURCONSOMMATION_SERVEUR) * PUE)

        part_entr = TOKENS_PROJET / tokens_vie
        gpu_h_entr = GPU_H_ENTRAINEMENT_MODELE * part_entr

        entr_fab_climat = gpu_h_entr * KGCO2E_GPU_H
        inf_fab_climat = gpu_h_inf * KGCO2E_GPU_H
        hotes_fab_climat = inf_fab_climat * PART_MATERIEL_HOTE
        mat_ia_fab_climat = inf_fab_climat + hotes_fab_climat

        entr_kwh_total = gpu_h_entr * PUISSANCE_GPU_ENTRAINEMENT_KW * (1 + SURCONSOMMATION_SERVEUR) * PUE
        it_inf_kwh = ia_kwh / PUE
        it_entr_kwh = entr_kwh_total / PUE
        it_total_kwh = it_inf_kwh + it_entr_kwh

        denom_dc = PUISSANCE_IT_DC_KW * DUREE_VIE_DC_H * TAUX_OCCUPATION_DC
        dc_fab_climat = EMPREINTE_PRODUCTION_DC_KGCO2E * it_total_kwh / denom_dc

        entr_util_climat = it_entr_kwh * FE_CLIMAT_DISTANT
        entr_util_primaire = it_entr_kwh * FE_PRIMAIRE_DISTANT
        inf_util_climat = it_inf_kwh * FE_CLIMAT_DISTANT
        inf_util_primaire = it_inf_kwh * FE_PRIMAIRE_DISTANT

        dc_usage_kwh = (ia_kwh - it_inf_kwh) + (entr_kwh_total - it_entr_kwh)
        dc_usage_climat = dc_usage_kwh * FE_CLIMAT_DISTANT
        dc_usage_primaire = dc_usage_kwh * FE_PRIMAIRE_DISTANT
    else:
        entr_fab_climat = mat_ia_fab_climat = dc_fab_climat = 0
        entr_util_climat = entr_util_primaire = 0
        inf_util_climat = inf_util_primaire = 0
        dc_usage_climat = dc_usage_primaire = 0
        gpu_h_entr = gpu_h_inf = 0

    postes = [
        ("Fabrication PC", pc_fab_climat, pc_fab_primaire),
        ("Utilisation PC", pc_util_climat, pc_util_primaire),
        ("Entraînement IA – fabrication GPU", entr_fab_climat, None),
        ("Entraînement IA – électricité", entr_util_climat, entr_util_primaire),
        ("Matériel IA – fabrication GPU + hôtes", mat_ia_fab_climat, None),
        ("Inférence IA – électricité", inf_util_climat, inf_util_primaire),
        ("Construction centre de données", dc_fab_climat, None),
        ("Surcoût PUE", dc_usage_climat, dc_usage_primaire),
        ("Recherches web", recherche_climat, recherche_primaire),
        ("Documentation", doc_climat, doc_primaire),
        ("Réseau", reseau_climat, reseau_primaire),
    ]

    total_climat = sum(x[1] for x in postes)
    total_primaire = sum(x[2] for x in postes if x[2] is not None)

    return {
        "postes": postes,
        "total_climat": total_climat,
        "total_primaire": total_primaire,
        "heures_equipe": heures_equipe,
        "gpu_h_entr": gpu_h_entr,
        "gpu_h_inf": gpu_h_inf,
    }

# ============================================================
# CALCULS
# ============================================================
duree_vie_pc_h = duree_vie_pc_ans * heures_an

res_sans = calculer_scenario(
    g=0, avec_ia=False,
    wh_court=wh_court, wh_moyen=wh_moyen,
    nb_courts=0, nb_moyens=0, tokens_vie=tokens_vie_modele,
    puissance_pc=puissance_pc, duree_vie_pc_h=duree_vie_pc_h,
    nb_recherches=nb_recherches_sans, nb_pages=nb_pages_sans,
    volume_reseau=volume_reseau_sans,
)

res_avec = calculer_scenario(
    g=g, avec_ia=True,
    wh_court=wh_court, wh_moyen=wh_moyen,
    nb_courts=nb_appels_courts, nb_moyens=nb_appels_moyens,
    tokens_vie=tokens_vie_modele,
    puissance_pc=puissance_pc, duree_vie_pc_h=duree_vie_pc_h,
    nb_recherches=nb_recherches_ia, nb_pages=nb_pages_ia,
    volume_reseau=volume_reseau_ia,
)

# ============================================================
# AFFICHAGE DES INDICATEURS CLÉS
# ============================================================
col1, col2, col3 = st.columns(3)
col1.metric("PRG sans IA", f"{res_sans['total_climat']:.3f} kg CO₂e")
col2.metric("PRG avec IA", f"{res_avec['total_climat']:.3f} kg CO₂e",
            delta=f"{(res_avec['total_climat'] - res_sans['total_climat']):.3f}")
col3.metric("Écart", f"{(res_avec['total_climat'] / res_sans['total_climat'] - 1) * 100:.1f} %")

col1, col2, col3 = st.columns(3)
col1.metric("Énergie primaire sans IA", f"{res_sans['total_primaire']:.1f} MJ")
col2.metric("Énergie primaire avec IA", f"{res_avec['total_primaire']:.1f} MJ",
            delta=f"{(res_avec['total_primaire'] - res_sans['total_primaire']):.1f}")
col3.metric("Écart", f"{(res_avec['total_primaire'] / res_sans['total_primaire'] - 1) * 100:.1f} %")



# ============================================================
# TABLEAU COMPARATIF
# ============================================================
st.subheader("Détail par poste")
noms = [p[0] for p in res_sans["postes"]]
df = pd.DataFrame({
    "Poste": noms,
    "PRG sans IA (kg CO₂e)": [p[1] for p in res_sans["postes"]],
    "PRG avec IA (kg CO₂e)": [p[1] for p in res_avec["postes"]],
    "Primaire sans IA (MJ)": [p[2] if p[2] is not None else np.nan for p in res_sans["postes"]],
    "Primaire avec IA (MJ)": [p[2] if p[2] is not None else np.nan for p in res_avec["postes"]],
})
st.dataframe(df.style.format(precision=3, na_rep="ND"), use_container_width=True)

# Export CSV
csv = df.to_csv(index=False).encode("utf-8")
st.download_button("Télécharger le tableau (CSV)", csv, "resultats_acv.csv", "text/csv")

