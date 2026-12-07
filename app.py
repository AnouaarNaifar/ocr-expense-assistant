"""Dashboard de dépenses interactif (étape 5) - Streamlit.

Lancer :  streamlit run app.py   (nécessite data/expenses.db -> `python src/build_db.py`)

Tous les tickets forment UN seul jeu. Les filtres (dates, poste, catégorie) recalculent les
graphiques en direct ; un nouveau ticket inséré dans la base apparaît au rechargement (le cache
est indexé sur la date de modification du fichier .db). Un bouton exporte un rapport PDF filtré.
"""
import io
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import reports as R          # noqa: E402
import report_charts as C    # noqa: E402
from report_pdf import construire_pdf  # noqa: E402

st.set_page_config(page_title="Dépenses - Dashboard", page_icon="💸", layout="wide")


@st.cache_data(show_spinner=False)
def _charger(_mtime):
    """DataFrame complet. `_mtime` (date de modif du .db) sert de clé de cache :
    reconstruire la base (nouveau ticket) change _mtime -> le cache se régénère."""
    return R.charger()


def _mtime():
    return os.path.getmtime(R.DB_PATH) if R.DB_PATH.exists() else 0


# --------------------------------------------------------------------------- #
# Chargement + garde
# --------------------------------------------------------------------------- #
if not R.DB_PATH.exists():
    st.error("Base introuvable. Lance d'abord :  `python src/build_db.py`")
    st.stop()

df_all = _charger(_mtime())
opt = R.options(df_all)

# --------------------------------------------------------------------------- #
# Barre latérale : filtres
# --------------------------------------------------------------------------- #
st.sidebar.title("Filtres")

if st.sidebar.button("🔄 Rafraîchir (après ajout de ticket)"):
    st.cache_data.clear()
    st.rerun()

plage = st.sidebar.date_input(
    "Période",
    value=(opt["date_min"], opt["date_max"]),
    min_value=opt["date_min"], max_value=opt["date_max"],
)
# date_input peut renvoyer 1 date tant que la 2e n'est pas choisie
if isinstance(plage, (list, tuple)) and len(plage) == 2:
    date_debut, date_fin = plage
else:
    date_debut, date_fin = opt["date_min"], opt["date_max"]

cats_sel = st.sidebar.multiselect("Catégories", opt["categories"], default=[])

# Sous-catégories proposées = celles des catégories sélectionnées (sinon toutes)
sous_dispo = sorted({
    s for c in (cats_sel or opt["categories"]) for s in opt["sous_par_categorie"].get(c, [])
})
sous_sel = st.sidebar.multiselect("Sous-catégories", sous_dispo, default=[])

# --------------------------------------------------------------------------- #
# Application des filtres
# --------------------------------------------------------------------------- #
df = R.filtrer(df_all, date_debut, date_fin, cats_sel, sous_sel)

filtres_txt = " · ".join(filter(None, [
    f"Période : {date_debut} → {date_fin}",
    f"Catégories : {', '.join(cats_sel)}" if cats_sel else "Toutes catégories",
    f"Sous-catégories : {', '.join(sous_sel)}" if sous_sel else None,
]))

st.title("💸 Dashboard de dépenses")
st.caption(filtres_txt + "  ·  montants en TND")

# --------------------------------------------------------------------------- #
# Ajouter un ticket : photo (webcam) ou fichier image -> pipeline OCR/LLM -> base
# --------------------------------------------------------------------------- #
with st.expander("➕ Ajouter un ticket (photo ou fichier image)"):
    st.caption("L'image passe par l'OCR vision + l'extraction LLM, puis le ticket est ajouté "
               "à la base et les graphiques se mettent à jour. (Nécessite Ollama lancé.)")
    mode = st.radio("Source", ["Fichier", "Photo (webcam)"], horizontal=True)
    img_file = (st.file_uploader("Image du ticket", type=["png", "jpg", "jpeg", "webp"])
                if mode == "Fichier" else st.camera_input("Photographier le ticket"))

    col_d, col_c, col_m = st.columns(3)
    d_ticket = col_d.date_input("Date du ticket", value=opt["date_max"])
    devise_in = col_c.selectbox("Devise d'origine", ["TND", "EUR", "USD", "GBP", "MAD", "IDR"])
    magasin_in = col_m.text_input("Magasin (optionnel)", "")

    if img_file is not None:
        st.image(img_file, caption="Ticket à analyser", width=260)
    if st.button("🔍 Analyser et ajouter", disabled=img_file is None):
        from PIL import Image
        from ingest import ajouter_ticket
        try:
            with st.spinner("Analyse du ticket (OCR + extraction + classification)…"):
                image = Image.open(io.BytesIO(img_file.getvalue()))
                res = ajouter_ticket(image, devise=devise_in,
                                     date_ticket=str(d_ticket),
                                     magasin=magasin_in or None)
            st.success(f"Ticket ajouté : {res['articles']} article(s), "
                       f"total {res['total_tnd']:,.0f} TND.".replace(",", " "))
            if res.get("ocr_anomaly"):
                st.warning("Anomalie OCR détectée sur ce ticket - vérifie le résultat.")
            st.cache_data.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Échec de l'analyse : {e}\n\nVérifie qu'Ollama tourne "
                     "(`ollama serve`) avec les modèles qwen2.5vl:7b et qwen3.")

# --------------------------------------------------------------------------- #
# Q&A : question en langage naturel -> RAG + SQL (qwen3) -> réponse
# --------------------------------------------------------------------------- #
with st.expander("💬 Poser une question sur tes dépenses"):
    st.caption("Question en langage naturel → récupération (RAG) + génération SQL (qwen3) → "
               "réponse. La base entière est interrogée (indépendant des filtres). "
               "(Nécessite Ollama lancé.)")
    question = st.text_input("Ta question",
                             placeholder="Ex. : Combien j'ai dépensé en Alimentation en 2026 ?")
    if st.button("Répondre", disabled=not question):
        from qa import repondre
        with st.spinner("Récupération + génération SQL + réponse…"):
            res = repondre(question)
        if res["erreur"]:
            st.error(f"Impossible de répondre : {res['erreur']}\n\n"
                     "Vérifie qu'Ollama tourne (`ollama serve`) avec le modèle qwen3.")
            if res["sql"]:
                st.code(res["sql"], language="sql")
        else:
            st.success(res["reponse"])
            if res["resultat"] is not None and not res["resultat"].empty:
                st.dataframe(res["resultat"], width="stretch", hide_index=True)
            st.code(res["sql"], language="sql")
            st.caption(f"Récupération RAG : {res['methode_rag']}  ·  "
                       f"catégories ciblées : {', '.join(sc for sc, _ in res['categories'][:5])}")

if df.empty:
    st.warning("Aucun article ne correspond à ces filtres.")
    st.stop()

# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
k = R.kpis(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Dépense totale", C._tnd(k["total"]))
c2.metric("Tickets", k["n_tickets"])
c3.metric("Articles", k["n_articles"])
c4.metric("Panier moyen", C._tnd(k["panier_moyen"]))

# --------------------------------------------------------------------------- #
# Bouton export PDF (rapport filtré)
# --------------------------------------------------------------------------- #
st.download_button(
    "📄 Exporter le rapport (PDF)",
    data=construire_pdf(df, filtres_txt),
    file_name="rapport_depenses.pdf",
    mime="application/pdf",
    type="primary",
)

st.divider()

# --------------------------------------------------------------------------- #
# Graphiques (se recalculent à chaque changement de filtre)
# --------------------------------------------------------------------------- #
g1, g2 = st.columns(2)
with g1:
    st.pyplot(C.fig_par_mois(R.par_mois(df)), clear_figure=True)
with g2:
    st.pyplot(C.fig_par_categorie(R.par_categorie(df)), clear_figure=True)

g3, g4 = st.columns(2)
with g3:
    st.pyplot(C.fig_par_sous_categorie(R.par_sous_categorie(df, 10)), clear_figure=True)
with g4:
    st.pyplot(C.fig_top_articles(R.top_articles(df, 10)), clear_figure=True)
