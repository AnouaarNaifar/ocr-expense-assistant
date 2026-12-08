"""Dashboard de dépenses interactif (étape 5) - Streamlit.

Lancer :  streamlit run app.py   (nécessite data/expenses.db -> `python src/build_db.py`)

Tous les tickets forment UN seul jeu. Les filtres (dates, catégorie, sous-catégorie) recalculent
les graphiques en direct ; un nouveau ticket inséré dans la base apparaît au rechargement (cache
indexé sur la date de modification du .db). Boutons : export PDF, ajout de ticket, Q&A.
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

st.set_page_config(page_title="Dépenses · Dashboard", page_icon="💸", layout="wide")

# --------------------------------------------------------------------------- #
# Style (CSS de finition) - cohérent avec la palette des graphiques
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
  :root { --accent:#2a78d6; --ink:#141414; --ink2:#52514e; --line:#e5e4de; --card:#ffffff; }
  #MainMenu, footer {visibility:hidden;}
  .block-container {padding-top:2.2rem; padding-bottom:3rem; max-width:1300px;}
  [data-testid="stSidebar"] {background:#f7f6f2; border-right:1px solid var(--line);}

  /* En-tête */
  .app-header {background:linear-gradient(100deg,#2a78d6 0%,#1c5cab 100%);
    color:#fff; border-radius:16px; padding:20px 26px; margin-bottom:18px;
    box-shadow:0 6px 20px rgba(42,120,214,.18);}
  .app-header h1 {margin:0; font-size:1.7rem; font-weight:700; color:#fff;}
  .app-header p {margin:.3rem 0 0; font-size:.92rem; color:#eaf2fd;}

  /* Cartes KPI */
  .kpi {background:var(--card); border:1px solid var(--line); border-radius:14px;
    padding:16px 18px; box-shadow:0 1px 3px rgba(16,24,40,.04); height:100%;}
  .kpi .val {font-size:1.55rem; font-weight:700; color:var(--ink); line-height:1.1;}
  .kpi .lab {font-size:.82rem; color:var(--ink2); margin-top:4px; letter-spacing:.02em;}
  .kpi .bar {height:3px; width:34px; border-radius:3px; background:var(--accent); margin-bottom:10px;}

  /* Titres de section */
  .sec {font-size:1.05rem; font-weight:700; color:var(--ink); margin:6px 0 2px;}

  /* Panneaux graphiques / expanders */
  [data-testid="stExpander"] details {border:1px solid var(--line); border-radius:12px;
    background:var(--card);}
  div[data-testid="stImage"] img {border-radius:10px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _charger(_mtime):
    """DataFrame complet. `_mtime` (date de modif du .db) = clé de cache :
    reconstruire la base (nouveau ticket) change _mtime -> le cache se régénère."""
    return R.charger()


def _mtime():
    return os.path.getmtime(R.DB_PATH) if R.DB_PATH.exists() else 0


def _kpi(col, label, value):
    col.markdown(
        f'<div class="kpi"><div class="bar"></div>'
        f'<div class="val">{value}</div><div class="lab">{label}</div></div>',
        unsafe_allow_html=True,
    )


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
st.sidebar.markdown("### 🎛️ Filtres")

plage = st.sidebar.date_input(
    "Période",
    value=(opt["date_min"], opt["date_max"]),
    min_value=opt["date_min"], max_value=opt["date_max"],
)
if isinstance(plage, (list, tuple)) and len(plage) == 2:
    date_debut, date_fin = plage
else:
    date_debut, date_fin = opt["date_min"], opt["date_max"]

cats_sel = st.sidebar.multiselect("Catégories", opt["categories"], default=[])
sous_dispo = sorted({
    s for c in (cats_sel or opt["categories"]) for s in opt["sous_par_categorie"].get(c, [])
})
sous_sel = st.sidebar.multiselect("Sous-catégories", sous_dispo, default=[])

st.sidebar.divider()
if st.sidebar.button("🔄 Rafraîchir", use_container_width=True,
                     help="Après l'ajout d'un ticket"):
    st.cache_data.clear()
    st.rerun()

# --------------------------------------------------------------------------- #
# Application des filtres
# --------------------------------------------------------------------------- #
df = R.filtrer(df_all, date_debut, date_fin, cats_sel, sous_sel)

filtres_txt = " · ".join(filter(None, [
    f"Période : {date_debut} → {date_fin}",
    f"Catégories : {', '.join(cats_sel)}" if cats_sel else "Toutes catégories",
    f"Sous-catégories : {', '.join(sous_sel)}" if sous_sel else None,
]))

# --------------------------------------------------------------------------- #
# En-tête
# --------------------------------------------------------------------------- #
st.markdown(
    f'<div class="app-header"><h1>💸 Dashboard de dépenses</h1>'
    f'<p>{filtres_txt} · montants en TND</p></div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# KPIs + export + graphiques (si des données correspondent aux filtres)
# --------------------------------------------------------------------------- #
if df.empty:
    st.warning("Aucun article ne correspond à ces filtres.")
else:
    k = R.kpis(df)
    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "Dépense totale", C._tnd(k["total"]))
    _kpi(c2, "Tickets", f'{k["n_tickets"]}')
    _kpi(c3, "Articles", f'{k["n_articles"]}')
    _kpi(c4, "Panier moyen", C._tnd(k["panier_moyen"]))

    st.write("")
    st.download_button(
        "📄 Exporter le rapport (PDF)",
        data=construire_pdf(df, filtres_txt),
        file_name="rapport_depenses.pdf",
        mime="application/pdf", type="primary",
    )

    st.markdown('<div class="sec">Vue d\'ensemble</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    with g1.container(border=True):
        st.pyplot(C.fig_par_mois(R.par_mois(df)), clear_figure=True)
    with g2.container(border=True):
        st.pyplot(C.fig_par_categorie(R.par_categorie(df)), clear_figure=True)

    st.markdown('<div class="sec">Détail</div>', unsafe_allow_html=True)
    g3, g4 = st.columns(2)
    with g3.container(border=True):
        st.pyplot(C.fig_par_sous_categorie(R.par_sous_categorie(df, 10)), clear_figure=True)
    with g4.container(border=True):
        st.pyplot(C.fig_top_articles(R.top_articles(df, 10)), clear_figure=True)

# --------------------------------------------------------------------------- #
# Outils : ajout de ticket + Q&A (toujours disponibles)
# --------------------------------------------------------------------------- #
st.divider()
st.markdown('<div class="sec">🧰 Outils</div>', unsafe_allow_html=True)
t_add, t_qa = st.tabs(["➕ Ajouter un ticket", "💬 Poser une question"])

with t_add:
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
    if st.button("🔍 Analyser et ajouter", disabled=img_file is None, type="primary"):
        from PIL import Image
        from ingest import ajouter_ticket
        try:
            with st.spinner("Analyse du ticket (OCR + extraction + classification)…"):
                image = Image.open(io.BytesIO(img_file.getvalue()))
                res = ajouter_ticket(image, devise=devise_in,
                                     date_ticket=str(d_ticket), magasin=magasin_in or None)
            st.success(f"Ticket ajouté : {res['articles']} article(s), "
                       f"total {res['total_tnd']:,.0f} TND.".replace(",", " "))
            if res.get("ocr_anomaly"):
                st.warning("Anomalie OCR détectée sur ce ticket - vérifie le résultat.")
            st.cache_data.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Échec de l'analyse : {e}\n\nVérifie qu'Ollama tourne "
                     "(`ollama serve`) avec les modèles qwen2.5vl:7b et qwen3.")

with t_qa:
    st.caption("Question en langage naturel → récupération (RAG) + génération SQL (qwen3) → "
               "réponse. La base entière est interrogée (indépendant des filtres). "
               "(Nécessite Ollama lancé.)")
    question = st.text_input("Ta question",
                             placeholder="Ex. : Combien j'ai dépensé en Alimentation en 2026 ?")
    if st.button("Répondre", disabled=not question, type="primary"):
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
