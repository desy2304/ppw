
import sys
from pathlib import Path

import streamlit as st

BASE = Path(__file__).resolve().parent

for folder in ["ko-sitasi-jurnal", "streamlit-pagerank"]:
    path = str(BASE / folder)

    if path not in sys.path:
        sys.path.insert(0, path)

st.set_page_config(
    page_title="Penambangan dan Pencarian Web",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

css = (BASE / "style.css").read_text(encoding="utf-8")

st.markdown(
    f"<style>{css}</style>",
    unsafe_allow_html=True
)


def beranda():
    st.title("Penambangan dan Pencarian Web")
    st.caption("Dashboard Proyek PPW")

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.subheader("🔗 PageRank")

            st.write(
                "Analisis jaringan dan peringkat halaman web "
                "berdasarkan hasil crawling."
            )

            if st.button(
                "Buka PageRank",
                key="btn_pagerank",
                type="primary",
                use_container_width=True
            ):
                st.switch_page(pagerank)

    with c2:
        with st.container(border=True):
            st.subheader("📊 Bibliometric Analysis")

            st.write(
                "Analisis ko-sitasi, hubungan artikel, "
                "kata kunci, dan kolaborasi penulis."
            )

            if st.button(
                "Buka Bibliometric Analysis",
                key="btn_bibliometrik",
                type="primary",
                use_container_width=True
            ):
                st.switch_page(bibliometrik)

home = st.Page(
    beranda,
    title="Beranda",
    icon="🏠",
    default=True
)

pagerank = st.Page(
    "streamlit-pagerank/app.py",
    title="PageRank",
    icon="🔗",
    url_path="pagerank"
)

bibliometrik = st.Page(
    "ko-sitasi-jurnal/app.py",
    title="Bibliometric Analysis",
    icon="📊",
    url_path="bibliometrik"
)

navigation = st.navigation(
    [home, pagerank, bibliometrik],
    position="sidebar"
)

navigation.run()
