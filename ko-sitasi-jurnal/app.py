from pathlib import Path
from html import escape

import pandas as pd
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

from slr_analyzer import (
    normalize_data,
    build_paper_relationship_graph,
    build_ref_cocitation_graph,
    compute_cocitation_from_refs,
    build_keyword_cooccurrence_graph,
    build_coauthorship_graph,
    build_paper_visjs,
    build_ref_cocit_visjs,
    build_journal_visjs,
    build_simple_visjs,
    render_visjs_html,
)

# ==========================================
# KONFIGURASI
# ==========================================

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Bibliometric Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# CSS MODERN & MINIMALIS
# ==========================================

st.markdown("""
<style>

    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }

    /* Hilangkan header dan sidebar */
    [data-testid="stHeader"],
    [data-testid="stSidebar"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        display: none !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    /* Typography */
    h1, h2, h3 {
        color: #0f172a !important;
        letter-spacing: -0.8px;
    }

    h1 {
        font-size: 2.2rem !important;
        font-weight: 750 !important;
    }

    h2, h3 {
        font-weight: 650 !important;
    }

    /* Kartu statistik */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 5px rgba(15, 23, 42, 0.03);
    }

    [data-testid="stMetricLabel"] {
        color: #64748b;
        font-size: 13px;
    }

    [data-testid="stMetricValue"] {
        color: #0f172a;
        font-size: 28px;
        font-weight: 700;
    }

    /* Navigasi tab */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #ffffff;
        padding: 6px;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 10px 16px;
        border-radius: 7px;
        background-color: transparent;
        color: #64748b;
        font-size: 14px;
        font-weight: 500;
    }

    .stTabs [aria-selected="true"] {
        background-color: #eff6ff !important;
        color: #2563eb !important;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 20px;
    }

    /* Input */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        background-color: #ffffff;
        color: #0f172a;
    }

    /* Visualisasi graf */
    iframe {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
    }

    /* Tabel */
    [data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        overflow: hidden;
    }

    /* Tombol download */
    .stDownloadButton button {
        background-color: #2563eb;
        color: #ffffff;
        border: none;
        border-radius: 8px;
        font-weight: 500;
        padding: 8px 18px;
    }

    .stDownloadButton button:hover {
        background-color: #1d4ed8;
        color: #ffffff;
    }

    /* Garis pemisah */
    hr {
        border-color: #e2e8f0;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.caption("RESEARCH DASHBOARD")

st.title("Bibliometric Analysis")

st.caption(
    "Pengembangan Metode Named Entity Recognition Berbasis Deep Learning"
)

st.divider()

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    corpus = pd.read_csv(
        BASE / "hasil_slr" / "hasil_gabungan.csv"
    )

    refs = pd.read_csv(
        BASE / "hasil_analisis_referensi"
        / "referensi_bersih.csv"
    )

    return normalize_data(corpus, refs)


try:
    corpus, refs = load_data()

except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

if corpus.empty:
    st.warning("Data artikel kosong.")
    st.stop()

# ==========================================
# FILTER JUMLAH ARTIKEL
# ==========================================

c1, c2 = st.columns([3, 1])

with c1:
    st.caption(
        "Eksplorasi hubungan antarartikel, "
        "referensi, kata kunci, dan penulis."
    )

with c2:
    jumlah = st.number_input(
        "Jumlah artikel dianalisis",
        min_value=1,
        max_value=len(corpus),
        value=len(corpus)
    )

a = corpus.head(int(jumlah)).copy()

r = refs[
    refs["citing_no"].isin(a["no"])
].copy()

# ==========================================
# RINGKASAN DATA
# ==========================================

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Artikel", len(corpus))
c2.metric("Artikel Dianalisis", len(a))
c3.metric("Total Referensi", len(r))
c4.metric("Referensi Unik", r["ref_id"].nunique())

st.write("")

# ==========================================
# FUNGSI TAMPILAN
# ==========================================

def show_graph(html, G):

    if G.number_of_nodes() == 0:

        st.info(
            "Tidak ada jaringan yang memenuhi "
            "pengaturan tersebut."
        )

    else:

        components.html(
            html,
            height=630,
            scrolling=False
        )


def show_metrics(res):

    G = res["graph"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Node", G.number_of_nodes())
    c2.metric("Total Edge", G.number_of_edges())
    c3.metric("Klaster", res["num_clusters"])

    c4.metric(
        "Modularity",
        round(res["modularity"], 3)
    )


def show_result(df, filename):

    st.write("")

    c1, c2 = st.columns([4, 1])

    with c1:
        st.subheader("Hasil Analisis")

    with c2:
        st.download_button(
            "Unduh CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=filename + ".csv",
            mime="text/csv",
            key="download_" + filename
        )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=350
    )


def graph_settings(key, weight_label, default_weight=2):

    c1, c2, c3 = st.columns([2, 2, 1])

    with c1:

        max_nodes = st.slider(
            "Maksimum node",
            1, 200, 35,
            key=key + "_nodes",
            help="Jumlah maksimum node pada visualisasi."
        )

    with c2:

        weight = st.slider(
            weight_label,
            1, 20, default_weight,
            key=key + "_weight"
        )

    with c3:

        physics = st.checkbox(
            "Tata letak otomatis",
            value=True,
            key=key + "_physics",
            help=(
                "Mengatur posisi node secara otomatis "
                "menggunakan simulasi gaya tarik dan tolak."
            )
        )

    return max_nodes, weight, physics


def show_relationships(df, filename, title="Daftar Hubungan"):

    st.subheader(title)

    st.caption(
        f"Jumlah hubungan: {len(df):,}"
    )

    search = st.text_input(
        "Cari hubungan",
        placeholder="Masukkan judul, nomor artikel, atau nama...",
        key=f"search_{filename}"
    )

    view = df.copy()

    if search and not view.empty:

        mask = (
            view.fillna("")
            .astype(str)
            .apply(
                lambda col: col.str.contains(
                    search,
                    case=False,
                    regex=False
                )
            )
            .any(axis=1)
        )

        view = view.loc[mask]

    st.dataframe(
        view,
        use_container_width=True,
        hide_index=True,
        height=400
    )

    st.download_button(
        "Unduh Daftar Hubungan",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{filename}.csv",
        mime="text/csv",
        key=f"download_rel_{filename}"
    )


def build_edge_table(G, label_a, label_b, weight_label):

    rows = []

    for u, v, data in G.edges(data=True):

        rows.append({
            label_a: str(u),
            label_b: str(v),
            weight_label: data.get("weight", 1)
        })

    df = pd.DataFrame(
        rows,
        columns=[label_a, label_b, weight_label]
    )

    return df.sort_values(
        weight_label,
        ascending=False
    ).reset_index(drop=True)


def build_coupling_table(G, a, r):

    titles = a.set_index("no")["title"].to_dict()

    refs_map = (
        r.groupby("citing_no")["ref_id"]
        .apply(set)
        .to_dict()
    )

    ref_titles = (
        r.drop_duplicates("ref_id")
        .set_index("ref_id")["ref_title"]
        .to_dict()
    )

    rows = []

    for u, v, data in G.edges(data=True):

        shared = (
            refs_map.get(u, set())
            & refs_map.get(v, set())
        )

        shared_titles = [
            str(ref_titles.get(rid, rid))
            for rid in sorted(shared)
        ]

        rows.append({
            "Artikel A": f"P{u}",
            "Judul Artikel A": titles.get(u, ""),
            "Artikel B": f"P{v}",
            "Judul Artikel B": titles.get(v, ""),
            "Referensi Bersama": len(shared),
            "Daftar Referensi Bersama": " | ".join(
                shared_titles
            )
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "Artikel A",
            "Judul Artikel A",
            "Artikel B",
            "Judul Artikel B",
            "Referensi Bersama",
            "Daftar Referensi Bersama"
        ]
    )

    return df.sort_values(
        "Referensi Bersama",
        ascending=False
    ).reset_index(drop=True)


def build_reference_cocitation_table(G, r):

    metadata = (
        r.drop_duplicates("ref_id")
        .set_index("ref_id")
        .to_dict("index")
    )

    rows = []

    for u, v, data in G.edges(data=True):

        ref_a = metadata.get(u, {})
        ref_b = metadata.get(v, {})

        rows.append({
            "ID Referensi A": u,
            "Judul Referensi A": ref_a.get("ref_title", ""),
            "ID Referensi B": v,
            "Judul Referensi B": ref_b.get("ref_title", ""),
            "Bobot Ko-Sitasi": data.get("weight", 1)
        })

    df = pd.DataFrame(
        rows,
        columns=[
            "ID Referensi A",
            "Judul Referensi A",
            "ID Referensi B",
            "Judul Referensi B",
            "Bobot Ko-Sitasi"
        ]
    )

    return df.sort_values(
        "Bobot Ko-Sitasi",
        ascending=False
    ).reset_index(drop=True)

# ==========================================
# CACHE ANALISIS
# ==========================================

@st.cache_data(show_spinner=False)
def analyze_journal(r, w):
    return compute_cocitation_from_refs(r, w)


@st.cache_data(show_spinner=False)
def analyze_reference(r, k, w):
    return build_ref_cocitation_graph(r, k, w)


@st.cache_data(show_spinner=False)
def analyze_paper(a, r, s):
    return build_paper_relationship_graph(a, r, s)


@st.cache_data(show_spinner=False)
def analyze_keyword(a, k):
    return build_keyword_cooccurrence_graph(a, k)


@st.cache_data(show_spinner=False)
def analyze_author(a):
    return build_coauthorship_graph(a)


# ==========================================
# TAB ANALISIS
# ==========================================

tabs = st.tabs([
    "Ko-Sitasi Jurnal",
    "Ko-Sitasi Referensi",
    "Sitasi Langsung",
    "Bibliographic Coupling",
    "Ko-Kata Kunci",
    "Ko-Penulisan"
])

# ==========================================
# TAB 1 - KO-SITASI JURNAL
# ==========================================

with tabs[0]:

    st.subheader("Ko-Sitasi Jurnal")

    st.caption(
        "Hubungan antarsumber publikasi yang "
        "dikutip bersama dalam suatu artikel."
    )

    max_nodes, w, physics = graph_settings(
        "journal",
        "Minimum bobot ko-sitasi"
    )

    res = analyze_journal(r, w)

    show_metrics(res)

    if res["graph"].number_of_nodes() > 0:

        html = build_journal_visjs(
            res,
            top_n=max_nodes,
            physics=physics
        )

        show_graph(html, res["graph"])

    else:
        st.info("Tidak ada hubungan ko-sitasi.")

    show_result(
        res["df_journal_rank"],
        "kositasi_jurnal"
    )

    st.divider()

    # TABEL HUBUNGAN JURNAL
    show_relationships(
        res["df_pairs"],
        "hubungan_kositasi_jurnal",
        "Daftar Hubungan Ko-Sitasi Jurnal"
    )

# ==========================================
# TAB 2 - KO-SITASI REFERENSI
# ==========================================

with tabs[1]:

    st.subheader("Ko-Sitasi Referensi")

    st.caption(
        "Hubungan antarreferensi yang dikutip "
        "bersama oleh artikel dalam korpus."
    )

    max_nodes, w, physics = graph_settings(
        "reference",
        "Minimum bobot ko-sitasi"
    )

    k = st.slider(
        "Minimum frekuensi sitasi referensi",
        1, 20, 2,
        key="reference_frequency"
    )

    res = analyze_reference(r, k, w)

    show_metrics(res)

    if res["graph"].number_of_nodes() > 0:

        html = build_ref_cocit_visjs(
            res,
            max_nodes=max_nodes,
            physics=physics
        )

        show_graph(html, res["graph"])

    else:
        st.info("Tidak ada hubungan ko-sitasi.")

    show_result(
        res["df_nodes"],
        "kositasi_referensi"
    )

    st.divider()

    # TABEL HUBUNGAN REFERENSI
    df_rel = build_reference_cocitation_table(
        res["graph"],
        r
    )

    show_relationships(
        df_rel,
        "hubungan_kositasi_referensi",
        "Daftar Hubungan Ko-Sitasi Referensi"
    )

# ==========================================
# TAB 3 - SITASI LANGSUNG
# ==========================================

with tabs[2]:

    st.subheader("Sitasi Langsung")

    st.caption(
        "Arah panah menunjukkan artikel pengutip "
        "menuju artikel yang dikutip."
    )

    max_nodes, minimum, physics = graph_settings(
        "direct",
        "Minimum hubungan sitasi",
        default_weight=1
    )

    show_arrows = st.checkbox(
        "Tampilkan panah sitasi",
        value=True,
        key="direct_arrows"
    )

    res = analyze_paper(a, r, 1)

    # Graf seluruh sitasi langsung
    G_full = nx.DiGraph()
    G_full.add_edges_from(res["direct_edges"])

    # Filter berdasarkan jumlah hubungan
    selected = [
        n for n in G_full.nodes()
        if G_full.degree(n) >= minimum
    ]

    G_filtered = G_full.subgraph(selected).copy()

    # Batasi node khusus visualisasi
    selected = sorted(
        G_filtered.nodes(),
        key=lambda n: G_filtered.degree(n),
        reverse=True
    )[:max_nodes]

    G = G_filtered.subgraph(selected).copy()

    titles = a.set_index("no")["title"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Sitasi",
        G_full.number_of_edges()
    )

    c2.metric(
        "Sitasi Terfilter",
        G_filtered.number_of_edges()
    )

    c3.metric(
        "Node Ditampilkan",
        G.number_of_nodes()
    )

    c4.metric(
        "Sitasi Ditampilkan",
        G.number_of_edges()
    )

    nodes = [
        {
            "id": int(n),
            "label": f"P{n}",
            "title": escape(str(titles.get(n, ""))),
            "value": G.degree(n) + 1,
            "color": "#2563eb"
        }
        for n in G.nodes()
    ]

    edges = [
        {
            "from": int(u),
            "to": int(v),
            "arrows": {
                "to": {
                    "enabled": show_arrows,
                    "scaleFactor": 0.8
                }
            },
            "color": "#94a3b8"
        }
        for u, v in G.edges()
    ]

    if G.number_of_nodes() > 0:

        html = render_visjs_html(
            nodes,
            edges,
            height="600px",
            physics=physics
        )

        show_graph(html, G)

    else:
        st.info("Tidak ada hubungan sitasi langsung.")

    # TABEL STATISTIK SITASI
    rows = []

    for n in G_filtered.nodes():

        rows.append({
            "Artikel": f"P{n}",
            "Judul Artikel": titles.get(n, ""),
            "Jumlah Mengutip": G_filtered.out_degree(n),
            "Jumlah Dikutip": G_filtered.in_degree(n),
            "Total Hubungan": G_filtered.degree(n)
        })

    df_stats = pd.DataFrame(
        rows,
        columns=[
            "Artikel",
            "Judul Artikel",
            "Jumlah Mengutip",
            "Jumlah Dikutip",
            "Total Hubungan"
        ]
    )

    df_stats = df_stats.sort_values(
        "Total Hubungan",
        ascending=False
    ).reset_index(drop=True)

    show_result(
        df_stats,
        "statistik_sitasi_langsung"
    )

    st.divider()

    # TABEL HUBUNGAN SITASI LANGSUNG
    rows = []

    for u, v in G_filtered.edges():

        rows.append({
            "Artikel Pengutip": f"P{u}",
            "Judul Artikel Pengutip": titles.get(u, ""),
            "Hubungan": "Mengutip",
            "Artikel Dikutip": f"P{v}",
            "Judul Artikel Dikutip": titles.get(v, "")
        })

    df_rel = pd.DataFrame(
        rows,
        columns=[
            "Artikel Pengutip",
            "Judul Artikel Pengutip",
            "Hubungan",
            "Artikel Dikutip",
            "Judul Artikel Dikutip"
        ]
    )

    show_relationships(
        df_rel,
        "hubungan_sitasi_langsung",
        "Daftar Hubungan Sitasi Langsung"
    )

# ==========================================
# TAB 4 - BIBLIOGRAPHIC COUPLING
# ==========================================

with tabs[3]:

    st.subheader("Bibliographic Coupling")

    st.caption(
        "Hubungan antarartikel berdasarkan "
        "referensi yang digunakan bersama."
    )

    max_nodes, s, physics = graph_settings(
        "coupling",
        "Minimum referensi bersama"
    )

    res = analyze_paper(a, r, s)

    show_metrics(res)

    if res["graph"].number_of_nodes() > 0:

        html = build_paper_visjs(
            res,
            max_nodes=max_nodes,
            physics=physics
        )

        show_graph(html, res["graph"])

    else:
        st.info("Tidak ada hubungan kopling.")

    show_result(
        res["df_stats"],
        "bibliographic_coupling"
    )

    st.divider()

    # TABEL HUBUNGAN BIBLIOGRAPHIC COUPLING
    df_rel = build_coupling_table(
        res["graph"],
        a,
        r
    )

    show_relationships(
        df_rel,
        "hubungan_bibliographic_coupling",
        "Daftar Hubungan Bibliographic Coupling"
    )

    st.divider()

    # DETAIL REFERENSI BERSAMA ANTARARTIKEL
    st.subheader("Detail Referensi Bersama")

    st.caption(
        "Pilih dua artikel untuk mengetahui "
        "referensi yang digunakan bersama."
    )

    titles = a.set_index("no")["title"].to_dict()

    article_numbers = a["no"].tolist()

    c1, c2 = st.columns(2)

    with c1:

        paper_a = st.selectbox(
            "Artikel A",
            article_numbers,
            format_func=lambda n:
                f"P{n} - {titles.get(n, '')}",
            key="coupling_paper_a"
        )

    with c2:

        paper_b = st.selectbox(
            "Artikel B",
            article_numbers,
            index=min(1, len(article_numbers) - 1),
            format_func=lambda n:
                f"P{n} - {titles.get(n, '')}",
            key="coupling_paper_b"
        )

    if paper_a == paper_b:

        st.info("Pilih dua artikel yang berbeda.")

    else:

        refs_a = set(
            r.loc[
                r["citing_no"] == paper_a,
                "ref_id"
            ]
        )

        refs_b = set(
            r.loc[
                r["citing_no"] == paper_b,
                "ref_id"
            ]
        )

        shared = refs_a & refs_b

        c1, c2, c3 = st.columns(3)

        c1.metric(
            f"Referensi P{paper_a}",
            len(refs_a)
        )

        c2.metric(
            f"Referensi P{paper_b}",
            len(refs_b)
        )

        c3.metric(
            "Referensi Bersama",
            len(shared)
        )

        if shared:

            if len(shared) >= s:

                st.success(
                    f"P{paper_a} dan P{paper_b} "
                    f"memiliki {len(shared)} referensi "
                    "bersama dan memenuhi ambang kopling."
                )

            else:

                st.info(
                    f"Kedua artikel memiliki {len(shared)} "
                    "referensi bersama, tetapi belum "
                    "memenuhi ambang kopling saat ini."
                )

            shared_df = (
                r[r["ref_id"].isin(shared)]
                .drop_duplicates("ref_id")
                [
                    [
                        "ref_title",
                        "ref_year",
                        "ref_journal",
                        "ref_doi"
                    ]
                ]
                .rename(columns={
                    "ref_title": "Judul Referensi",
                    "ref_year": "Tahun",
                    "ref_journal": "Sumber Publikasi",
                    "ref_doi": "DOI"
                })
            )

            st.dataframe(
                shared_df,
                use_container_width=True,
                hide_index=True,
                height=350
            )

            st.download_button(
                "Unduh Referensi Bersama",
                shared_df.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=(
                    f"referensi_bersama_"
                    f"P{paper_a}_P{paper_b}.csv"
                ),
                mime="text/csv",
                key="download_shared_refs"
            )

        else:

            st.info(
                "Kedua artikel tidak memiliki "
                "referensi yang sama."
            )

# ==========================================
# TAB 5 - KO-KATA KUNCI
# ==========================================

with tabs[4]:

    st.subheader("Ko-Kata Kunci")

    st.caption(
        "Hubungan istilah penelitian Named Entity "
        "Recognition dan W2NER."
    )

    max_nodes, k, physics = graph_settings(
        "keyword",
        "Minimum kemunculan kata kunci"
    )

    res = analyze_keyword(a, k)

    show_metrics(res)

    if res["graph"].number_of_nodes() > 0:

        html = build_simple_visjs(
            res,
            max_nodes=max_nodes,
            physics=physics
        )

        show_graph(html, res["graph"])

    else:
        st.info("Tidak ada hubungan kata kunci.")

    show_result(
        res["df_kw"],
        "ko_kata_kunci"
    )

    st.divider()

    # TABEL HUBUNGAN KATA KUNCI
    df_rel = build_edge_table(
        res["graph"],
        "Kata Kunci A",
        "Kata Kunci B",
        "Frekuensi Bersama"
    )

    show_relationships(
        df_rel,
        "hubungan_kata_kunci",
        "Daftar Hubungan Kata Kunci"
    )

# ==========================================
# TAB 6 - KO-PENULISAN
# ==========================================

with tabs[5]:

    st.subheader("Ko-Penulisan")

    st.caption(
        "Jaringan kolaborasi penulis "
        "berdasarkan publikasi bersama."
    )

    c1, c2 = st.columns([3, 1])

    with c1:

        max_nodes = st.slider(
            "Maksimum node",
            1, 200, 35,
            key="author_nodes"
        )

    with c2:

        physics = st.checkbox(
            "Tata letak otomatis",
            value=True,
            key="author_physics"
        )

    res = analyze_author(a)

    show_metrics(res)

    if res["graph"].number_of_nodes() > 0:

        html = build_simple_visjs(
            res,
            max_nodes=max_nodes,
            physics=physics
        )

        show_graph(html, res["graph"])

    else:
        st.info("Tidak ada jaringan kolaborasi.")

    show_result(
        res["df_auth"],
        "ko_penulisan"
    )

    st.divider()

    # TABEL HUBUNGAN PENULIS
    df_rel = build_edge_table(
        res["graph"],
        "Penulis A",
        "Penulis B",
        "Jumlah Publikasi Bersama"
    )

    show_relationships(
        df_rel,
        "hubungan_penulis",
        "Daftar Hubungan Antarpenulis"
    )

# ==========================================
# DATA ARTIKEL
# ==========================================

st.divider()

st.subheader("Data Artikel")

st.caption(
    f"Menampilkan {len(a)} artikel "
    f"dari total {len(corpus)} artikel."
)

search = st.text_input(
    "Cari artikel",
    placeholder="Masukkan judul, penulis, atau jurnal...",
    key="search_articles"
)

mask = (
    a[["title", "authors", "journal"]]
    .fillna("")
    .astype(str)
    .apply(
        lambda col: col.str.contains(
            search,
            case=False,
            regex=False
        )
    )
    .any(axis=1)
)

article_view = a.loc[
    mask,
    ["no", "title", "authors", "year", "journal", "doi"]
].copy()

article_view = article_view.rename(columns={
    "no": "No",
    "title": "Judul Artikel",
    "authors": "Penulis",
    "year": "Tahun",
    "journal": "Jurnal",
    "doi": "DOI"
})

st.dataframe(
    article_view,
    use_container_width=True,
    hide_index=True,
    height=400
)

st.download_button(
    "Unduh Data Artikel",
    article_view.to_csv(index=False).encode("utf-8-sig"),
    file_name="data_artikel.csv",
    mime="text/csv",
    key="download_articles"
)

st.divider()

st.caption(
    "Bibliometric Analysis · NER/W2NER · OpenAlex"
)
