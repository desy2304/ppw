import re
import itertools
import pandas as pd
from pathlib import Path
from collections import defaultdict


# =====================================================
# KONFIGURASI
# =====================================================

FOLDER_INPUT = Path("hasil_ekstraksi_referensi")
FOLDER_OUTPUT = Path("hasil_analisis_referensi")

FILE_INPUT = FOLDER_INPUT / "referensi_ekstraksi.csv"


# =====================================================
# FUNGSI NORMALISASI
# =====================================================

def bersihkan_doi(doi):
    if pd.isna(doi):
        return ""

    doi = str(doi).strip().lower()

    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi
    )

    doi = doi.replace("doi:", "").strip()

    return doi


def normalisasi_jurnal(nama):
    if pd.isna(nama):
        return ""

    nama = str(nama).lower().strip()

    nama = re.sub(r"[^\w\s]", " ", nama)
    nama = re.sub(r"\s+", " ", nama)

    return nama.strip()


# =====================================================
# MEMBACA DAN MEMBERSIHKAN DATA
# =====================================================

def baca_data():

    if not FILE_INPUT.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {FILE_INPUT}"
        )

    df = pd.read_csv(FILE_INPUT)

    kolom_wajib = [
        "citing_no",
        "doi_artikel",
        "judul_artikel",
        "ref_id",
        "ref_doi",
        "ref_title",
        "ref_year",
        "ref_journal"
    ]

    for kolom in kolom_wajib:
        if kolom not in df.columns:
            raise ValueError(
                f"Kolom {kolom} tidak ditemukan."
            )

    # Membersihkan DOI
    df["doi_artikel"] = df["doi_artikel"].apply(
        bersihkan_doi
    )

    df["ref_doi"] = df["ref_doi"].apply(
        bersihkan_doi
    )

    # Membersihkan teks
    for kolom in [
        "judul_artikel",
        "ref_title",
        "ref_journal"
    ]:
        df[kolom] = (
            df[kolom]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    # Tahun menjadi angka
    df["ref_year"] = pd.to_numeric(
        df["ref_year"],
        errors="coerce"
    ).astype("Int64")

    # Normalisasi jurnal
    df["ref_journal_norm"] = df[
        "ref_journal"
    ].apply(normalisasi_jurnal)

    # Menghapus baris tanpa ID referensi
    df = df.dropna(subset=["ref_id"])

    # Menghapus duplikasi pasangan artikel-referensi
    df = df.drop_duplicates(
        subset=["citing_no", "ref_id"]
    )

    return df


# =====================================================
# 1. DAFTAR ARTIKEL
# =====================================================

def buat_daftar_artikel(df):

    artikel = (
        df[
            [
                "citing_no",
                "doi_artikel",
                "judul_artikel"
            ]
        ]
        .drop_duplicates(subset=["citing_no"])
        .sort_values("citing_no")
    )

    artikel.to_csv(
        FOLDER_OUTPUT / "daftar_artikel.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return artikel


# =====================================================
# 2. RELASI SITASI LANGSUNG
# =====================================================

def buat_relasi_sitasi(df, artikel):

    # DOI artikel dalam dataset
    peta_doi = {}

    for _, row in artikel.iterrows():

        doi = bersihkan_doi(row["doi_artikel"])

        if doi:
            peta_doi[doi] = {
                "citing_no": row["citing_no"],
                "judul_artikel": row["judul_artikel"]
            }

    relasi = []

    for _, row in df.iterrows():

        doi_target = bersihkan_doi(row["ref_doi"])

        if doi_target not in peta_doi:
            continue

        target = peta_doi[doi_target]

        if row["citing_no"] == target["citing_no"]:
            continue

        relasi.append({
            "source_no": row["citing_no"],
            "source_doi": row["doi_artikel"],
            "source_title": row["judul_artikel"],
            "target_no": target["citing_no"],
            "target_doi": doi_target,
            "target_title": target["judul_artikel"]
        })

    hasil = pd.DataFrame(relasi)

    if not hasil.empty:
        hasil = hasil.drop_duplicates(
            subset=["source_no", "target_no"]
        )

    hasil.to_csv(
        FOLDER_OUTPUT / "relasi_sitasi_langsung.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return hasil


# =====================================================
# 3. BIBLIOGRAPHIC COUPLING
# =====================================================

def buat_bibliographic_coupling(df, artikel):

    # Referensi unik setiap artikel
    referensi = defaultdict(set)

    for _, row in df.iterrows():

        referensi[row["citing_no"]].add(
            row["ref_id"]
        )

    daftar_relasi = []

    nomor_artikel = list(referensi.keys())

    for a, b in itertools.combinations(
        nomor_artikel, 2
    ):

        irisan = (
            referensi[a] & referensi[b]
        )

        if len(irisan) == 0:
            continue

        artikel_a = artikel[
            artikel["citing_no"] == a
        ].iloc[0]

        artikel_b = artikel[
            artikel["citing_no"] == b
        ].iloc[0]

        daftar_relasi.append({

            "source_no": a,
            "source_title": artikel_a["judul_artikel"],

            "target_no": b,
            "target_title": artikel_b["judul_artikel"],

            "bobot": len(irisan)
        })

    hasil = pd.DataFrame(daftar_relasi)

    hasil.to_csv(
        FOLDER_OUTPUT / "relasi_bibliographic_coupling.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return hasil


# =====================================================
# 4. KO-SITASI JURNAL
# =====================================================

def buat_kositasi_jurnal(df):

    jurnal_per_artikel = defaultdict(dict)

    for _, row in df.iterrows():

        jurnal_norm = row["ref_journal_norm"]

        if not jurnal_norm:
            continue

        jurnal_asli = row["ref_journal"]

        # Satu nama jurnal hanya dihitung sekali
        jurnal_per_artikel[
            row["citing_no"]
        ][jurnal_norm] = jurnal_asli

    bobot = defaultdict(int)

    for daftar_jurnal in jurnal_per_artikel.values():

        jurnal = sorted(daftar_jurnal.keys())

        for a, b in itertools.combinations(jurnal, 2):

            bobot[(a, b)] += 1

    hasil = []

    nama_jurnal = {}

    for daftar_jurnal in jurnal_per_artikel.values():
        nama_jurnal.update(daftar_jurnal)

    for (a, b), jumlah in bobot.items():

        hasil.append({

            "source_journal": nama_jurnal[a],
            "target_journal": nama_jurnal[b],

            "source_journal_norm": a,
            "target_journal_norm": b,

            "bobot_kositasi": jumlah
        })

    df_hasil = pd.DataFrame(hasil)

    if not df_hasil.empty:
        df_hasil = df_hasil.sort_values(
            "bobot_kositasi",
            ascending=False
        )

    df_hasil.to_csv(
        FOLDER_OUTPUT / "relasi_kositasi_jurnal.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df_hasil


# =====================================================
# 5. MENJALANKAN SEMUA PROSES
# =====================================================

def main():

    FOLDER_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 55)
    print("PENGOLAHAN DAN NORMALISASI REFERENSI")
    print("=" * 55)

    df = baca_data()

    print(f"Jumlah baris referensi : {len(df)}")

    artikel = buat_daftar_artikel(df)

    print(
        f"Jumlah artikel         : {len(artikel)}"
    )

    # Simpan data bersih
    df.to_csv(
        FOLDER_OUTPUT / "referensi_bersih.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Jalankan analisis relasi
    sitasi = buat_relasi_sitasi(
        df, artikel
    )

    coupling = buat_bibliographic_coupling(
        df, artikel
    )

    kositasi = buat_kositasi_jurnal(df)

    print("\nHASIL PENGOLAHAN")
    print("-" * 55)

    print(
        f"Sitasi langsung       : {len(sitasi)} relasi"
    )

    print(
        f"Bibliographic coupling: {len(coupling)} relasi"
    )

    print(
        f"Ko-sitasi jurnal      : {len(kositasi)} relasi"
    )

    print("\nFile tersimpan di:", FOLDER_OUTPUT)


if __name__ == "__main__":
    main()