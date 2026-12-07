import re
import time
import requests
import pandas as pd

from pathlib import Path
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# KONFIGURASI
# ============================================================

FOLDER_INPUT = Path("hasil_slr")
FOLDER_OUTPUT = Path("hasil_ekstraksi_referensi")

FILE_INPUT = FOLDER_INPUT / "hasil_gabungan.csv"

FILE_REFERENSI = FOLDER_OUTPUT / "referensi_ekstraksi.csv"
FILE_STATUS = FOLDER_OUTPUT / "status_ekstraksi_referensi.csv"

# Ganti dengan email milikmu
EMAIL = "EMAIL_KAMU"

BASE_URL = "https://api.openalex.org"

BATAS_BATCH = 50
JEDA = 0.1


# ============================================================
# SESSION DAN RETRY
# ============================================================

session = requests.Session()

retry = Retry(
    total=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry)

session.mount("https://", adapter)
session.headers.update({
    "User-Agent": f"SLR-Reference-Extractor/1.0 (mailto:{EMAIL})"
})


# ============================================================
# FUNGSI BANTU
# ============================================================

def bersihkan_doi(doi):
    """Membersihkan format DOI."""

    if pd.isna(doi):
        return ""

    doi = str(doi).strip()

    doi = re.sub(
        r"^https?://(dx\.)?doi\.org/",
        "",
        doi,
        flags=re.IGNORECASE
    )

    doi = doi.replace("doi:", "").strip()

    return doi


def ambil_kolom_doi(df):
    """Mencari nama kolom DOI secara otomatis."""

    kandidat = [
        "doi",
        "DOI",
        "doi_artikel",
        "DOI Artikel",
        "article_doi"
    ]

    for kolom in kandidat:
        if kolom in df.columns:
            return kolom

    raise ValueError(
        "Kolom DOI tidak ditemukan. "
        f"Kolom tersedia: {list(df.columns)}"
    )


def ambil_kolom_judul(df):
    """Mencari nama kolom judul secara otomatis."""

    kandidat = [
        "judul",
        "title",
        "judul_artikel",
        "Title",
        "Article Title"
    ]

    for kolom in kandidat:
        if kolom in df.columns:
            return kolom

    return None


def request_openalex(url, params=None):
    try:
        response = session.get(
            url,
            params=params,
            timeout=30
        )

        if response.status_code != 200:
            print(f"  HTTP Error: {response.status_code}")
            print(f"  Detail: {response.text[:500]}")
            return None

        return response.json()

    except requests.RequestException as e:
        print(f"  Gagal mengakses OpenAlex: {e}")
        return None


def ambil_nama_penulis(work):
    """Mengambil nama seluruh penulis referensi."""

    authors = work.get("authorships", [])

    nama = []

    for author in authors:
        author_data = author.get("author", {})
        nama_penulis = author_data.get("display_name")

        if nama_penulis:
            nama.append(nama_penulis)

    return "; ".join(nama)


def ambil_nama_jurnal(work):

    lokasi = work.get("primary_location") or {}
    sumber = lokasi.get("source") or {}

    return sumber.get("display_name", "")


# ============================================================
# MENGAMBIL DATA ARTIKEL DARI OPENALEX
# ============================================================

def ambil_data_artikel(doi):
    """Mengambil metadata artikel berdasarkan DOI."""

    url = f"{BASE_URL}/works/https://doi.org/{doi}"

    data = request_openalex(url)

    if not data:
        return None

    return data


# ============================================================
# MENGAMBIL METADATA REFERENSI SECARA BATCH
# ============================================================

def ambil_metadata_referensi(daftar_id):
    hasil = {}

    daftar_id = list(dict.fromkeys(daftar_id))

    for i in range(0, len(daftar_id), BATAS_BATCH):

        batch = daftar_id[i:i + BATAS_BATCH]

        filter_id = "|".join(
            ref_id.replace("https://openalex.org/", "")
            for ref_id in batch
        )

        url = f"{BASE_URL}/works"

        params = {
            "filter": f"ids.openalex:{filter_id}",
            "per-page": BATAS_BATCH,
            "select": (
                "id,doi,title,publication_year,"
                "authorships,primary_location"
            ),
            "mailto": EMAIL
        }

        data = request_openalex(url, params)

        if data:
            for work in data.get("results", []):
                hasil[work["id"]] = work

        time.sleep(JEDA)

    return hasil


# ============================================================
# PROSES EKSTRAKSI REFERENSI
# ============================================================

def ekstrak_referensi():

    FOLDER_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Memeriksa file input
    if not FILE_INPUT.exists():
        print(f"File tidak ditemukan: {FILE_INPUT}")
        return

    print("=" * 60)
    print("EKSTRAKSI REFERENSI MENGGUNAKAN OPENALEX")
    print("=" * 60)

    df = pd.read_csv(FILE_INPUT)

    print(f"Jumlah artikel dalam CSV: {len(df)}")

    kolom_doi = ambil_kolom_doi(df)
    kolom_judul = ambil_kolom_judul(df)

    # Menyiapkan nomor artikel
    df = df.reset_index(drop=True)

    hasil_referensi = []
    hasil_status = []

    # Menyimpan ID referensi agar metadata tidak diambil berulang
    cache_referensi = {}

    for index, artikel in df.iterrows():

        nomor = index + 1

        doi_artikel = bersihkan_doi(
            artikel[kolom_doi]
        )

        judul_artikel = ""

        if kolom_judul:
            judul_artikel = str(
                artikel[kolom_judul]
            )

            if judul_artikel == "nan":
                judul_artikel = ""

        print(
            f"\n[{nomor}/{len(df)}] "
            f"Mengolah: {judul_artikel[:70]}"
        )

        if not doi_artikel:

            hasil_status.append({
                "citing_no": nomor,
                "doi_artikel": "",
                "judul_artikel": judul_artikel,
                "jumlah_referensi": 0,
                "status": "DOI tidak tersedia"
            })

            continue

        # Mengambil metadata artikel
        data_artikel = ambil_data_artikel(
            doi_artikel
        )

        if not data_artikel:

            hasil_status.append({
                "citing_no": nomor,
                "doi_artikel": doi_artikel,
                "judul_artikel": judul_artikel,
                "jumlah_referensi": 0,
                "status": "Artikel tidak ditemukan di OpenAlex"
            })

            continue

        daftar_id = data_artikel.get(
            "referenced_works", []
        )

        if not daftar_id:

            hasil_status.append({
                "citing_no": nomor,
                "doi_artikel": doi_artikel,
                "judul_artikel": judul_artikel,
                "jumlah_referensi": 0,
                "status": "Referensi tidak tersedia di OpenAlex"
            })

            continue

        print(
            f"  Ditemukan {len(daftar_id)} ID referensi"
        )

        # Mengambil metadata yang belum ada di cache
        id_baru = [
            ref_id
            for ref_id in daftar_id
            if ref_id not in cache_referensi
        ]

        if id_baru:

            metadata_baru = ambil_metadata_referensi(
                id_baru
            )

            cache_referensi.update(metadata_baru)

        jumlah_berhasil = 0

        # Menyimpan setiap referensi
        for nomor_ref, ref_id in enumerate(
            daftar_id, start=1
        ):

            work = cache_referensi.get(ref_id)

            if not work:
                continue

            doi_ref = bersihkan_doi(
                work.get("doi", "")
            )

            judul_ref = work.get("title") or ""

            tahun_ref = work.get(
                "publication_year"
            )

            jurnal_ref = ambil_nama_jurnal(work)

            penulis_ref = ambil_nama_penulis(work)

            hasil_referensi.append({

                # Artikel yang mengutip
                "citing_no": nomor,
                "doi_artikel": doi_artikel,
                "judul_artikel": judul_artikel,

                # Artikel yang dikutip
                "id_referensi": nomor_ref,
                "ref_id": ref_id,
                "doi_referensi": doi_ref,
                "judul_referensi": judul_ref,
                "penulis_referensi": penulis_ref,
                "tahun_referensi": tahun_ref,
                "jurnal_referensi": jurnal_ref,

                # Kolom yang sesuai untuk analisis
                "ref_doi": doi_ref,
                "ref_title": judul_ref,
                "ref_year": tahun_ref,
                "ref_journal": jurnal_ref
            })

            jumlah_berhasil += 1

        hasil_status.append({
            "citing_no": nomor,
            "doi_artikel": doi_artikel,
            "judul_artikel": judul_artikel,
            "jumlah_referensi": len(daftar_id),
            "referensi_berhasil": jumlah_berhasil,
            "status": "Berhasil"
        })

        print(
            f"  Metadata berhasil diambil: "
            f"{jumlah_berhasil}/{len(daftar_id)}"
        )

        time.sleep(JEDA)

    # ========================================================
    # MENYIMPAN HASIL
    # ========================================================

    df_referensi = pd.DataFrame(hasil_referensi)
    df_status = pd.DataFrame(hasil_status)

    df_referensi.to_csv(
        FILE_REFERENSI,
        index=False,
        encoding="utf-8-sig"
    )

    df_status.to_csv(
        FILE_STATUS,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("EKSTRAKSI SELESAI")
    print("=" * 60)

    print(f"Jumlah artikel       : {len(df)}")
    print(f"Jumlah baris referensi: {len(df_referensi)}")
    print(f"Artikel berhasil     : {(df_status['status'] == 'Berhasil').sum()}")
    print(f"\nHasil referensi: {FILE_REFERENSI}")
    print(f"Status ekstraksi: {FILE_STATUS}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    ekstrak_referensi()