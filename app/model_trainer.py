"""Pembaruan data dan pelatihan ulang model dari dashboard.

Alur: data baru (form atau unggah CSV) → disimpan sementara di data/data_baru.csv →
tombol "Latih ulang" menggabungkan data awal BPS (data/processed/panel_bersih.csv), data tambahan
yang sudah pernah dilatih (data/data_tambahan.csv), dan data baru → 122 model CatBoost dilatih
ulang dengan hiperparameter hasil random search (models/metadata.json) dan cara yang sama
dengan notebook pelatihan → models/, hasil/, dan data/kemiskinan.db diperbarui.

Data tambahan bisa dihapus (berlaku setelah latih ulang), dan semuanya bisa dikembalikan ke
kondisi awal (hasil pelatihan Colab).
"""

import io
import json
import pickle
import platform
import shutil
import sys
import zipfile
from datetime import datetime

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from data_loader import FITUR, LABEL_KONTRIBUSI_LOKAL, LABEL_METRIK, LABEL_METRIK_LOKAL, ROOT, r2

sys.path.insert(0, str(ROOT / "scripts"))
import buat_database  # noqa: E402

TARGET = "p0"
SEED = 42
JUMLAH_TAHUN_UJI = 2  # pembagian berdasarkan waktu: dua tahun terakhir menjadi data uji
KOLOM_INPUT = ["kode_kabkota", "tahun"] + FITUR + [TARGET]
KUNCI = ["kode_kabkota", "tahun"]

PANEL_AWAL = ROOT / "data" / "processed" / "panel_bersih.csv"  # data BPS hasil preprocessing
DATA_BARU = ROOT / "data" / "data_baru.csv"                      # menunggu pelatihan ulang
DATA_TAMBAHAN = ROOT / "data" / "data_tambahan.csv"              # sudah/akan ikut dilatih
CADANGAN = ROOT / "cadangan" / "terakhir"
CADANGAN_AWAL = ROOT / "cadangan" / "awal"
MODELS = ROOT / "models"
HASIL = ROOT / "hasil"

# File yang ditimpa oleh pelatihan ulang (dicadangkan dulu, dan dimasukkan ke paket unduhan)
FILE_KELUARAN = [
    "models/model_gabungan.pkl", "models/model_kabupaten.pkl", "models/model_kota.pkl",
    "models/model_per_kabkota.pkl", "models/metadata.json",
    "hasil/hasil_estimasi.csv", "hasil/metrik_evaluasi.csv", "hasil/metrik_per_kabkota.csv",
    "hasil/kontribusi_variabel.csv", "hasil/prediksi_data_uji.csv",
    "data/kemiskinan.db",
]

# Batas wajar input (untuk menolak salah ketik, bukan rentang data latih)
BATAS_INPUT = {
    "rls": (0, 20), "ahh_l": (30, 100), "ahh_p": (30, 100),
    "ppk_l": (1000, 100000), "ppk_p": (1000, 100000), "ikk": (10, 500), "p0": (0, 100),
}


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def mape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(100 * np.mean(np.abs((y - yhat) / y)))


def semua_metrik(y, yhat):
    return {"RMSE": rmse(y, yhat), "MAE": mae(y, yhat), "MAPE (%)": mape(y, yhat),
            "R2": r2(y, yhat), "n": len(y)}


def _baca_csv(path):
    if not path.exists():
        return pd.DataFrame(columns=KOLOM_INPUT)
    return pd.read_csv(path, dtype={"kode_kabkota": str})[KOLOM_INPUT]


def _tulis_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df[KOLOM_INPUT].sort_values(KUNCI).to_csv(path, index=False)


def _timpa(dasar, baris):
    """Gabungkan baris ke dasar; kab/kota + tahun yang sama diganti oleh baris."""
    if baris.empty:
        return dasar
    dasar = _hapus_kunci(dasar, zip(baris.kode_kabkota, baris.tahun))
    return pd.concat([dasar, baris[dasar.columns]], ignore_index=True)


def _hapus_kunci(df, kunci):
    kunci = set(kunci)
    # pakai .loc + array boolean: df[[]] pada DataFrame kosong akan memilih nol KOLOM (bukan baris),
    # sehingga kolomnya hilang dan langkah berikutnya gagal "None of [...] are in the [columns]"
    sisa = np.array([k not in kunci for k in zip(df.kode_kabkota, df.tahun)], dtype=bool)
    return df.loc[sisa]


def _baris_berbeda(a, b):
    """Baris a yang tidak ada di b, atau ada tetapi nilainya berbeda."""
    m = a.merge(b, on=KUNCI, how="left", suffixes=("", "_b"), indicator=True)
    beda = (m["_merge"] == "left_only").to_numpy()
    for k in FITUR + [TARGET]:
        beda = beda | ~np.isclose(m[k].astype(float), m[f"{k}_b"].astype(float), equal_nan=True)
    return a[beda]


def buat_model(params):
    return CatBoostRegressor(loss_function="RMSE", random_seed=SEED, verbose=False,
                             allow_writing_files=False, thread_count=-1, **params)


class ModelTrainer:
    def __init__(self, loader):
        self.loader = loader

    # ------------------------------------------------------------ Data
    def baca_data_baru(self):
        return _baca_csv(DATA_BARU)

    def panel_awal(self):
        """Data BPS asli (sebelum ada data tambahan dari dashboard)."""
        return _baca_csv(PANEL_AWAL)

    def panel_aktif(self):
        """Data yang dipakai model saat ini (isi database)."""
        return (self.loader.load_hasil_estimasi().rename(columns={"p0_aktual": TARGET})[KOLOM_INPUT]
                .reset_index(drop=True))

    def baca_data_tambahan(self):
        """Data tambahan/koreksi di atas data awal. Bila file belum ada, diturunkan dari selisih
        isi database terhadap data awal (misalnya hasil pelatihan ulang sebelum fitur ini ada)."""
        if DATA_TAMBAHAN.exists():
            return _baca_csv(DATA_TAMBAHAN)
        return _baris_berbeda(self.panel_aktif(), self.panel_awal()).reset_index(drop=True)

    def hapus_data_tambahan(self, kunci):
        """Keluarkan baris (kode_kabkota, tahun) dari data tambahan; berlaku setelah latih ulang.
        Bila baris itu koreksi data awal, nilai BPS awal dipakai kembali."""
        _tulis_csv(_hapus_kunci(self.baca_data_tambahan(), kunci), DATA_TAMBAHAN)

    def perubahan_tertunda(self):
        """(jumlah baris baru/berubah, jumlah baris terhapus) yang belum masuk model."""
        target, aktif = self.panel_gabungan()[KOLOM_INPUT], self.panel_aktif()
        hapus = set(zip(aktif.kode_kabkota, aktif.tahun)) - set(zip(target.kode_kabkota, target.tahun))
        return len(_baris_berbeda(target, aktif)), len(hapus)

    def validasi(self, df):
        """Periksa data masukan. Mengembalikan (baris_valid, daftar_pesan_galat)."""
        galat = []
        kurang = [k for k in KOLOM_INPUT if k not in df.columns]
        if kurang:
            return df.iloc[0:0], [f"Kolom tidak ditemukan: {', '.join(kurang)}"]
        df = df[KOLOM_INPUT].copy()
        df["kode_kabkota"] = df["kode_kabkota"].astype(str).str.strip().str.split(".").str[0]
        for k in ["tahun"] + FITUR + [TARGET]:
            if not pd.api.types.is_numeric_dtype(df[k]):  # format Indonesia: 16.054,1 → 16054.1
                teks = df[k].astype(str).str.strip()
                koma = teks.str.contains(",")
                teks[koma] = teks[koma].str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
                df[k] = teks
            df[k] = pd.to_numeric(df[k], errors="coerce")
        # baris template yang sama sekali belum diisi dilewati
        df = df[df[FITUR + [TARGET]].notna().any(axis=1)]

        kode_ada = set(self.loader.daftar_wilayah()["kode_kabkota"])
        sah = pd.Series(True, index=df.index)
        for i, r in df.iterrows():
            baris = f"Baris {i + 1}"
            if r["kode_kabkota"] not in kode_ada:
                galat.append(f"{baris}: kode kab/kota {r['kode_kabkota']} tidak termasuk 119 kab/kota Pulau Jawa.")
                sah[i] = False
            if pd.isna(r["tahun"]) or not 2000 <= r["tahun"] <= 2100:
                galat.append(f"{baris}: tahun tidak valid.")
                sah[i] = False
            if pd.isna(r[TARGET]):
                galat.append(f"{baris}: persentase penduduk miskin wajib diisi.")
                sah[i] = False
            for k, (lo, hi) in BATAS_INPUT.items():
                if pd.notna(r[k]) and not lo <= r[k] <= hi:
                    galat.append(f"{baris}: nilai {k} = {r[k]} di luar batas wajar ({lo}–{hi}).")
                    sah[i] = False
        df = df[sah]
        df["tahun"] = df["tahun"].astype(int)
        return df.drop_duplicates(["kode_kabkota", "tahun"], keep="last"), galat

    def tambah_data_baru(self, df):
        """Simpan baris valid ke data sementara; baris kab/kota + tahun yang sama ditimpa."""
        lama = self.baca_data_baru()
        gabung = pd.concat([lama, df], ignore_index=True)
        _tulis_csv(gabung.drop_duplicates(KUNCI, keep="last"), DATA_BARU)

    def hapus_data_baru(self, kunci=None):
        """Hapus data baru yang belum dilatih: semua (kunci=None) atau baris (kode_kabkota, tahun) tertentu."""
        sisa = pd.DataFrame() if kunci is None else _hapus_kunci(self.baca_data_baru(), kunci)
        if sisa.empty:
            DATA_BARU.unlink(missing_ok=True)
        else:
            _tulis_csv(sisa, DATA_BARU)

    def panel_gabungan(self):
        """Data latih+uji berikutnya: data awal, ditimpa data tambahan, lalu ditimpa data baru."""
        panel = _timpa(_timpa(self.panel_awal(), self.baca_data_tambahan()), self.baca_data_baru())
        panel = panel.merge(self.loader.daftar_wilayah(), on="kode_kabkota", how="left")
        panel = panel[["kode_kabkota", "nama_kabkota", "provinsi", "jenis"] + KOLOM_INPUT[1:]]
        panel["tahun"] = panel["tahun"].astype(int)
        return panel.sort_values(KUNCI).reset_index(drop=True)

    @staticmethod
    def bagi_waktu(panel):
        """Data latih = semua tahun sebelum dua tahun terakhir; data uji = dua tahun terakhir."""
        tahun_uji = sorted(panel["tahun"].unique())[-JUMLAH_TAHUN_UJI:]
        return panel[panel.tahun < tahun_uji[0]], panel[panel.tahun >= tahun_uji[0]]

    # ------------------------------------------------------------ Cadangan
    def ada_cadangan(self):
        return CADANGAN.exists()

    @staticmethod
    def _salin(dari, ke):
        for rel in FILE_KELUARAN:
            if (dari / rel).exists():
                (ke / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dari / rel, ke / rel)

    def _sama_dengan_awal(self, folder):
        """True bila hasil_estimasi.csv di folder memakai data awal persis (hasil Colab)."""
        path = folder / "hasil" / "hasil_estimasi.csv"
        if not path.exists():
            return False
        p = pd.read_csv(path, dtype={"kode_kabkota": str}).rename(columns={"p0_aktual": TARGET})[KOLOM_INPUT]
        awal = self.panel_awal()
        return len(p) == len(awal) and _baris_berbeda(p, awal).empty

    def _simpan_awal(self):
        """Simpan salinan kondisi awal (hasil Colab) satu kali, dari folder proyek atau cadangan terakhir."""
        if CADANGAN_AWAL.exists():
            return
        for folder in (ROOT, CADANGAN):
            if self._sama_dengan_awal(folder):
                self._salin(folder, CADANGAN_AWAL)
                return

    def _cadangkan(self):
        self._simpan_awal()  # sebelum cadangan terakhir ditimpa
        if CADANGAN.exists():
            shutil.rmtree(CADANGAN)
        self._salin(ROOT, CADANGAN)

    def pulihkan_cadangan(self):
        """Kembalikan model, hasil, dan database ke keadaan sebelum pelatihan ulang terakhir."""
        self._salin(CADANGAN, ROOT)
        shutil.rmtree(CADANGAN)
        DATA_TAMBAHAN.unlink(missing_ok=True)  # diturunkan ulang dari database yang dipulihkan

    def kembalikan_awal(self, kemajuan=lambda persen, teks: None):
        """Hapus semua data tambahan & data baru, kembalikan model ke hasil pelatihan awal (Colab).

        Bila salinan kondisi awal ada (cadangan/awal atau cadangan/terakhir), file disalin kembali
        persis; bila tidak, model dilatih ulang dari data awal (hasilnya sama dengan Colab)."""
        self._simpan_awal()
        if self._sama_dengan_awal(CADANGAN_AWAL):
            kemajuan(50, "Menyalin kembali model dan hasil awal…")
            if not self._sama_dengan_awal(ROOT):
                self._cadangkan()  # kondisi sebelum reset tetap bisa dikembalikan
            self._salin(CADANGAN_AWAL, ROOT)
        else:
            _tulis_csv(pd.DataFrame(columns=KOLOM_INPUT), DATA_TAMBAHAN)
            self.hapus_data_baru()
            self.latih_ulang(kemajuan)
        DATA_TAMBAHAN.unlink(missing_ok=True)
        self.hapus_data_baru()
        kemajuan(100, "Selesai.")

    def paket_zip(self):
        """Isi zip: semua file keluaran pelatihan (untuk disimpan/di-commit ke repo)."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rel in FILE_KELUARAN:
                if (ROOT / rel).exists():
                    z.write(ROOT / rel, rel)
        return buf.getvalue()

    # ------------------------------------------------------------ Pelatihan ulang
    def latih_ulang(self, kemajuan=lambda persen, teks: None):
        """Latih ulang 122 model, simpan semua keluaran, bentuk ulang database.

        kemajuan(persen, teks): fungsi untuk menampilkan progres di dashboard.
        """
        meta = self.loader.load_metadata()
        hp = meta["hiperparameter"]
        panel = self.panel_gabungan()
        tambahan = _timpa(self.baca_data_tambahan(), self.baca_data_baru())  # dicatat setelah berhasil
        train, test = self.bagi_waktu(panel)

        # 1. Model gabungan, kabupaten, kota (hiperparameter hasil random search)
        kelompok = {"gabungan": None, "kabupaten": "Kabupaten", "kota": "Kota"}
        model_utama, prediksi_uji = {}, {}
        for i, (nama, jenis) in enumerate(kelompok.items()):
            kemajuan(5 + i * 15, f"Melatih model {nama}…")
            tr = train if jenis is None else train[train.jenis == jenis]
            te = test if jenis is None else test[test.jenis == jenis]
            m = buat_model(hp[nama])
            m.fit(Pool(tr[FITUR], label=tr[TARGET]))
            model_utama[nama] = m
            prediksi_uji[nama] = pd.DataFrame({
                "kode_kabkota": te.kode_kabkota.values, "jenis": te.jenis.values,
                "tahun": te.tahun.values, "aktual": te[TARGET].values,
                "prediksi": m.predict(Pool(te[FITUR]))})

        # 2. Model per kab/kota
        model_per_kabkota, baris_metrik, baris_pred = {}, [], []
        grup = list(train.groupby("kode_kabkota"))
        for j, (kode, tr) in enumerate(grup):
            if j % 10 == 0:
                kemajuan(50 + int(30 * j / len(grup)), f"Melatih model per kab/kota ({j}/{len(grup)})…")
            te = test[test.kode_kabkota == kode]
            m = buat_model(hp["per_kabkota"])
            m.fit(Pool(tr[FITUR], label=tr[TARGET]))
            model_per_kabkota[kode] = m
            if te.empty:
                continue
            y, yhat = te[TARGET].values, m.predict(Pool(te[FITUR]))
            baris_pred.append(pd.DataFrame({"kode_kabkota": kode, "jenis": te.jenis.values,
                                            "tahun": te.tahun.values, "aktual": y, "prediksi": yhat}))
            lo, hi = tr[TARGET].min(), tr[TARGET].max()
            baris_metrik.append({
                "kode_kabkota": kode, "nama_kabkota": tr.nama_kabkota.iloc[0], "jenis": tr.jenis.iloc[0],
                "n_latih": len(tr), "n_uji": len(te),
                "RMSE": rmse(y, yhat), "MAE": mae(y, yhat), "MAPE (%)": mape(y, yhat), "R2": r2(y, yhat),
                "p0_latih_min": lo, "p0_latih_max": hi,
                "di_luar_rentang_latih": bool(((y < lo) | (y > hi)).any()),
            })
        prediksi_uji["per_kabkota"] = pd.concat(baris_pred, ignore_index=True)
        metrik_kabkota = pd.DataFrame(baris_metrik).sort_values("RMSE").reset_index(drop=True)

        # 3. Ringkasan metrik data uji
        kemajuan(82, "Menghitung evaluasi dan kontribusi variabel…")
        # label baris sama dengan LABEL_METRIK agar dikenali buat_database.py
        def pred(nama, cakupan):
            d = prediksi_uji[nama]
            return d if cakupan == "semua" else d[d.jenis == cakupan.capitalize()]

        ringkasan = pd.DataFrame(
            [{"model": label, **semua_metrik(pred(*kunci).aktual, pred(*kunci).prediksi)}
             for label, kunci in LABEL_METRIK.items()]
            + [{"model": LABEL_METRIK_LOKAL, **semua_metrik(
                prediksi_uji["per_kabkota"].aktual, prediksi_uji["per_kabkota"].prediksi)}])

        # 4. Kontribusi variabel (feature importance & rata-rata |SHAP| pada data uji)
        def kontribusi(m, te):
            sv = m.get_feature_importance(Pool(te[FITUR]), type="ShapValues")
            return pd.DataFrame({"variabel": FITUR,
                                 "feature_importance": m.get_feature_importance(type="PredictionValuesChange"),
                                 "mean_abs_shap": np.abs(sv[:, :-1]).mean(axis=0)})

        baris_kontrib = []
        for nama, jenis in kelompok.items():
            te = test if jenis is None else test[test.jenis == jenis]
            baris_kontrib.append(kontribusi(model_utama[nama], te).assign(model=nama))
        fi_wil = pd.concat([kontribusi(m, test[test.kode_kabkota == k])
                            for k, m in model_per_kabkota.items() if (test.kode_kabkota == k).any()])
        fi_wil = fi_wil.groupby("variabel", sort=False)[["feature_importance", "mean_abs_shap"]].mean().reset_index()
        baris_kontrib.append(fi_wil.assign(model=LABEL_KONTRIBUSI_LOKAL))
        tabel_kontribusi = pd.concat(baris_kontrib, ignore_index=True)
        tabel_kontribusi = tabel_kontribusi[["model", "variabel", "feature_importance", "mean_abs_shap"]]
        tabel_kontribusi["label"] = tabel_kontribusi["variabel"].map(meta["label_fitur"])

        # 5. Estimasi seluruh panel oleh ketiga tingkat model + SHAP model gabungan
        hasil = pd.concat([train.assign(data="latih"), test.assign(data="uji")], ignore_index=True)
        hasil = hasil.sort_values(["kode_kabkota", "tahun"]).reset_index(drop=True)
        hasil["estimasi_gabungan"] = model_utama["gabungan"].predict(Pool(hasil[FITUR]))
        hasil["estimasi_jenis"] = np.nan
        for nama, jenis in (("kabupaten", "Kabupaten"), ("kota", "Kota")):
            m = hasil.jenis == jenis
            hasil.loc[m, "estimasi_jenis"] = model_utama[nama].predict(Pool(hasil.loc[m, FITUR]))
        hasil["estimasi_kabkota"] = np.nan
        for kode, idx in hasil.groupby("kode_kabkota").groups.items():
            hasil.loc[idx, "estimasi_kabkota"] = model_per_kabkota[kode].predict(Pool(hasil.loc[idx, FITUR]))
        sv = model_utama["gabungan"].get_feature_importance(Pool(hasil[FITUR]), type="ShapValues")
        for i, f in enumerate(FITUR):
            hasil[f"shap_{f}"] = sv[:, i]
        hasil["shap_nilai_dasar"] = sv[:, -1]
        hasil = hasil.rename(columns={TARGET: "p0_aktual"})
        hasil = hasil[["kode_kabkota", "nama_kabkota", "provinsi", "jenis", "tahun", "data"] + FITUR
                      + ["p0_aktual", "estimasi_gabungan", "estimasi_jenis", "estimasi_kabkota"]
                      + [c for c in hasil.columns if c.startswith("shap_")]]

        # 6. Simpan (cadangkan file lama dulu)
        kemajuan(90, "Menyimpan model dan hasil…")
        self._cadangkan()
        for nama, m in model_utama.items():
            with open(MODELS / f"model_{nama}.pkl", "wb") as f:
                pickle.dump(m, f)
        with open(MODELS / "model_per_kabkota.pkl", "wb") as f:
            pickle.dump(model_per_kabkota, f)

        label_rentang = {k: v["label"] for k, v in meta["rentang_fitur_latih"].items()}
        meta.update({
            "tahun_latih": [int(train.tahun.min()), int(train.tahun.max())],
            "tahun_uji": sorted(int(t) for t in test.tahun.unique()),
            "rentang_fitur_latih": {
                f: {"min": float(train[f].min()), "max": float(train[f].max()),
                    "p01": float(train[f].quantile(0.01)), "p99": float(train[f].quantile(0.99)),
                    "label": label_rentang[f]} for f in FITUR},
            "versi": {"catboost": catboost.__version__, "pandas": pd.__version__,
                      "numpy": np.__version__, "python": platform.python_version()},
            "pelatihan_ulang": {
                "waktu": datetime.now().isoformat(timespec="seconds"),
                "jumlah_baris": len(panel),
                "keterangan": "Dilatih ulang dari dashboard dengan hiperparameter hasil random search awal.",
            },
        })
        (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        ringkasan.to_csv(HASIL / "metrik_evaluasi.csv", index=False)
        metrik_kabkota.to_csv(HASIL / "metrik_per_kabkota.csv", index=False)
        tabel_kontribusi.to_csv(HASIL / "kontribusi_variabel.csv", index=False)
        pd.concat([d.assign(model=n) for n, d in prediksi_uji.items()]).to_csv(
            HASIL / "prediksi_data_uji.csv", index=False)
        hasil.to_csv(HASIL / "hasil_estimasi.csv", index=False)

        # 7. Bentuk ulang database dari keluaran di atas
        kemajuan(95, "Membentuk ulang database…")
        laporan, salah, fk = buat_database.bangun()
        if salah or fk:
            self.pulihkan_cadangan()
            raise RuntimeError(f"Database tidak valid, model dikembalikan ke versi sebelumnya.\n{laporan}")

        _tulis_csv(tambahan, DATA_TAMBAHAN)
        self.hapus_data_baru()
        kemajuan(100, "Selesai.")
        return ringkasan
