import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import FITUR, KOLOM_ESTIMASI
from model_trainer import KOLOM_INPUT, ModelTrainer
from slider_beranda import logo_sdg1, tampilkan_slider
from tema import (AKSEN, AKTUAL, BATA, OKER, REDUP, WARNA_PROVINSI,
                  angka, catatan, deret_angka, grafik, kepala)

SATUAN = {"rls": "tahun", "ahh_l": "tahun", "ahh_p": "tahun",
          "ppk_l": "ribu Rp/tahun", "ppk_p": "ribu Rp/tahun", "ikk": "indeks"}
LANGKAH_INPUT = {"rls": 0.01, "ahh_l": 0.01, "ahh_p": 0.01,
                 "ppk_l": 10.0, "ppk_p": 10.0, "ikk": 0.1}
HALAMAN = [
    ("Beranda", ":material/home:"),
    ("Estimasi", ":material/calculate:"),
    ("Kontribusi Variabel", ":material/bar_chart:"),
    ("Pembaruan Data", ":material/model_training:"),
    ("Informasi", ":material/info:"),
]
NAMA_MODEL_KONTRIBUSI = {
    "gabungan": "Gabungan",
    "kabupaten": "Kabupaten",
    "kota": "Kota",
    "per_kabkota (rata-rata 119 model)": "Per kab/kota (rata-rata 119 model)",
}
SUMBU_PERSEN = "Persentase penduduk miskin (%)"


def _tabel_html(header, baris, kolom_angka=()):
    """Tabel HTML sederhana; kolom_angka = indeks kolom yang rata kanan."""
    th = "".join(f'<th class="{"angka" if i in kolom_angka else ""}">{h}</th>'
                 for i, h in enumerate(header))
    tr = "".join(
        "<tr>" + "".join(f'<td class="{"angka" if i in kolom_angka else ""}">{v}</td>'
                         for i, v in enumerate(b)) + "</tr>"
        for b in baris)
    return f'<table class="tabel-info"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


class DashboardView:
    def __init__(self, loader, predictor_fn):
        self.loader = loader
        self._predictor_fn = predictor_fn
        self.meta = loader.load_metadata()
        self.label = self.meta["label_fitur"]

    @property
    def predictor(self):
        return self._predictor_fn()

    def _urutan_provinsi(self, df):
        return list(df.sort_values("kode_kabkota")["provinsi"].drop_duplicates())

    # ------------------------------------------------------------------ Sidebar
    def tampilkan_sidebar(self):
        """Gambar sidebar dan kembalikan nama halaman yang sedang aktif."""
        if "halaman" not in st.session_state:
            st.session_state["halaman"] = HALAMAN[0][0]

        def pindah(nama):
            st.session_state["halaman"] = nama

        df = self.loader.load_hasil_estimasi()
        met = self.loader.load_metrik()
        terbaik = met.loc[met["RMSE"].idxmin()]
        n_model = 3 + len(self.loader.load_metrik_per_kabkota())

        with st.sidebar:
            st.markdown(
                f'<div class="merek"><img src="{logo_sdg1()}" alt="SDG 1">'
                '<div><div class="kode">Skripsi · Teknik Informatika</div>'
                '<div class="nama">Persentase Penduduk Miskin Pulau Jawa</div></div></div>'
                '<div class="judul-sb">Menu</div>',
                unsafe_allow_html=True)
            for nama, ikon in HALAMAN:
                aktif = st.session_state["halaman"] == nama
                st.button(nama, icon=ikon, key=f"nav_{nama}", width="stretch",
                          type="primary" if aktif else "secondary",
                          on_click=pindah, args=(nama,))

            st.markdown(
                '<div class="judul-sb">Ringkasan data</div><div class="ringkas-sb">'
                f'<div><b>{df.kode_kabkota.nunique()}</b><span>kabupaten/kota</span></div>'
                f'<div><b>{df.tahun.nunique()}</b><span>tahun ({df.tahun.min()}–{df.tahun.max()})</span></div>'
                f'<div><b>{len(FITUR)}</b><span>variabel prediktor</span></div>'
                f'<div><b>{n_model}</b><span>model CatBoost</span></div></div>'
                '<div class="judul-sb">RMSE terendah · data uji</div>'
                f'<div class="terbaik-sb"><div class="nm">{html.escape(terbaik["model"])}</div>'
                f'<div class="ang"><div><span>RMSE</span> {angka(terbaik["RMSE"], 3)}</div>'
                f'<div><span>R²</span> {angka(terbaik["R2"], 3)}</div>'
                f'<div><span>MAPE</span> {angka(terbaik["MAPE (%)"], 1)}%</div></div></div>'
                '<div class="kaki-sidebar">Sumber data: Badan Pusat Statistik<br>'
                'Metode: CatBoost Regression<br>Fakultas Teknologi Informasi Universitas Tarumanagara</div>',
                unsafe_allow_html=True)
        return st.session_state["halaman"]

    # ------------------------------------------------------------------ Beranda
    def tampilkan_beranda(self):
        df = self.loader.load_hasil_estimasi()
        th0, th1 = int(df.tahun.min()), int(df.tahun.max())
        wil = self.loader.daftar_wilayah()
        n_kab = int((wil.jenis == "Kabupaten").sum())
        n_kota = int((wil.jenis == "Kota").sum())
        n_model = 3 + len(self.loader.load_metrik_per_kabkota())
        rata = df.groupby("tahun")["p0_aktual"].mean()

        kepala(
            "Skripsi · CatBoost Regression",
            "Persentase Penduduk Miskin Kabupaten/Kota di Pulau Jawa",
            "Dashboard ini menyajikan hasil pemodelan persentase penduduk miskin "
            "dari enam indikator pendidikan, kesehatan, pengeluaran, dan kemahalan "
            f"konstruksi, berdasarkan publikasi resmi BPS tahun {th0}–{th1}.",
        )
        tampilkan_slider()
        deret_angka([
            ("Kabupaten/kota", len(wil), "", f"{n_kab} kabupaten · {n_kota} kota"),
            ("Periode data", f"{th0}–{th1}", "", f"{angka(len(df), 0)} observasi panel"),
            (f"Rata-rata persentase penduduk miskin {th1}", angka(rata[th1]), "%",
             f"{th0}: {angka(rata[th0])}% · rata-rata sederhana antarwilayah"),
            ("Model dilatih", n_model, "", "1 gabungan · 2 per jenis · per kab/kota"),
        ])

        per_prov = df.groupby(["provinsi", "tahun"])["p0_aktual"].mean().reset_index()
        fig = go.Figure()
        for prov in self._urutan_provinsi(df):
            d = per_prov[per_prov.provinsi == prov]
            fig.add_scatter(x=d.tahun, y=d.p0_aktual, name=prov, mode="lines+markers",
                            line=dict(width=2, color=WARNA_PROVINSI.get(prov)),
                            marker=dict(size=5),
                            hovertemplate=f"{prov}<br>%{{x}}: %{{y:.2f}}%<extra></extra>")
        fig.update_layout(xaxis=dict(dtick=1))
        grafik(fig, 400, judul=f"Rata-rata Persentase Penduduk Miskin per Provinsi, {th0}–{th1}",
               sumbu_x="Tahun", sumbu_y=SUMBU_PERSEN)
        catatan("Garis menunjukkan rata-rata sederhana persentase penduduk miskin kabupaten/kota "
                "di tiap provinsi, bukan angka kemiskinan provinsi resmi BPS (yang ditimbang "
                "jumlah penduduk).")

        kiri, kanan = st.columns([1.25, 1], gap="large")
        with kiri:
            st.markdown("## Cara memakai dashboard")
            st.markdown("""
<ol class="langkah">
<li><b>Estimasi hasil pra-hitung</b><span>Pilih provinsi, jenis wilayah, rentang tahun, dan model
untuk melihat persentase penduduk miskin aktual BPS berdampingan dengan hasil estimasi model.</span></li>
<li><b>Estimasi simulasi</b><span>Pilih kabupaten/kota, ubah nilai enam indikator, lalu tekan
<i>Estimasi</i> untuk mendapat perkiraan persentase penduduk miskin dan kontribusi tiap variabel.</span></li>
<li><b>Kontribusi Variabel</b><span>Lihat variabel mana yang paling berpengaruh pada masing-masing
model, serta arah pengaruhnya.</span></li>
<li><b>Pembaruan Data</b><span>Masukkan data BPS terbaru, lalu latih ulang model agar hasil
estimasi ikut diperbarui.</span></li>
<li><b>Informasi</b><span>Cara kerja, metode, sumber data, dan hasil evaluasi model.</span></li>
</ol>""", unsafe_allow_html=True)
        with kanan:
            st.markdown(f"## Persentase penduduk miskin {th1}")
            akhir = df[df.tahun == th1].sort_values("p0_aktual", ascending=False)
            for judul, bag in (("Tertinggi", akhir.head(5)), ("Terendah", akhir.tail(5)[::-1])):
                st.markdown(f"**{judul}**")
                st.markdown(_tabel_html(
                    ["Kabupaten/kota", "Provinsi", "Persentase (%)"],
                    [[html.escape(r.nama_kabkota), r.provinsi, angka(r.p0_aktual)]
                     for r in bag.itertuples()],
                    kolom_angka=(2,)), unsafe_allow_html=True)

    # ----------------------------------------------------------------- Estimasi
    def tampilkan_estimasi(self):
        kepala("Modul 2", "Estimasi Persentase Penduduk Miskin",
               "Bandingkan persentase penduduk miskin aktual dengan hasil estimasi model, "
               "atau simulasikan nilai indikator sendiri untuk satu kabupaten/kota.")
        tab_statis, tab_rt = st.tabs(["Hasil pra-hitung", "Simulasi real-time"])
        with tab_statis:
            self.tampilkan_statis()
        with tab_rt:
            self.tampilkan_form_input()

    def tampilkan_statis(self):
        df = self.loader.load_hasil_estimasi()
        th0, th1 = int(df.tahun.min()), int(df.tahun.max())
        tu = self.meta["tahun_uji"]

        c1, c2, c3, c4 = st.columns([1.2, 0.9, 1.4, 1.3])
        provinsi = c1.selectbox("Provinsi", ["Semua provinsi"] + self._urutan_provinsi(df),
                                key="st_prov")
        jenis = c2.selectbox("Jenis wilayah", ["Semua", "Kabupaten", "Kota"], key="st_jenis")
        tahun = c3.slider("Rentang tahun", th0, th1, (th0, th1), key="st_tahun")
        kol = c4.selectbox("Model estimasi", list(KOLOM_ESTIMASI), format_func=KOLOM_ESTIMASI.get,
                           key="st_model")

        sub = self.loader.filter_wilayah(
            df,
            provinsi=None if provinsi == "Semua provinsi" else provinsi,
            jenis=None if jenis == "Semua" else jenis,
            tahun=tahun,
        )
        if sub.empty:
            st.info("Tidak ada data untuk kombinasi filter ini.")
            return

        uji = sub[sub.data == "uji"].dropna(subset=[kol, "p0_aktual"])
        if len(uji):
            galat = uji[kol] - uji.p0_aktual
            rmse = angka(float((galat ** 2).mean() ** 0.5))
            mae = angka(float(galat.abs().mean()))
            mape = angka(float((galat.abs() / uji.p0_aktual).mean() * 100))
            ket_uji = f"{len(uji)} baris uji"
        else:
            rmse = mae = mape = "–"
            ket_uji = f"filter tidak mencakup {tu[0]}–{tu[-1]}"
        deret_angka([
            ("Baris ditampilkan", angka(len(sub), 0), "", f"{sub.kode_kabkota.nunique()} kab/kota"),
            ("RMSE data uji", rmse, "%" if len(uji) else "", ket_uji),
            ("MAE data uji", mae, "%" if len(uji) else "", "rata-rata selisih absolut"),
            ("MAPE data uji", mape, "%" if len(uji) else "", KOLOM_ESTIMASI[kol].lower()),
        ])

        wil = sub.drop_duplicates("kode_kabkota").sort_values("kode_kabkota")
        nama = dict(zip(wil.kode_kabkota, wil.nama_kabkota))
        kode = st.selectbox("Kabupaten/kota", list(nama), format_func=nama.get)
        d = sub[sub.kode_kabkota == kode].sort_values("tahun")
        fig = go.Figure()
        if d.tahun.max() >= tu[0]:
            fig.add_vrect(x0=max(tu[0] - 0.5, d.tahun.min() - 0.5), x1=d.tahun.max() + 0.5,
                          fillcolor=OKER, opacity=0.09, line_width=0,
                          annotation_text="periode data uji", annotation_position="top left",
                          annotation_font=dict(size=12, color=OKER))
        fig.add_scatter(x=d.tahun, y=d.p0_aktual, name="Aktual (BPS)", mode="lines+markers",
                        line=dict(color=AKTUAL, width=2), marker=dict(size=6),
                        hovertemplate="%{x}: %{y:.2f}%<extra>aktual</extra>")
        fig.add_scatter(x=d.tahun, y=d[kol], name=f"Estimasi ({KOLOM_ESTIMASI[kol].lower()})",
                        mode="lines+markers", line=dict(color=AKSEN, width=2, dash="dot"),
                        marker=dict(size=6, symbol="diamond"),
                        hovertemplate="%{x}: %{y:.2f}%<extra>estimasi</extra>")
        fig.update_layout(xaxis=dict(dtick=1))
        grafik(fig, 400, judul=f"Persentase Penduduk Miskin Aktual dan Estimasi · {nama[kode]}",
               sumbu_x="Tahun", sumbu_y=SUMBU_PERSEN)

        st.markdown("### Tabel hasil estimasi")
        tabel = sub[["kode_kabkota", "nama_kabkota", "provinsi", "tahun", "data", "p0_aktual", kol]].copy()
        tabel["selisih"] = tabel[kol] - tabel["p0_aktual"]
        tabel = tabel.sort_values(["tahun", "kode_kabkota"], ascending=[False, True])
        st.dataframe(
            tabel, hide_index=True, height=360,
            column_config={
                "kode_kabkota": "Kode",
                "nama_kabkota": "Kabupaten/kota",
                "provinsi": "Provinsi",
                "tahun": st.column_config.NumberColumn("Tahun", format="%d"),
                "data": "Data",
                "p0_aktual": st.column_config.NumberColumn("Aktual (%)", format="%.2f"),
                kol: st.column_config.NumberColumn("Estimasi (%)", format="%.2f"),
                "selisih": st.column_config.NumberColumn("Selisih (%)", format="%+.2f"),
            },
        )
        st.download_button("Unduh tabel (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_estimasi_terfilter.csv", mime="text/csv")

    def tampilkan_form_input(self):
        df = self.loader.load_hasil_estimasi()
        wil = self.loader.daftar_wilayah()
        info = {r.kode_kabkota: r for r in wil.itertuples()}
        rentang = self.meta["rentang_fitur_latih"]
        tl = self.meta["tahun_latih"]

        c1, c2 = st.columns([2, 1])
        kode = c1.selectbox("Kabupaten/kota", list(info), key="rt_kode",
                            format_func=lambda k: f"{info[k].nama_kabkota} · {info[k].provinsi}")
        tahun_list = sorted(df[df.kode_kabkota == kode].tahun.unique(), reverse=True)
        tahun_acuan = c2.selectbox("Isi awal dari data tahun", tahun_list, key="rt_tahun")
        acuan = df[(df.kode_kabkota == kode) & (df.tahun == tahun_acuan)].iloc[0]

        catatan("Nilai awal diambil dari data BPS wilayah dan tahun yang dipilih. Ubah satu atau "
                "beberapa nilai untuk melihat bagaimana estimasi persentase penduduk miskin berubah.")

        with st.form("form_estimasi"):
            kolom = st.columns(3)
            nilai = {}
            for i, f in enumerate(FITUR):
                awal = acuan[f]
                r = rentang[f]
                nilai[f] = kolom[i % 3].number_input(
                    f"{self.label[f]} ({SATUAN[f]})",
                    value=None if awal != awal else float(awal),
                    step=LANGKAH_INPUT[f], format="%.2f",
                    key=f"in_{f}_{kode}_{tahun_acuan}",
                    help=f"Rentang data latih: {angka(r['min'])} – {angka(r['max'])}",
                )
            kirim = st.form_submit_button("Estimasi")

        if kirim:
            st.session_state["hasil_rt"] = {"kode": kode, "tahun": tahun_acuan, "nilai": nilai}
        h = st.session_state.get("hasil_rt")
        if not h or h["kode"] != kode or h["tahun"] != tahun_acuan:
            return
        nilai = h["nilai"]

        # Peringatan input di luar rentang data latih
        kosong = [self.label[f] for f in FITUR if nilai[f] is None]
        luar_global = [f for f in FITUR if nilai[f] is not None
                       and not rentang[f]["min"] <= nilai[f] <= rentang[f]["max"]]
        r_wil = self.loader.rentang_latih_wilayah(kode)
        luar_wil = [f for f in FITUR if nilai[f] is not None and r_wil[f][0] == r_wil[f][0]
                    and not r_wil[f][0] <= nilai[f] <= r_wil[f][1]]
        pesan = []
        if kosong:
            pesan.append("Nilai kosong (ditangani sebagai <i>missing</i> oleh CatBoost): "
                         + ", ".join(kosong))
        for f in luar_global:
            pesan.append(f"{self.label[f]} = {angka(nilai[f])} di luar rentang data latih "
                         f"seluruh wilayah ({angka(rentang[f]['min'])} – {angka(rentang[f]['max'])}).")
        if luar_wil:
            pesan.append(f"Di luar rentang data latih {tl[0]}–{tl[1]} wilayah ini. Model per kab/kota "
                         "memperlakukan nilai tersebut seperti nilai terdekat yang pernah "
                         "dipelajari: " + ", ".join(
                             f"{self.label[f]} ({angka(r_wil[f][0])} – {angka(r_wil[f][1])})"
                             for f in luar_wil))
        if pesan:
            st.markdown('<div class="peringatan"><b>Perhatian</b><ul>'
                        + "".join(f"<li>{p}</li>" for p in pesan) + "</ul></div>",
                        unsafe_allow_html=True)

        p = self.predictor
        model_jenis = "kabupaten" if info[kode].jenis == "Kabupaten" else "kota"
        hasil = {
            "wilayah": p.predict(**nilai, model=kode),
            model_jenis: p.predict(**nilai, model=model_jenis),
            "gabungan": p.predict(**nilai, model="gabungan"),
        }
        nama_model = {"wilayah": f"Model per kab/kota ({info[kode].nama_kabkota})",
                      model_jenis: f"Model {model_jenis}", "gabungan": "Model gabungan"}
        utama = "wilayah" if hasil["wilayah"] else model_jenis
        diubah = any(
            (nilai[f] is None) != (acuan[f] != acuan[f])
            or (nilai[f] is not None and acuan[f] == acuan[f] and abs(nilai[f] - acuan[f]) > 1e-9)
            for f in FITUR)

        kiri, kanan = st.columns([1, 1.5], gap="large")
        with kiri:
            st.markdown(
                f'<div class="hasil-utama"><div class="label">Estimasi persentase penduduk miskin · '
                f'{nama_model[utama]}</div>'
                f'<div class="nilai">{angka(hasil[utama].estimasi)}<small>%</small></div></div>',
                unsafe_allow_html=True)
            baris = "".join(
                f'<tr class="{"utama" if k == utama else ""}"><td>{nama_model[k]}</td>'
                f'<td>{angka(v.estimasi)}%</td></tr>'
                for k, v in hasil.items() if v)
            baris += (f'<tr><td>Persentase aktual BPS {tahun_acuan}'
                      f'{" (sebelum input diubah)" if diubah else ""}</td>'
                      f'<td>{angka(acuan.p0_aktual)}%</td></tr>')
            st.markdown(f'<table class="pembanding">{baris}</table>', unsafe_allow_html=True)

        with kanan:
            pilihan = [k for k, v in hasil.items() if v]
            jelaskan = st.segmented_control(
                "Kontribusi variabel menurut", pilihan, default=pilihan[0], key="rt_jelaskan",
                format_func=lambda k: nama_model[k].split(" (")[0]) or pilihan[0]
            hj = hasil[jelaskan]
            kontrib = sorted(hj.shap.items(), key=lambda x: abs(x[1]))
            fig = go.Figure(go.Bar(
                x=[v for _, v in kontrib], y=[self.label[f] for f, _ in kontrib], orientation="h",
                marker_color=[BATA if v > 0 else AKSEN for _, v in kontrib],
                text=[("+" if v > 0 else "") + angka(v) for _, v in kontrib],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:+.3f}%<extra></extra>",
            ))
            fig.add_vline(x=0, line_color=REDUP, line_width=1)
            # ruang kosong di kiri & kanan agar label angka tidak menabrak nama variabel
            nilai_x = [v for _, v in kontrib]
            lo, hi = min(0, *nilai_x), max(0, *nilai_x)
            jarak = (hi - lo) or 1
            fig.update_xaxes(range=[lo - jarak * 0.22 if lo < 0 else 0, hi + jarak * 0.22])
            fig.update_layout(margin=dict(l=12, r=24, b=12))
            grafik(fig, 340, judul="Kontribusi Variabel terhadap Estimasi",
                   sumbu_x="Kontribusi terhadap estimasi (%)", sumbu_y="Variabel")
            catatan(f"Estimasi {angka(hj.estimasi)}% = nilai dasar model {angka(hj.nilai_dasar)}% "
                    "ditambah jumlah kontribusi keenam variabel (nilai SHAP CatBoost). "
                    "Merah menaikkan estimasi persentase penduduk miskin, hijau menurunkannya.")

    # ------------------------------------------------------- Kontribusi Variabel
    def tampilkan_kontribusi(self):
        kepala("Modul 3", "Kontribusi Variabel",
               "Seberapa besar dan ke arah mana tiap indikator memengaruhi estimasi persentase "
               "penduduk miskin pada masing-masing model CatBoost.")
        tl, tu = self.meta["tahun_latih"], self.meta["tahun_uji"]
        kon = self.loader.load_kontribusi()
        model_ada = [m for m in NAMA_MODEL_KONTRIBUSI if m in set(kon.model)]
        pilih = st.segmented_control("Model", model_ada, default=model_ada[0], key="kon_model",
                                     format_func=NAMA_MODEL_KONTRIBUSI.get) or model_ada[0]
        k = kon[kon.model == pilih]

        c1, c2 = st.columns(2, gap="large")
        for kolom, nama_kolom, judul, sumbu, fmt in (
            (c1, "feature_importance", "Feature Importance", "Feature importance (%)", ".1f"),
            (c2, "mean_abs_shap", "Rata-rata |SHAP| pada Data Uji", "Rata-rata |SHAP| (%)", ".3f"),
        ):
            d = k.sort_values(nama_kolom)
            with kolom:
                fig = go.Figure(go.Bar(
                    x=d[nama_kolom], y=d.label, orientation="h", marker_color=AKSEN,
                    text=[angka(v, int(fmt[1])) for v in d[nama_kolom]],
                    textposition="outside", cliponaxis=False,
                    hovertemplate=f"%{{y}}: %{{x:{fmt}}}%<extra></extra>"))
                fig.update_layout(margin=dict(l=12, r=64, b=12))
                grafik(fig, 340, judul=f"{judul} · Model {NAMA_MODEL_KONTRIBUSI[pilih]}",
                       sumbu_x=sumbu, sumbu_y="Variabel")
        catatan("<i>Feature importance</i> (PredictionValuesChange) menunjukkan rata-rata perubahan "
                "prediksi bila nilai variabel berubah, dinormalisasi menjadi 100%. "
                "Rata-rata |SHAP| menunjukkan besar kontribusi rata-rata tiap variabel "
                f"terhadap estimasi pada data uji {tu[0]}–{tu[-1]}, dalam satuan persen.")

        st.markdown("## Arah pengaruh variabel · model gabungan")
        df = self.loader.load_hasil_estimasi()
        df = df.join(self.predictor.shap_panel(df, "gabungan"))
        f = st.selectbox("Variabel", FITUR, format_func=self.label.get, key="kon_var")
        fig = go.Figure()
        for bag, warna, label in (("latih", "#9DB7B5", "Data latih"), ("uji", OKER, "Data uji")):
            b = df[df.data == bag]
            fig.add_scatter(x=b[f], y=b[f"shap_{f}"], mode="markers", name=label,
                            marker=dict(color=warna, size=6, opacity=0.75,
                                        line=dict(width=0.5, color="#FFFFFF")),
                            text=b.nama_kabkota + " " + b.tahun.astype(str),
                            hovertemplate="%{text}<br>nilai %{x:.2f} · kontribusi %{y:+.3f}%<extra></extra>")
        fig.add_hline(y=0, line_color=REDUP, line_width=1)
        grafik(fig, 420, judul=f"Pengaruh {self.label[f]} terhadap Estimasi (Model Gabungan)",
               sumbu_x=f"{self.label[f]} ({SATUAN[f]})",
               sumbu_y="Kontribusi terhadap estimasi (%)")
        catatan("Setiap titik adalah satu kabupaten/kota pada satu tahun. Titik di atas garis nol "
                "berarti nilai variabel tersebut menaikkan estimasi persentase penduduk miskin, "
                "di bawah garis menurunkannya.")

        st.markdown("## Model per kabupaten/kota")
        wil = self.loader.daftar_wilayah()
        nama = dict(zip(wil.kode_kabkota, wil.nama_kabkota))
        kode = st.selectbox("Kabupaten/kota", list(nama), format_func=nama.get, key="kon_wil")
        imp = self.predictor.importance(kode)
        met = self.loader.load_metrik_per_kabkota()
        m = met[met.kode_kabkota == kode]
        kiri, kanan = st.columns([1.5, 1], gap="large")
        with kiri:
            d = sorted(imp.items(), key=lambda x: x[1])
            fig = go.Figure(go.Bar(
                x=[v for _, v in d], y=[self.label[f] for f, _ in d], orientation="h",
                marker_color=AKSEN, text=[angka(v, 1) for _, v in d],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
            fig.update_layout(margin=dict(l=12, r=64, b=12))
            grafik(fig, 340, judul=f"Feature Importance · {nama[kode]}",
                   sumbu_x="Feature importance (%)", sumbu_y="Variabel")
        with kanan:
            if len(m):
                r = m.iloc[0]
                st.markdown(_tabel_html(
                    ["Evaluasi data uji", "Nilai"],
                    [["RMSE", angka(r.RMSE, 3) + "%"], ["MAE", angka(r.MAE, 3) + "%"],
                     ["MAPE", angka(r["MAPE (%)"]) + "%"], ["R²", angka(r.R2, 3)],
                     ["Baris latih / uji", f"{int(r.n_latih)} / {int(r.n_uji)}"],
                     ["Rentang persentase latih", f"{angka(r.p0_latih_min)} – {angka(r.p0_latih_max)}%"]],
                    kolom_angka=(1,)), unsafe_allow_html=True)
                catatan(f"Model per kab/kota hanya dilatih dengan {int(r.n_latih)} baris "
                        f"({tl[0]}–{tl[1]}), sehingga urutan kepentingan variabelnya bisa berbeda "
                        f"jauh antarwilayah. R² dihitung dari {int(r.n_uji)} baris uji saja; karena "
                        "selisih nilai aktual antartahun uji sangat kecil, galat estimasi yang kecil "
                        "pun dapat membuat R² bernilai negatif. Untuk model per wilayah, RMSE dan MAE "
                        "lebih tepat dijadikan acuan.")

    # ---------------------------------------------------------- Pembaruan Data
    def tampilkan_pembaruan(self):
        kepala("Modul 5", "Pembaruan Data dan Pelatihan Ulang",
               "Masukkan data BPS terbaru (misalnya tahun berikutnya) atau koreksi data lama, "
               "lalu latih ulang seluruh model agar estimasi di dashboard ikut diperbarui.")
        trainer = ModelTrainer(self.loader)
        if pesan := st.session_state.pop("pesan_latih", None):
            st.success(pesan)
        tab_input, tab_latih, tab_kelola = st.tabs(
            ["1 · Input data baru", "2 · Latih ulang model", "3 · Hapus data & kembalikan awal"])
        with tab_input:
            self._tampilkan_input_data(trainer)
        with tab_latih:
            self._tampilkan_latih_ulang(trainer)
        with tab_kelola:
            self._tampilkan_kelola(trainer)

    def _tabel_pilih(self, df, key):
        """Tabel data dengan kotak centang di kolom pertama; kembalikan daftar (kode_kabkota, tahun) terpilih."""
        info = {r.kode_kabkota: r.nama_kabkota for r in self.loader.daftar_wilayah().itertuples()}
        tampil = df.assign(pilih=False, nama_kabkota=df.kode_kabkota.map(info))
        kolom = ["pilih", "kode_kabkota", "nama_kabkota", "tahun"] + FITUR + ["p0"]
        if "status" in df:
            kolom.append("status")
        hasil = st.data_editor(
            tampil[kolom], key=key, hide_index=True, disabled=kolom[1:],
            column_config={"pilih": st.column_config.CheckboxColumn("Pilih", width="small"),
                           "kode_kabkota": "Kode", "nama_kabkota": "Kabupaten/kota",
                           "tahun": st.column_config.NumberColumn("Tahun", format="%d"),
                           "p0": st.column_config.NumberColumn("Persentase miskin (%)", format="%.2f"),
                           "status": "Status", **{f: self.label[f] for f in FITUR}})
        terpilih = hasil[hasil.pilih]
        return list(zip(terpilih.kode_kabkota, terpilih.tahun))

    @staticmethod
    def _muat_ulang(pesan):
        """Kosongkan cache agar semua halaman membaca model & database terbaru, lalu muat ulang."""
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.pop("hasil_rt", None)
        st.session_state["pesan_latih"] = pesan
        st.rerun()

    def _tampilkan_input_data(self, trainer):
        df = self.loader.load_hasil_estimasi()
        wil = self.loader.daftar_wilayah()
        info = {r.kode_kabkota: r for r in wil.itertuples()}
        th_baru = int(df.tahun.max()) + 1

        if pesan := st.session_state.pop("pesan_input", None):
            st.success(pesan)

        st.markdown("### Isi lewat formulir")
        with st.form("form_data_baru", clear_on_submit=True):
            c1, c2 = st.columns([2, 1])
            kode = c1.selectbox("Kabupaten/kota", list(info),
                                format_func=lambda k: f"{info[k].nama_kabkota} · {info[k].provinsi}")
            tahun = c2.number_input("Tahun", min_value=2000, max_value=2100, value=th_baru, step=1)
            kolom = st.columns(3)
            nilai = {f: kolom[i % 3].number_input(f"{self.label[f]} ({SATUAN[f]})", value=None,
                                                  step=LANGKAH_INPUT[f], format="%.2f")
                     for i, f in enumerate(FITUR)}
            nilai["p0"] = kolom[0].number_input("Persentase penduduk miskin (%)", value=None,
                                                step=0.01, format="%.2f")
            simpan = st.form_submit_button("Simpan data")
        if simpan:
            self._simpan_data(trainer, pd.DataFrame([{"kode_kabkota": kode, "tahun": tahun, **nilai}]))

        st.markdown("### Atau unggah file CSV")
        templat = wil[["kode_kabkota", "nama_kabkota"]].assign(tahun=th_baru)
        for k in KOLOM_INPUT[2:]:
            templat[k] = None
        templat = templat[["kode_kabkota", "nama_kabkota", "tahun"] + KOLOM_INPUT[2:]]
        st.download_button(f"Unduh templat CSV (119 kab/kota, tahun {th_baru})",
                           templat.to_csv(index=False).encode("utf-8"),
                           file_name=f"templat_data_{th_baru}.csv", mime="text/csv")
        catatan("Kolom wajib: <code>kode_kabkota, tahun, rls, ahh_l, ahh_p, ppk_l, ppk_p, ikk, p0</code> "
                "(kolom <code>nama_kabkota</code> boleh ada, tidak dipakai). Satuan sama dengan publikasi "
                "BPS: tahun, ribu rupiah/orang/tahun, indeks, dan persen. Baris yang belum diisi "
                "dilewati; indikator yang kosong ditangani CatBoost sebagai <i>missing</i>.")
        berkas = st.file_uploader("File CSV", type=["csv"], label_visibility="collapsed")
        if berkas is not None and st.button("Simpan data dari file"):
            try:
                data = pd.read_csv(berkas, sep=None, engine="python", dtype={"kode_kabkota": str})
            except Exception as e:  # file rusak / bukan CSV
                st.error(f"File tidak dapat dibaca: {e}")
            else:
                self._simpan_data(trainer, data)

        st.markdown("### Data baru yang menunggu pelatihan ulang")
        baru = trainer.baca_data_baru()
        if baru.empty:
            st.info("Belum ada data baru.")
            return
        lama = set(zip(df.kode_kabkota, df.tahun))
        terpilih = self._tabel_pilih(baru.assign(status=[
            "menggantikan data lama" if (k, t) in lama else "data baru"
            for k, t in zip(baru.kode_kabkota, baru.tahun)]), key="pilih_baru")
        c1, c2, _ = st.columns([1.2, 1, 2])
        if c1.button(f"Hapus baris terpilih ({len(terpilih)})", icon=":material/delete:",
                     disabled=not terpilih, key="hapus_baru_pilih"):
            trainer.hapus_data_baru(terpilih)
            st.session_state["pesan_input"] = f"{len(terpilih)} baris data baru dihapus."
            st.rerun()
        if c2.button("Hapus semua data baru", icon=":material/delete_sweep:"):
            trainer.hapus_data_baru()
            st.session_state["pesan_input"] = "Semua data baru dihapus."
            st.rerun()
        catatan("Centang baris yang ingin dihapus. Data di sini belum masuk model; data yang sudah "
                "dilatih dapat dihapus di tab 3.")

    def _simpan_data(self, trainer, data):
        valid, galat = trainer.validasi(data)
        if galat:
            st.error("Sebagian data ditolak:\n\n" + "\n".join(f"- {g}" for g in galat[:20])
                     + (f"\n- … dan {len(galat) - 20} pesan lain" if len(galat) > 20 else ""))
        if len(valid):
            trainer.tambah_data_baru(valid)
            pesan = f"{len(valid)} baris tersimpan. Buka tab “Latih ulang model” untuk memperbarui model."
            if galat:
                st.success(pesan)
            else:
                st.session_state["pesan_input"] = pesan
                st.rerun()
        elif not galat:
            st.warning("Tidak ada baris yang diisi.")

    def _tampilkan_latih_ulang(self, trainer):
        panel = trainer.panel_gabungan()
        train, test = trainer.bagi_waktu(panel)
        tu = sorted(test.tahun.unique())
        n_ubah, n_hapus = trainer.perubahan_tertunda()
        deret_angka([
            ("Perubahan belum dilatih", n_ubah + n_hapus, "",
             f"{n_ubah} baru/berubah · {n_hapus} dihapus"),
            ("Total data setelah digabung", angka(len(panel), 0), "", f"{panel.kode_kabkota.nunique()} kab/kota"),
            ("Data latih", f"{train.tahun.min()}–{train.tahun.max()}", "", f"{angka(len(train), 0)} baris"),
            ("Data uji", f"{tu[0]}–{tu[-1]}", "", f"{angka(len(test), 0)} baris · dua tahun terakhir"),
        ])
        catatan("Pelatihan ulang membentuk kembali 122 model (gabungan, kabupaten, kota, dan 119 model "
                "per kab/kota) memakai hiperparameter hasil <i>random search</i> yang tersimpan, dengan "
                "pembagian berdasarkan waktu: dua tahun terakhir menjadi data uji. Prosesnya sekitar "
                "1–3 menit. Model, hasil evaluasi, dan database lama dicadangkan otomatis.")
        if n_ubah + n_hapus == 0:
            st.info("Tidak ada perubahan data. Model tetap dapat dilatih ulang, tetapi hasilnya akan "
                    "sama dengan model saat ini.")

        if st.button("Latih ulang model", type="primary", icon=":material/model_training:"):
            metrik_lama = self.loader.load_metrik()
            bar = st.progress(0, text="Menyiapkan data…")
            try:
                metrik_baru = trainer.latih_ulang(lambda p, t: bar.progress(p, text=t))
            except Exception as e:
                bar.empty()
                st.error(f"Pelatihan ulang gagal: {e}")
                return
            st.session_state["perbandingan"] = (metrik_lama, metrik_baru)
            self._muat_ulang("Pelatihan ulang selesai. Seluruh halaman kini memakai model baru.")

        if banding := st.session_state.get("perbandingan"):
            lama, baru_m = banding
            gabung = lama.merge(baru_m, on="model", suffixes=("_lama", "_baru"))
            st.markdown("### Evaluasi data uji: sebelum dan sesudah pelatihan ulang")
            st.markdown(_tabel_html(
                ["Model", "RMSE lama", "RMSE baru", "R² lama", "R² baru", "n uji baru"],
                [[html.escape(r.model), angka(r.RMSE_lama, 3), angka(r.RMSE_baru, 3),
                  angka(r.R2_lama, 3), angka(r.R2_baru, 3), int(r.n_baru)] for r in gabung.itertuples()],
                kolom_angka=(1, 2, 3, 4, 5)), unsafe_allow_html=True)
            catatan("Bila tahun data uji berubah (misalnya data tahun baru ditambahkan), metrik lama "
                    "dan baru dihitung pada tahun uji yang berbeda sehingga tidak sebanding langsung.")

        st.markdown("### Simpan hasil secara permanen")
        st.download_button("Unduh model, hasil, dan database (ZIP)", trainer.paket_zip(),
                           file_name="hasil_pelatihan_ulang.zip", mime="application/zip",
                           icon=":material/download:")
        catatan("Di Streamlit Community Cloud, file yang ditulis aplikasi akan hilang saat aplikasi "
                "dimulai ulang. Agar pembaruan permanen, ekstrak ZIP ini ke folder proyek lalu "
                "<i>commit</i> ke GitHub.")

    def _tampilkan_kelola(self, trainer):
        awal = trainer.panel_awal()
        st.markdown("### Data tambahan yang sudah dilatih")
        tambahan = trainer.baca_data_tambahan()
        if tambahan.empty:
            st.info("Belum ada data tambahan; model memakai data awal BPS "
                    f"{awal.tahun.min()}–{awal.tahun.max()}.")
        else:
            kunci_awal = set(zip(awal.kode_kabkota, awal.tahun))
            terpilih = self._tabel_pilih(tambahan.assign(status=[
                "koreksi data awal" if (k, t) in kunci_awal else "data tambahan"
                for k, t in zip(tambahan.kode_kabkota, tambahan.tahun)]), key="pilih_tambahan")
            if st.button(f"Hapus baris terpilih ({len(terpilih)})", icon=":material/delete:",
                         disabled=not terpilih, key="hapus_tambahan_pilih"):
                trainer.hapus_data_tambahan(terpilih)
                st.session_state["pesan_latih"] = (
                    f"{len(terpilih)} baris dikeluarkan dari data. Buka tab “Latih ulang model” "
                    "agar model dilatih tanpa baris tersebut.")
                st.rerun()
            catatan("Baris yang dihapus baru hilang dari model setelah dilatih ulang (tab 2). "
                    "Bila baris itu koreksi data awal, nilai data BPS awal dipakai kembali.")

        if trainer.ada_cadangan():
            st.markdown("### Batalkan pelatihan ulang terakhir")
            if st.button("Kembalikan model sebelum pelatihan ulang terakhir", icon=":material/undo:"):
                trainer.pulihkan_cadangan()
                st.session_state.pop("perbandingan", None)
                self._muat_ulang("Model, hasil, dan database dikembalikan ke versi sebelumnya.")

        st.markdown("### Kembalikan ke kondisi awal")
        st.markdown(
            f"Menghapus **semua** data tambahan dan data baru, lalu mengembalikan model, hasil "
            f"evaluasi, dan database ke hasil pelatihan awal (data BPS {awal.tahun.min()}–"
            f"{awal.tahun.max()}, sama dengan hasil di Google Colab).")
        yakin = st.checkbox("Saya yakin ingin menghapus semua data tambahan", key="yakin_reset")
        if st.button("Kembalikan ke kondisi awal", type="primary", icon=":material/restart_alt:",
                     disabled=not yakin):
            bar = st.progress(0, text="Mengembalikan…")
            try:
                trainer.kembalikan_awal(lambda p, t: bar.progress(p, text=t))
            except Exception as e:
                bar.empty()
                st.error(f"Gagal mengembalikan ke kondisi awal: {e}")
                return
            st.session_state.pop("perbandingan", None)
            st.session_state.pop("yakin_reset", None)
            self._muat_ulang("Dashboard sudah kembali ke kondisi awal (hasil pelatihan Colab).")

    # ---------------------------------------------------------------- Informasi
    def tampilkan_informasi(self):
        meta = self.meta
        kepala("Modul 4", "Informasi",
               "Cara kerja dashboard, metode pemodelan, sumber data, dan hasil evaluasi model.")
        tl, tu = meta["tahun_latih"], meta["tahun_uji"]

        kiri, kanan = st.columns([1.1, 1], gap="large")
        with kiri:
            st.markdown("## Cara kerja")
            st.markdown(f"""
<ol class="langkah">
<li><b>Pengumpulan data</b><span>Lima publikasi BPS tingkat kabupaten/kota, tahun {tl[0]}–{tu[-1]}.</span></li>
<li><b>Penggabungan</b><span>Data disatukan dengan kunci <code>kode_kabkota</code> + <code>tahun</code>
menjadi panel 119 kabupaten/kota × {tu[-1] - tl[0] + 1} tahun.</span></li>
<li><b>Pembagian berdasarkan waktu</b><span>Data latih {tl[0]}–{tl[1]}, data uji {tu[0]}–{tu[-1]}.
Tidak memakai pembagian acak agar model diuji pada tahun yang belum pernah dilihat.</span></li>
<li><b>Pencarian hiperparameter</b><span>Random search dengan validasi silang berurutan waktu,
hanya pada data latih.</span></li>
<li><b>Pelatihan &amp; evaluasi</b><span>Model gabungan, model kabupaten, model kota, dan satu model
per kabupaten/kota dievaluasi pada data uji dengan RMSE, MAE, MAPE, dan R².</span></li>
<li><b>Penyajian</b><span>Model final dan hasil estimasi disimpan, lalu dimuat oleh dashboard ini.</span></li>
<li><b>Pembaruan</b><span>Data BPS terbaru dapat dimasukkan lewat menu Pembaruan Data, lalu model
dilatih ulang dengan pembagian waktu yang sama (dua tahun terakhir sebagai data uji).</span></li>
</ol>""", unsafe_allow_html=True)
        with kanan:
            st.markdown("## Metode: CatBoost Regression")
            st.markdown(
                "CatBoost adalah algoritma *gradient boosting* berbasis pohon keputusan. "
                "Model dibangun bertahap: setiap pohon baru mempelajari sisa kesalahan dari "
                "pohon-pohon sebelumnya. CatBoost memakai pohon simetris (*oblivious trees*) "
                "dan regularisasi untuk mengurangi *overfitting*, serta dapat menangani "
                "nilai kosong secara langsung.\n\n"
                "Karena berbasis pohon, fitur tidak perlu dinormalisasi. Konsekuensinya, model "
                "tidak mengekstrapolasi: untuk nilai input di luar rentang data latih, estimasi "
                "cenderung mendatar pada nilai terdekat yang pernah dipelajari.")
            st.markdown("Kontribusi tiap variabel pada satu estimasi dihitung dengan nilai SHAP "
                        "bawaan CatBoost.")

        st.markdown("## Sumber data")
        # Satu baris per publikasi BPS; variabel dari publikasi yang sama digabung
        var = self.loader.load_variabel()
        sumber = [
            (html.escape(pub),
             ", ".join(f"<code>{k}</code>" for k in g["kode_variabel"])
             + (" (target)" if (g["peran"] == "target").all() else ""),
             html.escape(g["satuan"].iloc[0]))
            for pub, g in var.groupby("sumber", sort=False)
        ]
        st.markdown(_tabel_html(["Publikasi BPS", "Variabel", "Satuan"], sumber), unsafe_allow_html=True)
        catatan("AHH dan pengeluaran per kapita dipakai terpisah untuk laki-laki dan perempuan, "
                "sehingga model memiliki enam variabel prediktor.")

        st.markdown("## Evaluasi pada data uji")
        met = self.loader.load_metrik()
        st.markdown(_tabel_html(
            ["Model", "RMSE (%)", "MAE (%)", "MAPE (%)", "R²", "n"],
            [[html.escape(r["model"]), angka(r["RMSE"], 3), angka(r["MAE"], 3),
              angka(r["MAPE (%)"], 2), angka(r["R2"], 3), int(r["n"])] for _, r in met.iterrows()],
            kolom_angka=(1, 2, 3, 4, 5)), unsafe_allow_html=True)
        mk = self.loader.load_metrik_per_kabkota()
        n_luar = int(mk.di_luar_rentang_latih.sum())
        catatan(f"RMSE dan MAE dalam persen; n = jumlah baris uji. "
                f"Baris “gabungan — subset” adalah model gabungan yang dievaluasi hanya pada kabupaten "
                f"atau kota, agar sebanding dengan model per jenis. Metrik model per kab/kota dihitung "
                f"dari gabungan prediksi 119 model yang masing-masing hanya memprediksi wilayahnya "
                f"sendiri. Pada {n_luar} dari {len(mk)} wilayah, persentase penduduk miskin aktual "
                f"tahun uji berada di luar rentang data latihnya.")

        st.markdown("## Hiperparameter terpilih")
        hp = meta["hiperparameter"]
        nama_hp = ["iterations", "depth", "learning_rate", "l2_leaf_reg", "random_strength"]
        judul = {"gabungan": "Gabungan", "kabupaten": "Kabupaten", "kota": "Kota",
                 "per_kabkota": "Per kab/kota"}
        st.markdown(_tabel_html(
            ["Model"] + [f"<code>{n}</code>" for n in nama_hp],
            [[judul.get(m, m)] + [str(v.get(n, "–")) for n in nama_hp] for m, v in hp.items()],
            kolom_angka=tuple(range(1, len(nama_hp) + 1))), unsafe_allow_html=True)

        versi = meta.get("versi", {})
        if versi:
            ulang = meta.get("pelatihan_ulang")
            catatan("Dilatih dengan " + " · ".join(f"{k} {v}" for k, v in versi.items()) + "."
                    + (f" Terakhir dilatih ulang dari dashboard pada {ulang['waktu'].replace('T', ' ')} "
                       f"({angka(ulang['jumlah_baris'], 0)} baris data)." if ulang else ""))
