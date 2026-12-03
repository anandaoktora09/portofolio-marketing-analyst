# Marketing Analytics — Customer Segmentation & Campaign ROI Predictor

Proyek portofolio **Data Analyst / Marketing Analytics** menggunakan dataset [Marketing Analytics (`jackdaoud/marketing-data`)](https://www.kaggle.com/datasets/jackdaoud/marketing-data) (`ifood_df.csv`) yang mencakup analisis eksplorasi (EDA), audit kualitas data, segmentasi pelanggan (K-Means + PCA), pemodelan prediktif (*Gradient Boosting*), dan aplikasi simulasi interaktif berbasis **Streamlit**.

## Ringkasan Temuan Utama

- **Audit & Pembersihan Data:** Menghapus 184 data duplikat persis sehingga populasi akurat menjadi **2.021 pelanggan unik**, serta mengoreksi perhitungan total belanja 6 kategori (`Total_Spend = MntTotal + MntGoldProds` = **1.228.184**) karena `MntRegularProds` bawaan mengandung bug nilai negatif (`-283`).
- **Dominasi Produk & Channel:** Kategori *Wines* (`50,4%`) dan *Meat* (`27,3%`) menyumbang **~77,8%** total pendapatan. *Store* unggul secara volume transaksi (`46,2%`), sedangkan *Catalog* memiliki korelasi terkuat dengan total belanja (`r = 0,79`).
- **Inefisiensi Mass Marketing:** Dengan asumsi `Cost/Kontak = 3` dan `Revenue/Respons = 11`, titik impas (*break-even*) berada di **`27,27%`**. Kampanye massal selalu merugi (`ROI -43,6%` s.d. `-95,3%`), sedangkan penargetan segmen tertentu mampu melewati batas untung.
- **Segmentasi K-Means (`k = 4`, PCA 2D = `78,3%` varians):**
  - **VIP / Affluent (`21,2%` pelanggan):** Menyumbang **49,5% revenue**, *Response Rate* **30,8%**.
  - **Established Families (`23,7%` pelanggan):** Menyumbang **33,6% revenue**, *Response Rate* **11,3%**.
  - **Deal-Hunter Families (`11,3%` pelanggan):** Aktif berburu diskon (`6,3` transaksi promo) & kunjungan web (`7,1`/bulan), *Response Rate* **18,0%**.
  - **Low-Spend Browsers (`43,8%` pelanggan):** Menyumbang **6,7% revenue**, *Response Rate* **9,5%**.
- **Model Prediktif (*Gradient Boosting*, 12 Fitur Ramah-Analis):** Meraih **ROC-AUC `0,881`** pada *test set* (405 pelanggan). Menggunakan *threshold break-even* (`27,3%`), penargetan ke **67 pelanggan** teratas berhasil membalikkan **rugi `-533`** (*mass marketing*) menjadi **untung `+195`**.

## Struktur Proyek

```text
marketing-analytics-portfolio/
├── app.py                              # Aplikasi interaktif Streamlit
├── campaign_response_model.joblib      # Model Gradient Boosting terlatih
├── Portofolio_untuk_Marketing_Analytics.ipynb # Notebook analisis (Google Colab)
├── requirements.txt                    # Dependencies Python
├── data/
│   ├── ifood_df.csv                    # Dataset sumber (Kaggle)
│   └── dictionary.png                  # Kamus fitur asli
└── README.md
```

## Cara Menjalankan Aplikasi Streamlit Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live Demo (Streamlit App)

**Coba aplikasi interaktifnya di sini:** [Marketing Campaign Response & ROI Predictor](https://marketing-campaign-predictor-ananda.streamlit.app/)

Aplikasi web ini dibangun menggunakan **Streamlit** sebagai alat simulasi bagi *Marketing Analyst* untuk mengevaluasi kelayakan target kampanye sebelum mengeluarkan biaya kontak:
- **Input Interaktif (12 Fitur + Asumsi Biaya/Revenue):** Mengatur profil pendapatan, *recency*, *tenure*, jumlah anak, perilaku belanja lintas *channel*, serta asumsi *cost* dan *revenue* kampanye.
- **1-Klik Preset Segmen:** Membandingkan secara instan skenario pelanggan (*Hot VIP Lead*, *VIP (Median)*, *Established Families*, *Deal-Hunter Families*, *Low-Spend Browsers*).
- **Keputusan Berbasis Break-Even ROI:** Model *Gradient Boosting* (`ROC-AUC 0,881`) memprediksi probabilitas respons dan memberi rekomendasi **`LAYAK DITARGET`** atau **`LEWATI DULU (SKIP)`** berdasarkan ambang impas (`Cost / Revenue = 27,3%`).
- **Segmentasi Otomatis & Explainability:** Menampilkan segmen *K-Means* (`k=4`), proyeksi profit untuk 100 pelanggan serupa, serta grafik *Feature Importance*.
