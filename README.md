# Kode: pengaruh CLAHE dan konvensi label terhadap generalisasi lintas sumber data

Branch ini hanya berisi **kode** untuk artikel *Pengaruh CLAHE dan Konvensi Label terhadap Generalisasi Lintas Sumber Data pada Segmentasi Paru Rontgen Thorax* (Komputasi Biomedik, Informatika UNS). Hasil yang dikutip artikel ada di branch `final/hasil`. Dataset tidak disimpan di GitHub.

Studi ini melatih U-Net pada dua sumber rontgen thorax dan mengujinya pada sumber ketiga (*leave-one-source-out*). Percobaan 1 membandingkan empat pra-pemrosesan kontras (S0-S3 dengan CLAHE). Percobaan 2 menguji model dua *head* dengan augmentasi kuat (E1, E2), adaptasi *few-shot*, dan alarm kesiapan tanpa label.

## Tiga notebook Colab

| Notebook | Isi | Dijalankan di Colab? |
|---|---|---|
| `notebooks/colab_training_percobaan1.ipynb` | Tuning CLAHE dan 36 pelatihan Percobaan 1, lengkap dengan langkah menjalankan | Tidak. Dokumentasi. Training asli dijalankan di PC lokal (RTX 4060) |
| `notebooks/colab_training_percobaan2.ipynb` | E1, E2, pemilihan lengan final, dan *few-shot* Percobaan 2 | Tidak. Dokumentasi. Training asli dijalankan di PC lokal |
| `notebooks/colab_analysis.ipynb` | Analisis statistik dan evaluasi dari prediksi yang sudah jadi, lalu dibandingkan dengan hasil artikel | **Ya.** Hasilnya identik dengan hasil lokal (selisih terbesar sekitar 1e-14) |

Notebook training punya saklar `RUN_TRAINING = False`. Ubah menjadi `True` bila ingin melatih ulang (berjam-jam, butuh GPU). Bagian "Hasil asli" di tiap notebook hanya menampilkan berkas dari branch `final/hasil`.

## Menjalankan ulang

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q

bash scripts/download_data.sh                            # sekitar 2 GB dari Mendeley Data, cek SHA-256
python scripts/prepare_data.py                           # data/processed + manifest.csv
```

Jumlah yang harus muncul: Shenzhen 566, Montgomery 138, Darwin 600 (acak seed 42), total 1.304 pasang citra dan *mask*.

Training (GPU, bisa dilanjutkan bila terputus):

```bash
for f in ho_darwin ho_montgomery ho_shenzhen; do python -m cxrseg.tune_clahe --fold $f; done
python scripts/run_all.py          # Percobaan 1: 36 pelatihan
python scripts/run_exp2.py         # Percobaan 2: E1, E2, lengan final, few-shot (sekitar 2 jam di RTX 4060)
```

Analisis (CPU cukup, membaca `pred.npz`):

```bash
python scripts/analyze.py --pred-dir <folder prediksi P1> --out results_baru
python scripts/analyze_exp2.py --mode main --pred-dir <folder prediksi P1> --exp2-dir <folder prediksi P2> --out results_baru/exp2/main
python scripts/qc_data.py --out results_baru
python scripts/sensitivity_flagged.py --out results_baru
python scripts/paper_figures.py                          # gambar artikel G0-G6
```

## Struktur

```
configs/default.yaml   semua parameter eksperimen (satu-satunya sumber angka)
src/cxrseg/            preprocess, model, train, tune_clahe, exp2, evaluate, shift, stats, explain, ...
scripts/               unduh dan siapkan data, training, analisis, QC, gambar
tests/                 pytest
notebooks/             tiga notebook Colab
docs/                  PROTOCOL.md (protokol eksperimen) dan PLAN-PERCOBAAN-2.md
data/                  kosong; diisi oleh skrip unduh (tidak masuk git)
```

## Aturan eksperimen

1. Sumber yang disisihkan hanya dipakai untuk uji sumber asing, bukan untuk validasi, tuning, atau ambang alarm.
2. Tidak ada angka eksperimen di kode di luar `configs/default.yaml`.
3. Hasil negatif dilaporkan apa adanya.

## Data dan lisensi

Koleksi Danilov dkk. (2022), Mendeley Data, DOI 10.17632/8gf9vpkhgy.2, lisensi CC BY 4.0. Prediksi (`pred.npz`, sekitar 400 MB) dan `processed.zip` (sekitar 50 MB) tidak ada di GitHub, karena itu `colab_analysis.ipynb` membacanya dari Google Drive tim.
