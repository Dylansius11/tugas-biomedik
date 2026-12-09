# Hasil yang dipakai di artikel

Branch ini berisi **artikel jadi** (docx dan pdf) beserta **hasil** (tabel, gambar, metrik) yang dikutipnya: *Pengaruh CLAHE dan Konvensi Label terhadap Generalisasi Lintas Sumber Data pada Segmentasi Paru Rontgen Thorax*. Tidak ada kode, data mentah, prediksi, atau checkpoint. Kodenya ada di branch `final/kode`.

Semua hasil berasal dari satu rangkaian pelatihan final yang dijalankan di PC lokal (GPU RTX 4060): Percobaan 1 (36 pelatihan) dan Percobaan 2 (E1, E2, few-shot). Analisis statistiknya dijalankan ulang di Google Colab dan hasilnya identik (selisih terbesar sekitar 1e-14).

## Isi folder

| Folder | Isi | Dipakai di artikel |
|---|---|---|
| `artikel/` | `artikel.docx` dan `artikel.pdf`: naskah jadi, 12 halaman, format templat IJAIN. Semua angka di dalamnya sama dengan CSV di branch ini | Naskah itu sendiri |
| `results/paper/figures/` | Gambar G0 sampai G6 | Gambar 1 sampai 7 |
| `results/paper/tables/` | `excess_location.csv`, letak piksel berlebih pada tiga citra Shenzhen | Bagian Kasus Gagal |
| `results/tables/` | Tabel Percobaan 1 dan tuning CLAHE | `T1_gap`, `T2_scenarios`, `qc_summary` dikutip langsung. `T4_tuning`, `s3_params`, `tuning_*` adalah sumber Gambar 2 |
| `results/exp2/main/tables/` | Tabel Percobaan 2 | `T1_gap`, `T2_arms`, `T3_clinical`, `T5_alarm`, `T6_readiness`, `T7_sample50`, `T8_fewshot`, `T10_sensitivity_flagged`, `T11_flagged_cases` dikutip langsung. `alarm_scores` adalah sumber Gambar 5. `T0_validation` dan `T9_verify` adalah pemeriksaan internal |
| `results/exp2/final_arm.txt` | Lengan final (E2) dan Dice validasi E1 serta E2 | Dasar pemilihan lengan final |
| `results/metrics/` | Metrik per citra, Percobaan 1: `{lipatan}/{skenario}/seed{n}.csv` (4 skenario, 3 lipatan, 3 seed) | Bahan mentah semua tabel Percobaan 1 |
| `results/exp2/main/metrics/` | Metrik per citra, Percobaan 2: `{lengan}/{lipatan}/seed{n}.csv` (E0, E1, E2) | Bahan mentah semua tabel Percobaan 2 |

## Istilah

- Lipatan: `ho_darwin`, `ho_montgomery`, `ho_shenzhen`. Nama ini adalah sumber yang disisihkan sebagai sumber asing.
- Skenario Percobaan 1: S0 tanpa peningkatan kontras, S1 *histogram equalization*, S2 CLAHE bawaan, S3 CLAHE hasil tuning.
- Lengan Percobaan 2: E0 (sama dengan S0), E1 (dua *head*), E2 (E1 dengan augmentasi kuat).

## Yang sengaja tidak ada

Prediksi (`pred.npz`, sekitar 400 MB), checkpoint model, dan citra data. Dataset sumbernya publik (Danilov dkk., Mendeley Data, DOI 10.17632/8gf9vpkhgy.2, CC BY 4.0) dan diunduh lewat skrip di branch kode.
