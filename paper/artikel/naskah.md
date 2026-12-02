---
title: "[TULIS: judul bahasa Indonesia, huruf kapital di awal kata, tanpa singkatan]"
authors:
  - {name: Dylansius Putra Prasetio, aff: a, corresponding: true, email: "[TULIS: email]"}
  - {name: Nabil Riano Zaky, aff: a, email: "[TULIS: email]"}
  - {name: Muh Misbah Ulhuda, aff: a, email: "[TULIS: email]"}
affiliations:
  a: "[TULIS: Program Studi, Universitas Sebelas Maret, Jl. Ir. Sutami 36A, Surakarta 57126, Indonesia]"
lang: id
decimal: ","
abstrak: |
  [TULIS: abstrak bahasa Indonesia, maksimal sekitar 200 kata, diisi setelah bab Hasil selesai. Isi: masalah,
  desain dua tahap (Percobaan 1 sebagai benchmark, Percobaan 2 sebagai model yang dikembangkan), angka utama, simpulan.]
kata_kunci:
  - Segmentasi paru
  - Rontgen thorax
  - Pergeseran domain
  - Kesiapan penerapan
  - "[TULIS: 1 lagi, mis. Skrining tuberkulosis]"
abstract: |
  [TULIS: terjemahan bahasa Inggris dari abstrak di atas.]
keywords:
  - Lung segmentation
  - Chest X-ray
  - Domain shift
  - Deployment readiness
  - "[TULIS: padanan kata kunci kelima]"
---

<!--
Alur naskah (keputusan 1 Des 2026): Percobaan 2 = hasil utama, Percobaan 1 = benchmark dan alasan desain.
Semua angka memakai placeholder {{...}}, jangan ketik angka hasil secara manual.
Bangun: python paper/artikel/build_paper.py   (cek saja: --check)
-->

# Pendahuluan

[TULIS: beban TB dan peran skrining rontgen thorax; ringkas dari proposal 2.1] [@who2024; @qin2024].

[TULIS: segmentasi paru sebagai langkah awal dan dampak kesalahannya] [@bassi2022].

[TULIS: pergeseran sumber data menurunkan performa; pertanyaan utamanya adalah kesiapan model di sumber baru] [@zhou2023; @xue2023].

[TULIS: celah penelitian. Studi CLAHE umumnya dievaluasi di dalam satu dataset; belum ada evaluasi leave-one-source-out penuh beserta alarm tanpa label] [@mohdisa2021; @wang2024; @mabina2025].

[TULIS: kontribusi, 3 butir: (1) benchmark lintas sumber untuk CLAHE/HE, (2) model dua head + augmentasi kuat yang dirancang dari temuan benchmark, (3) alarm kesiapan tanpa label.]

# Metode

## Data dan Kontrol Kualitas

[TULIS: 3 sumber (Darwin, Montgomery, Shenzhen) dari koleksi Danilov dkk., jumlah citra, konvensi mask berbeda (paru terlihat vs anatomis). QC: 860 kandidat duplikat lintas sumber, 0 terverifikasi.] [@danilov2022].

Empat citra ditandai tetapi tetap dipakai: satu citra Darwin yang memuat kotak anotasi tercetak, dan tiga citra Shenzhen (CHNCXR_0074_0 sampai CHNCXR_0076_0) yang mask-nya diduga terlalu sempit. Pengaruh keempat citra ini diuji terpisah dengan uji sensitivitas (subbab 3.6).

## Protokol Evaluasi

[TULIS: leave-one-source-out, 3 lipatan; kelompok validasi / dalam sumber / sumber asing; 3 seed; Dice per citra dirata-ratakan atas seed; gagal = Dice < 0,90; metrik pendamping IoU, HD95, cakupan] [@maierhein2024].

## Tahap 1: Benchmark (Percobaan 1)

[TULIS: U-Net satu head; skenario S0 tanpa pra-pemrosesan, S1 HE, S2 CLAHE bawaan, S3 CLAHE hasil tuning per lipatan pada data validasi (grid clip limit × ukuran ubin); parameter S3 dari s3_params.csv] [@isensee2021].

## Tahap 2: Model yang Dikembangkan (Percobaan 2)

Lengan E1 dan E2 dirancang setelah hasil Percobaan 1 diketahui, sehingga Percobaan 2 bersifat post-hoc. Parameternya ditetapkan satu kali sebelum pelatihan dan tidak diubah setelah hasil keluar, dan lengan akhir dipilih dari Dice validasi sumber latih, bukan dari sumber asing. Tabel 1 merangkum temuan Percobaan 1 yang mendasari tiap keputusan desain.

[TULIS: E0 = S0 dari Percobaan 1 (tidak dilatih ulang); E1 = dua head (paru terlihat / anatomis), head untuk sumber asing dipilih dari metadata konvensi label; E2 = E1 + augmentasi kuat (rotasi, skala, translasi, gamma, kecerahan, kontras, blur, noise). Rincian arsitektur dan pelatihan dari Huda.]

Table: Temuan Percobaan 1 dan keputusan desain Percobaan 2 yang didasarinya
| Temuan Percobaan 1 | Keputusan pada Percobaan 2 |
|---|---|
| Darwin gagal pada {{tables/T1_gap \| fold=ho_darwin, scenario=S0 \| foreign_failure_rate_pct \| .1f}}% citra karena mask-nya memakai konvensi label yang berbeda | E1: satu head keluaran per konvensi label |
| CLAHE hanya menaikkan Dice sumber asing paling banyak {{tables/T2_scenarios \| fold=ho_darwin, scenario=S2 \| mean_diff_dice \| +.3f}}, dan HE justru merugikan Montgomery | E2: augmentasi kuat sebagai pengganti pra-pemrosesan tetap |
| S0 adalah pembanding yang paling bersih | E0 = S0, dipakai ulang tanpa pelatihan ulang |
| Alarm entropi lemah pada S0 (AUROC {{exp2/main/tables/T5_alarm \| fold=ho_shenzhen, scenario=E0, alarm=A2 \| auroc \| .2f}} di Shenzhen) | Alarm diuji ulang pada model yang lebih baik |

## Analisis Statistik

[TULIS: Wilcoxon berpasangan, IK bootstrap 10.000 ulang, koreksi Holm (Percobaan 1: 9 uji; Percobaan 2: 6 uji), bermakna bila p Holm < 0,05 dan |selisih| ≥ 0,01.]

## Alarm Kesiapan Tanpa Label

[TULIS: A1 jarak histogram, A2 entropi rata-rata 3 seed, tau = persentil 95 skor validasi; aturan siap: gagal ≤ 5% dan penurunan median Dice ≤ 0,02; alarm menyatakan siap bila laju alarm ≤ 10%] [@gonzalez2022].

# Hasil dan Pembahasan

## Benchmark: Pra-pemrosesan Tidak Menutup Celah

[[table: exp1_scenarios | Percobaan 1: perubahan Dice sumber asing tiap skenario pra-pemrosesan terhadap S0 (Holm atas 9 uji)]]

[TULIS: celah besar pada S0; CLAHE S2 hanya bermakna di Darwin ({{tables/T2_scenarios | fold=ho_darwin, scenario=S2 | mean_diff_dice | +.3f}}), HE merugikan Montgomery ({{tables/T2_scenarios | fold=ho_montgomery, scenario=S1 | mean_diff_dice | +.3f}}).]

[[figure: results/figures/F4_clahe_grid.png | [TULIS: keterangan] | 14]]

## Celah Generalisasi Model yang Dikembangkan

[[table: gap | Celah generalisasi per lengan dan sumber asing]]

[TULIS: dengan E2, tingkat gagal Shenzhen turun dari {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E0 | foreign_failure_rate_pct | .1f}}% menjadi {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | foreign_failure_rate_pct | .1f}}%; Darwin tetap karena konvensi label.]

[[figure: results/exp2/main/figures/F2_gap.png | Median Dice dalam sumber dan sumber asing per lengan]]

## Efek Dua Head dan Augmentasi Kuat

[[table: arms | Percobaan 2: perubahan Dice sumber asing terhadap E0 (Holm atas 6 uji)]]

[TULIS: E1 menyumbang sebagian besar perbaikan; E2 dibanding E0 di Shenzhen {{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | +.3f}}.]

[[figure: results/exp2/main/figures/F1_dice_box.png | Sebaran Dice sumber asing per lengan]]

## Alarm Kesiapan Tanpa Label

[[table: readiness | Keputusan kesiapan dari alarm dibandingkan dengan label kesiapan sebenarnya]]

[TULIS: AUROC A2 di Shenzhen naik dari {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E0, alarm=A2 | auroc | .2f}} menjadi {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E2, alarm=A2 | auroc | .2f}}; A1 sekitar 0,5.]

[[figure: results/exp2/main/figures/F3_alarm_e2.png | Skor alarm terhadap Dice pada E2, sumber asing (merah = gagal)]]

## Adaptasi Few-shot untuk Konvensi Label Baru

[TULIS: tingkat gagal Darwin turun menjadi {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=10, model=E2+k | fail_pct_seed_mean | .1f}}% dengan 10 citra adaptasi dan {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=50, model=E2+k | fail_pct_seed_mean | .1f}}% dengan 50 citra.]

[[figure: results/exp2/main/figures/F4_fewshot.png | Adaptasi few-shot E2 (garis: rata-rata 3 seed, pita: rentang seed)]]

## Kasus Gagal, Uji Sensitivitas, dan Keterbatasan

[TULIS: kasus terburuk Darwin (F5): rontgen anak dengan pneumonia, model hanya menandai sebagian paru.]

Pada E2, tiga kasus terburuk Shenzhen adalah tiga rontgen anak posisi AP dengan nomor berurutan. Polanya berbeda dari kegagalan biasa: prediksi untuk CHNCXR_0074_0 menutupi {{exp2/main/tables/T11_flagged_cases | id=shenzhen/CHNCXR_0074_0, scenario=E2 | coverage | .1%}} mask asli, tetapi luasnya {{exp2/main/tables/T11_flagged_cases | id=shenzhen/CHNCXR_0074_0, scenario=E2 | area_error_pct | .0f}}% lebih besar. Pola cakupan hampir penuh dengan luas berlebih ini muncul pada ketiga citra di E0, E1, dan E2, padahal model-model itu dilatih terpisah. Secara visual, mask asli berhenti jauh di atas diafragma. Karena itu kami menduga mask ketiga citra ini terlalu sempit, bukan model yang gagal. Ketiga citra tetap dipakai dan ditandai. Tanpa keempat citra yang ditandai, tingkat gagal E2 di Shenzhen berubah dari {{exp2/main/tables/T10_sensitivity_flagged | fold=ho_shenzhen, scenario=E2 | failure_rate_pct_all | .1f}}% menjadi {{exp2/main/tables/T10_sensitivity_flagged | fold=ho_shenzhen, scenario=E2 | failure_rate_pct_without_flagged | .1f}}%, dan tidak ada label kesiapan yang berubah pada lengan mana pun (Tabel 6). Temuan ini juga menunjukkan bahwa anotasi tidak seragam, bukan hanya antar sumber tetapi juga di dalam satu sumber.

[[table: sensitivity | Uji sensitivitas: tingkat gagal sumber asing dengan dan tanpa citra yang ditandai]]

[[figure: results/exp2/main/figures/F5_worst_e2.png | Tiga kasus terburuk E2 per sumber asing (hijau = mask asli, merah = prediksi) | 13]]

Keterbatasan utama penelitian ini adalah sifat post-hoc Percobaan 2: E1 dan E2 dirancang setelah melihat hasil Percobaan 1 pada sumber asing, sehingga perbaikannya perlu dikonfirmasi pada sumber data keempat yang belum pernah dipakai. [TULIS: keterbatasan lain, mis. hanya 3 sumber, satu arsitektur, resolusi.]

# Kesimpulan

[TULIS: jawab RM1–RM3 dan prospek penelitian lanjutan.]

# Ucapan Terima Kasih {-}

[TULIS: atau hapus bab ini.]

# Deklarasi {-}

**Kontribusi penulis.** DPP: kontrak kode dan penyiapan data, penulisan proposal dan naskah, integrasi, serta review. MMU: implementasi dan pelatihan U-Net, tuning CLAHE, 36 pelatihan Percobaan 1, serta rancangan dan pelatihan Percobaan 2 (dua head, augmentasi kuat, few-shot, alarm A3). NRZ: kontrol kualitas data, protokol evaluasi, alarm A1/A2, analisis statistik, tabel, gambar, dan analisis Percobaan 2.

**Pendanaan.** [TULIS: atau "Penelitian ini tidak menerima pendanaan khusus."]

**Konflik kepentingan.** Para penulis menyatakan tidak ada konflik kepentingan.

**Informasi tambahan.** Tidak ada informasi tambahan untuk artikel ini.

# Ketersediaan Data dan Perangkat Lunak {-}

[TULIS: tautan dataset Danilov dkk. (doi: 10.17632/8gf9vpkhgy.2) dan repositori kode.]

# Daftar Pustaka {-}

[[references]]
