---
title: "[TULIS: judul, huruf kapital di awal kata, tanpa singkatan]"
authors:
  - {name: Dylansius Putra Prasetio, aff: a, corresponding: true, email: "[TULIS: email]"}
  - {name: Nabil Riano Zaky, aff: a, email: "[TULIS: email]"}
  - {name: Muh Misbah Ulhuda, aff: a, email: "[TULIS: email]"}
affiliations:
  a: "[TULIS: Program Studi, Universitas Sebelas Maret, Jl. Ir. Sutami 36A, Surakarta 57126, Indonesia]"
keywords:
  - Lung segmentation
  - Chest X-ray
  - Domain shift
  - Deployment readiness
  - "[TULIS: 1 lagi, mis. Tuberculosis screening]"
decimal: "."
abstract: |
  [TULIS: abstrak, isi setelah bab Hasil selesai. Satu paragraf: masalah, desain dua tahap
  (Percobaan 1 sebagai benchmark, Percobaan 2 sebagai model yang dikembangkan), angka utama, simpulan.]
---

<!--
Alur naskah (keputusan 1 Des 2026): Percobaan 2 = hasil utama, Percobaan 1 = benchmark dan alasan desain.
Semua angka memakai placeholder {{...}}, jangan ketik angka hasil secara manual.
Bangun: python paper/artikel/build_paper.py   (cek saja: --check)
-->

# Introduction

[TULIS: beban TB dan peran skrining rontgen thorax; ringkas dari proposal 2.1] [@who2024; @qin2024].

[TULIS: segmentasi paru sebagai langkah awal dan dampak kesalahannya] [@bassi2022].

[TULIS: pergeseran sumber data menurunkan performa; pertanyaan utamanya adalah kesiapan di sumber baru] [@zhou2023; @xue2023].

[TULIS: celah penelitian. Studi CLAHE umumnya dievaluasi dalam satu dataset; belum ada evaluasi leave-one-source-out penuh beserta alarm tanpa label] [@mohdisa2021; @wang2024; @mabina2025].

[TULIS: kontribusi, 3 butir: (1) benchmark lintas sumber untuk CLAHE/HE, (2) model dua head + augmentasi kuat yang dirancang dari temuan benchmark, (3) alarm kesiapan tanpa label.]

# Method

## Data and Quality Control

[TULIS: 3 sumber (Darwin, Montgomery, Shenzhen) dari Danilov dkk., jumlah citra, konvensi mask berbeda (paru terlihat vs anatomis), QC: kandidat duplikat 860, terverifikasi 0, satu citra ditandai] [@danilov2022].

## Evaluation Protocol

[TULIS: leave-one-source-out, 3 lipatan; kelompok val / in-source / foreign; 3 seed; Dice per citra dirata-ratakan atas seed; gagal = Dice < 0,90; metrik pendamping IoU, HD95, coverage] [@maierhein2024].

## Stage 1: Benchmark (Experiment 1)

[TULIS: U-Net single-head; skenario S0 tanpa pra-proses, S1 HE, S2 CLAHE bawaan, S3 CLAHE hasil tuning per lipatan pada data validasi (grid clip limit × tile); parameter S3 dari s3_params.csv] [@isensee2021].

## Stage 2: Developed Model (Experiment 2)

[TULIS: E0 = S0 dari Percobaan 1 (tidak dilatih ulang); E1 = dua head (visible / anatomical), head untuk sumber asing dipilih dari metadata konvensi label; E2 = E1 + augmentasi kuat. Rincian arsitektur dan parameter augmentasi dari Huda.]

Table: Findings of Experiment 1 and the design decisions they motivated
| Finding in Experiment 1 | Decision in Experiment 2 |
|---|---|
| Darwin fails in {{tables/T1_gap \| fold=ho_darwin, scenario=S0 \| foreign_failure_rate_pct \| .1f}}% of images because its masks follow a different label convention | E1: one output head per label convention |
| CLAHE changes foreign Dice by at most {{tables/T2_scenarios \| fold=ho_darwin, scenario=S2 \| mean_diff_dice \| +.3f}} and HE harms Montgomery | E2: strong augmentation instead of fixed preprocessing |
| S0 is the cleanest reference | E0 = S0, reused without retraining |
| Entropy alarm is weak on S0 (AUROC {{exp2/main/tables/T5_alarm \| fold=ho_shenzhen, scenario=E0, alarm=A2 \| auroc \| .2f}} on Shenzhen) | Re-test the alarm on the improved models |

## Statistical Analysis

[TULIS: Wilcoxon berpasangan, CI bootstrap 10.000 ulang, Holm (Percobaan 1: 9 uji; Percobaan 2: 6 uji), bermakna bila p Holm < 0,05 dan |selisih| ≥ 0,01.]

## Label-free Readiness Alarm

[TULIS: A1 jarak histogram, A2 entropi rata-rata 3 seed, tau = persentil 95 skor validasi, aturan siap: gagal ≤ 5% dan penurunan Dice ≤ 0,02; alarm: laju alarm ≤ 10%] [@gonzalez2022].

# Results and Discussion

## Benchmark: Preprocessing Does Not Close the Gap

[[table: exp1_scenarios | Experiment 1: change in foreign-source Dice of each preprocessing scenario against S0 (Holm over 9 tests)]]

[TULIS: celah besar di S0; CLAHE S2 hanya bermakna di Darwin (+{{tables/T2_scenarios | fold=ho_darwin, scenario=S2 | mean_diff_dice | .3f}}), HE merugikan Montgomery ({{tables/T2_scenarios | fold=ho_montgomery, scenario=S1 | mean_diff_dice | +.3f}}).]

[[figure: results/figures/F4_clahe_grid.png | [TULIS: keterangan] | 14]]

## Generalization Gap of the Developed Model

[[table: gap | Generalization gap per arm and foreign source]]

[TULIS: dengan E2 kegagalan Shenzhen turun dari {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E0 | foreign_failure_rate_pct | .1f}}% ke {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | foreign_failure_rate_pct | .1f}}%; Darwin tetap karena konvensi label.]

[[figure: results/exp2/main/figures/F2_gap.png | Median Dice in-source versus foreign source per arm | 16]]

## Effect of Two Heads and Strong Augmentation

[[table: arms | Experiment 2: change in foreign-source Dice against E0 (Holm over 6 tests)]]

[TULIS: E1 menyumbang sebagian besar perbaikan; E2 vs E0 Shenzhen +{{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f}}.]

[[figure: results/exp2/main/figures/F1_dice_box.png | Foreign-source Dice distribution per arm | 16]]

## Label-free Readiness Alarm

[[table: readiness | Readiness decisions of the alarms against the true readiness label]]

[TULIS: AUROC A2 Shenzhen naik dari {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E0, alarm=A2 | auroc | .2f}} ke {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E2, alarm=A2 | auroc | .2f}}; A1 sekitar 0,5.]

[[figure: results/exp2/main/figures/F3_alarm_e2.png | Alarm score versus Dice on E2, foreign sources (red = failed) | 16]]

## Few-shot Adaptation for a New Label Convention

[TULIS: Darwin turun ke {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=10, model=E2+k | fail_pct_seed_mean | .1f}}% gagal dengan 10 citra dan {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=50, model=E2+k | fail_pct_seed_mean | .1f}}% dengan 50 citra.]

[[figure: results/exp2/main/figures/F4_fewshot.png | Few-shot adaptation of E2 (line: mean of 3 seeds, band: seed range) | 16]]

## Failure Cases and Limitations

[TULIS: kasus terburuk (F5); Shenzhen CHNCXR_0074–0076 kemungkinan masalah anotasi; E1/E2 dirancang setelah melihat Percobaan 1 (post-hoc), perlu sumber keempat.]

# Conclusion

[TULIS: jawab RM1–RM3 dan prospek lanjutan.]

# Acknowledgment {-}

[TULIS: atau hapus bab ini.]

# Declarations {-}

**Author contribution.** [TULIS: Dylan ..., Nabil ..., Huda ...]

**Funding statement.** [TULIS]

**Conflict of interest.** The authors declare no conflict of interest.

**Additional information.** No additional information is available for this paper.

# Data and Software Availability Statements {-}

[TULIS: tautan dataset Danilov dkk. dan repositori kode.]

# References {-}

[[references]]
