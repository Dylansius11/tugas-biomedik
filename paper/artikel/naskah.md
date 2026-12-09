---
title: "Pengaruh CLAHE dan Konvensi Label terhadap Generalisasi Lintas Sumber Data pada Segmentasi Paru Rontgen Thorax"
authors:
  - {name: Dylansius Putra Prasetio, aff: a, corresponding: true, email: "dylansius.putra@gmail.com"}
  - {name: Nabil Riano Zaky, aff: a, email: "nabilriano@gmail.com"}
  - {name: Muh Misbah Ulhuda, aff: a, email: "muhamadhuda33@gmail.com"}
affiliations:
  a: "Program Studi Informatika, Fakultas Teknologi Informasi dan Sains Data, Universitas Sebelas Maret, Jl. Ir. Sutami 36A, Surakarta 57126, Indonesia"
judul_singkat: "Pengaruh CLAHE dan konvensi label pada generalisasi lintas sumber"
lang: id
decimal: ","
abstrak: |
  Model segmentasi paru pada rontgen thorax sering dilatih di satu sumber data lalu dipakai di sumber lain, padahal
  pergeseran sumber dapat menurunkan performanya tanpa diketahui. Penelitian ini menilai kesiapan segmentasi paru lintas
  sumber dalam dua tahap dengan skema *leave-one-source-out* pada tiga sumber (Darwin, Montgomery, Shenzhen). Tahap
  pertama menjadi pembanding: U-Net satu *head* dengan empat perlakuan kontras, yaitu tanpa peningkatan, *histogram
  equalization*, *contrast limited adaptive histogram equalization* (CLAHE) bawaan, dan CLAHE hasil tuning. CLAHE bawaan
  hanya menaikkan Dice Darwin sebesar {{tables/T2_scenarios | fold=ho_darwin, scenario=S2 | mean_diff_dice | .3f}}, dan
  perubahannya di dua sumber lain di bawah ambang efek {{cfg:stats.min_effect_dice | .2f}}, sehingga peningkatan kontras tidak menutup
  celah generalisasi. Tingkat gagal (Dice < {{cfg:metrics.failure_dice | .2f}}) tetap {{tables/T1_gap | fold=ho_darwin, scenario=S0 | foreign_failure_rate_pct | .1f}}%
  di Darwin dan {{tables/T1_gap | fold=ho_shenzhen, scenario=S0 | foreign_failure_rate_pct | .1f}}% di Shenzhen, dan
  penyebab utamanya adalah perbedaan konvensi label antar sumber. Tahap kedua, yang dirancang dari temuan tersebut,
  menambahkan satu *head* per konvensi label dan augmentasi kuat. Model ini menurunkan tingkat gagal Shenzhen menjadi
  {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | foreign_failure_rate_pct | .1f}}% dan menaikkan Dice
  sumber asing di ketiga sumber, tetapi di Darwin, yang konvensi labelnya belum pernah dilihat model, kenaikannya hanya
  {{exp2/main/tables/T2_arms | fold=ho_darwin, arm=E2 | mean_diff_dice | .3f}} dan tingkat gagal tetap
  {{exp2/main/tables/T1_gap | fold=ho_darwin, scenario=E2 | foreign_failure_rate_pct | .1f}}%. Pada Darwin, adaptasi dengan 10 citra berlabel menurunkan tingkat gagal menjadi
  {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=10, model=E2+k | fail_pct_seed_mean | .1f}}%. Alarm berbasis entropi
  prediksi makin berguna saat modelnya lebih baik (luas di bawah kurva ROC, AUROC, Shenzhen
  {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E0, alarm=A2 | auroc | .2f}} menjadi
  {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E2, alarm=A2 | auroc | .2f}}), meski keputusan kesiapannya masih keliru pada sebagian lengan, sedangkan alarm jarak histogram
  tidak berguna. Karena tahap kedua bersifat post-hoc, temuan ini perlu dikonfirmasi pada sumber data keempat.
kata_kunci:
  - Segmentasi paru
  - Rontgen thorax
  - CLAHE
  - Konvensi label
  - Generalisasi lintas sumber data
---

<!--
Alur naskah (keputusan 1 Des 2026): Percobaan 2 = hasil utama, Percobaan 1 = benchmark dan alasan desain.
Semua angka hasil memakai placeholder {{...}} dari results/*.csv, angka pengaturan dari {{cfg:...}}.
Nomor tabel/gambar di teks ditulis tangan: Tabel 1 data, 2 temuan->keputusan, 3 Percobaan 1, 4 celah, 5 lengan,
6 alarm, 7 sensitivitas; Gambar 1 konvensi label, 2 grid CLAHE, 3 celah, 4 sebaran Dice, 5 alarm, 6 few-shot, 7 kasus terburuk.
Bangun: python paper/artikel/build_paper.py   (cek saja: --check)
-->

# Pendahuluan

Tuberkulosis (TB) masih menjadi beban kesehatan besar di Indonesia. Pada 2023 Indonesia menyumbang sekitar 10% kasus TB dunia, kedua setelah India, dan sekitar 14% kasus TB tahun itu diperkirakan belum terdiagnosis [@who2024]. Skrining dengan rontgen thorax membantu menemukan kasus lebih awal, dan kini sering dibantu perangkat lunak deteksi berbantuan komputer. Evaluasi eksternal terhadap dua belas produk komersial seperti ini menunjukkan bahwa pemilihan ambang untuk populasi yang berbeda masih kurang dipahami [@qin2024].

Banyak sistem seperti itu berangkat dari segmentasi paru, yaitu memisahkan area paru dari tulang rusuk, jantung, dan latar. Bagian paru yang terlewat tidak ikut diperiksa, dan kesalahan pada langkah ini terbawa ke langkah sesudahnya. Pada klasifikasi COVID-19, menambahkan segmentasi paru sebelum klasifikasi menaikkan akurasi pada data eksternal, meskipun akurasinya tetap jauh di bawah angka validasi internal [@bassi2022]. Kombinasi U-Net dengan peningkatan kontras sudah banyak dilaporkan memberi Dice tinggi, misalnya pada Shenzhen dan Montgomery [@mabina2025], dengan varian arsitektur seperti *attention* U-Net [@mustapha2025] dan jaringan khusus segmentasi paru [@din2025]. Namun angka-angka tersebut umumnya diukur pada data yang satu sumber dengan data latih.

Model biasanya dilatih di satu tempat lalu dipakai di tempat lain. Sumber data berbeda dalam alat rontgen, paparan, populasi, dan cara anotasi, dan pergeseran sebaran seperti ini diketahui menurunkan performa model [@zhou2023]. Pada deteksi area paru, perbedaan antar dataset tampak pada metadata, tampilan citra, dan fitur jaringan terlatih [@xue2023]. Karena itu, sebelum model dipakai di sumber baru, pertanyaan yang paling berguna adalah apakah model itu sudah siap dipakai di sana, sebaiknya tanpa harus menyiapkan *mask* baru.

Peningkatan kontras, terutama *Contrast Limited Adaptive Histogram Equalization* (CLAHE), adalah pra-pemrosesan yang paling sering dipakai pada rontgen thorax. CLAHE menyetarakan histogram per ubin dan membatasi penguatan dengan *clip limit* [@mohdisa2021]. Manfaatnya tidak seragam: pada segmentasi rontgen tulang belakang efeknya bergantung pada arsitektur [@ahmad2025], pada segmentasi paru JSRT metode lain bisa lebih baik di sebagian struktur [@wang2024], dan pada klasifikasi rontgen CLAHE menaikkan akurasi latih tetapi tidak akurasi validasi [@azhar2025]. Normalisasi adaptif membantu pada data berkontras stabil tetapi tidak pada data yang heterogen [@singthongchai2025]. Untuk mengenali kegagalan tanpa label, jarak pada ruang fitur pernah dipakai untuk mendeteksi kegagalan diam-diam segmentasi lesi COVID-19 pada CT [@gonzalez2022].

Dalam penelusuran kami, belum ada studi yang menguji peningkatan kontras pada segmentasi paru dengan skema *leave-one-source-out* penuh sekaligus menghubungkannya dengan keputusan kesiapan tanpa label. Penelitian ini mengisi celah itu dalam dua tahap. Kontribusinya adalah sebagai berikut.

- Benchmark lintas sumber (Percobaan 1) untuk empat perlakuan kontras, dengan parameter CLAHE yang dituning hanya pada data validasi sumber latih.
- Model yang dikembangkan dari temuan benchmark (Percobaan 2), yaitu U-Net dengan satu *head* per konvensi label dan augmentasi kuat, beserta adaptasi *few-shot* untuk konvensi label baru.
- Alarm tanpa label dan aturan kesiapan yang dievaluasi terhadap kegagalan sebenarnya, termasuk uji sensitivitas terhadap citra yang anotasinya diragukan.

# Metode

## Data dan Kontrol Kualitas

Data berasal dari koleksi citra rontgen thorax dengan *mask* paru dari tiga sumber, yaitu Darwin, Montgomery, dan Shenzhen [@danilov2022]. Shenzhen dan Montgomery berasal dari program skrining TB, sedangkan Darwin berasal dari koleksi COVID-19 dan pneumonia dengan kondisi pengambilan yang beragam, sehingga Darwin berperan sebagai uji tekanan. Darwin diambil {{cfg:data.darwin_sample}} citra secara acak setelah pasangan dengan *mask* kosong dibuang. Semua citra diubah ke *grayscale* {{cfg:data.image_size}}×{{cfg:data.image_size}} piksel dan *mask* dibinerkan. Tabel 1 merangkum ketiga sumber.

Table: Sumber data dan konvensi label
| Sumber | Citra | Rerata luas *mask* | Konvensi label |
|---|---|---|---|
| Darwin | {{tables/qc_summary \| source=darwin \| n_images}} | {{tables/qc_summary \| source=darwin \| mask_area_frac_mean \| .1%}} | paru anatomis |
| Montgomery | {{tables/qc_summary \| source=montgomery \| n_images}} | {{tables/qc_summary \| source=montgomery \| mask_area_frac_mean \| .1%}} | paru terlihat |
| Shenzhen | {{tables/qc_summary \| source=shenzhen \| n_images}} | {{tables/qc_summary \| source=shenzhen \| mask_area_frac_mean \| .1%}} | paru terlihat |

Konvensi label ditentukan dari pemeriksaan visual *mask* asli. *Mask* Darwin mencakup paru anatomis, termasuk bagian di belakang jantung dan diafragma, sedangkan Montgomery dan Shenzhen hanya menandai paru yang terlihat. Perbedaan ini terlihat pada contoh di Gambar 1 dan pada rerata luas *mask* di Tabel 1. Kandidat duplikat lintas sumber dicari dengan *perceptual hash*, lalu diverifikasi dengan korelasi piksel; tidak ada kandidat yang terbukti duplikat. Lima citra ditandai tetapi tetap dipakai: satu citra Darwin yang memuat kotak anotasi tercetak, tiga citra Shenzhen (CHNCXR_0074_0 sampai CHNCXR_0076_0) yang menjadi kasus terburuk dengan pola yang tidak biasa, dan satu citra Shenzhen (CHNCXR_0455_1) yang *mask*-nya tampak hanya menutup bagian atas paru. Pengaruh kelima citra ini diuji terpisah (subbab 3.6).

[[figure: results/paper/figures/G0_convention.png | Contoh *mask* asli per sumber (citra uji dengan luas *mask* paling dekat dengan median sumbernya). *Mask* Darwin mencakup paru di belakang jantung dan diafragma, sedangkan Montgomery dan Shenzhen berhenti di tepi jantung dan diafragma]]

## Protokol Evaluasi

Evaluasi memakai skema *leave-one-source-out* dengan tiga lipatan. Tiap sumber dibagi menjadi 80% latih, 10% validasi, dan 10% uji dalam sumber. Pada tiap lipatan, dua sumber menjadi data latih dan validasi, sedangkan sumber ketiga seluruhnya menjadi uji sumber asing. Sumber asing tidak pernah dipakai untuk validasi, tuning, maupun penentuan ambang alarm. Selisih median Dice antara uji dalam sumber dan uji sumber asing disebut celah generalisasi.

Prediksi diberi ambang {{cfg:postprocess.threshold | .1f}}, dipertahankan {{cfg:postprocess.keep_components}} komponen terbesar, ditutup dengan operasi *closing* {{cfg:postprocess.closing_kernel}}×{{cfg:postprocess.closing_kernel}}, lalu lubangnya diisi. Setiap citra dinilai dengan Dice, *intersection over union* (IoU), jarak Hausdorff persentil ke-95 (HD95), cakupan paru (bagian *mask* asli yang tertutup prediksi), dan galat luas, mengikuti anjuran memasangkan metrik tumpang tindih dengan metrik jarak batas [@maierhein2024]. Setiap konfigurasi dilatih dengan tiga *seed* ({{cfg:train.seeds.0}}, {{cfg:train.seeds.1}}, {{cfg:train.seeds.2}}), dan Dice per citra dirata-ratakan atas *seed*. Sebuah citra dinyatakan gagal bila Dice rata-ratanya di bawah {{cfg:metrics.failure_dice | .2f}}.

## Tahap 1: Benchmark (Percobaan 1)

Model dasar adalah U-Net empat tingkat ({{cfg:train.filters.0}} sampai {{cfg:train.filters.3}} filter, *bottleneck* {{cfg:train.bottleneck}}) dengan satu *head* keluaran, *loss* BCE ditambah Dice, optimizer Adam dengan *learning rate* {{cfg:train.lr}}, *batch* {{cfg:train.batch_size}}, maksimal {{cfg:train.max_epochs}} epoch, dan *early stopping* setelah {{cfg:train.early_stop_patience}} epoch. Konfigurasi sederhana yang konsisten dipilih karena U-Net yang dikonfigurasi baik sudah menjadi pembanding kuat [@isensee2021]. Augmentasi hanya geometris (rotasi sampai {{cfg:train.augmentation.rotation_deg}} derajat, skala {{cfg:train.augmentation.scale.0 | .1f}} sampai {{cfg:train.augmentation.scale.1 | .1f}}) agar tidak bercampur dengan efek kontras.

Empat skenario kontras dibandingkan: S0 tanpa peningkatan, S1 *histogram equalization* global, S2 CLAHE bawaan (*clip limit* {{cfg:clahe_default.clip_limit | .1f}}, grid {{cfg:clahe_default.tile_grid.0}}×{{cfg:clahe_default.tile_grid.1}}), dan S3 CLAHE hasil tuning. Untuk S3, dua belas kombinasi *clip limit* dan ukuran grid dicoba pada tiap lipatan, dan kombinasi dengan Dice validasi sumber latih tertinggi dipakai. Total ada 36 pelatihan (4 skenario × 3 lipatan × 3 *seed*).

## Tahap 2: Model yang Dikembangkan (Percobaan 2)

Lengan E1 dan E2 dirancang setelah hasil Percobaan 1 diketahui, sehingga Percobaan 2 bersifat post-hoc. Parameternya ditetapkan satu kali sebelum pelatihan dan tidak diubah setelah hasil keluar, dan lengan akhir dipilih dari Dice validasi sumber latih, bukan dari sumber asing. Tabel 2 merangkum temuan Percobaan 1 yang mendasari tiap keputusan desain.

Table: Temuan Percobaan 1 dan keputusan desain Percobaan 2 yang didasarinya
| Temuan Percobaan 1 | Keputusan pada Percobaan 2 |
|---|---|
| Darwin gagal pada {{tables/T1_gap \| fold=ho_darwin, scenario=S0 \| foreign_failure_rate_pct \| .1f}}% citra; prediksi hanya menutup {{tables/T1_gap \| fold=ho_darwin, scenario=S0 \| foreign_median_coverage \| .1%}} *mask* karena konvensi labelnya berbeda | E1: satu *head* keluaran per konvensi label |
| CLAHE hanya menaikkan Dice sumber asing paling banyak {{tables/T2_scenarios \| fold=ho_darwin, scenario=S2 \| mean_diff_dice \| +.3f}}, dan HE justru merugikan Montgomery | E2: augmentasi kuat sebagai pengganti pra-pemrosesan tetap |
| S0 adalah pembanding yang paling bersih | E0 = S0, dipakai ulang tanpa pelatihan ulang |
| Alarm entropi lemah pada S0 (luas di bawah kurva ROC, AUROC, {{exp2/main/tables/T5_alarm \| fold=ho_shenzhen, scenario=E0, alarm=A2 \| auroc \| .2f}} di Shenzhen) | Alarm diuji ulang pada model yang lebih baik |

E0 adalah model S0 dari Percobaan 1. E1 memakai U-Net yang sama dengan dua *head* keluaran, yaitu paru terlihat dan paru anatomis. Setiap citra latih hanya melatih *head* yang sesuai dengan konvensi sumbernya. *Head* untuk sumber asing dipilih dari metadata konvensi label, bukan dari citranya; bila konvensi itu belum pernah dilatih, seperti pada lipatan Darwin, dipakai *head* paru terlihat. E2 adalah E1 ditambah augmentasi kuat: rotasi sampai {{cfg:exp2.strong_aug.rotation_deg}} derajat, skala {{cfg:exp2.strong_aug.scale.0 | .2f}} sampai {{cfg:exp2.strong_aug.scale.1 | .2f}}, gamma {{cfg:exp2.strong_aug.gamma.0 | .1f}} sampai {{cfg:exp2.strong_aug.gamma.1 | .1f}}, kontras {{cfg:exp2.strong_aug.contrast.0 | .2f}} sampai {{cfg:exp2.strong_aug.contrast.1 | .2f}}, serta *blur* dan *noise* masing-masing dengan peluang {{cfg:exp2.strong_aug.blur_p | .2f}}. Jadwal latih, *seed*, dan *early stopping* sama dengan Percobaan 1 dengan citra S0.

Untuk konvensi label yang belum pernah dilihat, E2 diadaptasi secara *few-shot* dengan k ∈ {5, 10, 20, 50} citra berlabel dari split latih sumber baru, selama {{cfg:exp2.fewshot.iters}} iterasi dengan *learning rate* {{cfg:exp2.fewshot.lr}} tanpa *early stopping*. Data latih lama ikut diputar ulang agar model tidak lupa, dan evaluasi dilakukan pada split validasi dan uji sumber baru yang tidak pernah dipakai adaptasi.

## Analisis Statistik

Perbandingan tiap perlakuan terhadap pembandingnya pada sumber asing memakai uji Wilcoxon berpasangan per citra, ditambah selisih rata-rata Dice dengan interval kepercayaan (IK) 95% hasil *bootstrap* {{cfg:stats.bootstrap}} pengambilan ulang. Nilai p dikoreksi dengan metode Holm atas 9 uji pada Percobaan 1 (S1 sampai S3 terhadap S0 di tiga sumber) dan 6 uji pada Percobaan 2 (E1 dan E2 terhadap E0 di tiga sumber). Selisih dianggap bermakna bila p Holm di bawah {{cfg:stats.alpha | .2f}} dan besarnya minimal {{cfg:stats.min_effect_dice | .2f}} Dice.

## Alarm Kesiapan Tanpa Label

Setiap citra diberi dua skor tanpa *mask*. Alarm A1 adalah jarak Wasserstein antara histogram citra dan histogram gabungan citra latih. Alarm A2 adalah rata-rata entropi peta probabilitas model, dirata-ratakan atas tiga *seed*. Ambang alarm adalah persentil ke-{{cfg:readiness.alarm_percentile}} skor pada citra validasi sumber latih. Dengan *mask*, sebuah sumber dinyatakan siap bila tingkat gagalnya paling tinggi {{cfg:readiness.max_failure_rate | .0%}} dan median Dice turun paling banyak {{cfg:readiness.max_median_dice_drop | .2f}} dari uji dalam sumber. Tanpa *mask*, alarm menyatakan siap bila paling banyak {{cfg:readiness.max_alarm_rate | .0%}} citra beralarm. Alarm dinilai dengan AUROC per citra terhadap kegagalan, kecocokan keputusan kesiapan, dan {{cfg:stats.sample_repeats}} sampel acak berisi {{cfg:stats.sample_size_check}} citra untuk melihat apakah sedikit citra tanpa *mask* sudah cukup. Pendekatan ini mengikuti gagasan deteksi kegagalan diam-diam tanpa label [@gonzalez2022].

## Lingkungan Komputasi dan Reproduksi

Seluruh pelatihan model (36 pelatihan Percobaan 1, 18 pelatihan Percobaan 2, dan adaptasi *few-shot*) dijalankan di komputer lokal dengan GPU NVIDIA RTX 4060. Analisis statistik, evaluasi per citra, dan kontrol kualitas data dijalankan ulang di Google Colab dari prediksi yang sudah disimpan, tanpa melatih ulang model, memakai notebook colab_analysis.ipynb. Dua notebook lain, colab_training_percobaan1.ipynb dan colab_training_percobaan2.ipynb, mendokumentasikan langkah dan perintah pelatihan Percobaan 1 dan 2 beserta cara menjalankannya ulang. Kedua notebook itu tidak dijalankan di Colab: sel pelatihannya dimatikan secara bawaan, dan hasil pelatihan yang dilaporkan berasal dari komputer lokal. Tabel hasil dari Colab dibandingkan berkas demi berkas dengan tabel hasil lokal: tabel benchmark Percobaan 1, tabel hasil Percobaan 2, dan tabel kontrol kualitas semuanya identik, dengan selisih numerik terbesar sekitar 10⁻¹⁴. Angka pada naskah ini dengan demikian dapat direproduksi dari prediksi tersimpan tanpa GPU.

# Hasil dan Pembahasan

## Benchmark: Pra-pemrosesan Tidak Menutup Celah

Pada S0, celah generalisasi besar di dua dari tiga sumber asing. Median Dice turun {{tables/T1_gap | fold=ho_darwin, scenario=S0 | generalization_gap | .3f}} di Darwin dan {{tables/T1_gap | fold=ho_shenzhen, scenario=S0 | generalization_gap | .3f}} di Shenzhen, dengan tingkat gagal {{tables/T1_gap | fold=ho_darwin, scenario=S0 | foreign_failure_rate_pct | .1f}}% dan {{tables/T1_gap | fold=ho_shenzhen, scenario=S0 | foreign_failure_rate_pct | .1f}}%. Montgomery hanya turun {{tables/T1_gap | fold=ho_montgomery, scenario=S0 | generalization_gap | .3f}}.

[[table: exp1_scenarios | Percobaan 1: perubahan Dice sumber asing tiap skenario pra-pemrosesan terhadap S0 (Holm atas 9 uji)]]

Peningkatan kontras tidak menutup celah ini (Tabel 3). CLAHE bawaan bermakna hanya di Darwin ({{tables/T2_scenarios | fold=ho_darwin, scenario=S2 | mean_diff_dice | +.3f}}), CLAHE hasil tuning juga hanya di Darwin ({{tables/T2_scenarios | fold=ho_darwin, scenario=S3 | mean_diff_dice | +.3f}}), dan *histogram equalization* justru menurunkan Dice Montgomery ({{tables/T2_scenarios | fold=ho_montgomery, scenario=S1 | mean_diff_dice | +.3f}}). Tingkat gagal Darwin tetap di atas 95% pada semua skenario. Tuning CLAHE juga hampir tidak membedakan kombinasi: Dice validasi kedua belas kombinasi nyaris sama pada tiap lipatan (Gambar 2), sehingga pemilihan parameter tidak bisa menjadi sumber perbaikan besar.

[[figure: results/paper/figures/G1_clahe_grid.png | Dice validasi dua belas kombinasi clip limit dan ukuran grid CLAHE per lipatan; kotak bergaris tebal adalah kombinasi terpilih]]

Penyebab utama kegagalan bukan kontras, melainkan konvensi label. Pada lipatan Darwin, prediksi S0 hanya menutupi {{tables/T1_gap | fold=ho_darwin, scenario=S0 | foreign_median_coverage | .1%}} *mask* asli (median), karena model menggambar paru terlihat sedangkan *mask* Darwin menandai paru anatomis. Sebaliknya pada lipatan Shenzhen, model yang ikut belajar dari Darwin menggambar paru terlalu luas: prediksi menutupi {{tables/T1_gap | fold=ho_shenzhen, scenario=S0 | foreign_median_coverage | .1%}} *mask* asli, tetapi median luasnya {{tables/T1_gap | fold=ho_shenzhen, scenario=S0 | foreign_median_area_error_pct | .0f}}% lebih besar. Temuan inilah yang mendasari desain Percobaan 2 (Tabel 2).

## Celah Generalisasi Model yang Dikembangkan

[[table: gap | Celah generalisasi per lengan dan sumber asing]]

Dengan E2, celah di Montgomery dan Shenzhen praktis hilang (Tabel 4, Gambar 3). Celah Shenzhen turun dari {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E0 | generalization_gap | .3f}} menjadi {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | generalization_gap | .3f}}, dan tingkat gagalnya dari {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E0 | foreign_failure_rate_pct | .1f}}% menjadi {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | foreign_failure_rate_pct | .1f}}%. Median HD95 Shenzhen juga turun dari {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E0 | foreign_median_hd95 | .1f}} menjadi {{exp2/main/tables/T1_gap | fold=ho_shenzhen, scenario=E2 | foreign_median_hd95 | .1f}} piksel. Celah di Darwin tetap sekitar {{exp2/main/tables/T1_gap | fold=ho_darwin, scenario=E2 | generalization_gap | .2f}}, karena konvensi paru anatomis tidak pernah dilatih pada lipatan itu.

[[figure: results/paper/figures/G2_gap.png | Median Dice dalam sumber (lingkaran kosong) dan sumber asing (lingkaran isi) per lengan; Δ adalah celah generalisasi]]

## Efek Dua Head dan Augmentasi Kuat

[[table: arms | Percobaan 2: perubahan Dice sumber asing terhadap E0 (Holm atas 6 uji)]]

E2 lebih baik secara bermakna daripada E0 di ketiga sumber asing (Tabel 5, Gambar 4), dengan selisih terbesar di Shenzhen ({{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | +.3f}}) dan Montgomery ({{exp2/main/tables/T2_arms | fold=ho_montgomery, arm=E2 | mean_diff_dice | +.3f}}). Di Darwin selisihnya ({{exp2/main/tables/T2_arms | fold=ho_darwin, arm=E2 | mean_diff_dice | +.3f}}) hanya sedikit di atas batas kebermaknaan dan tidak mengubah tingkat gagal. Sebagian besar perbaikan berasal dari *head* per konvensi: E1 saja sudah menaikkan Dice Shenzhen {{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E1 | mean_diff_dice | +.3f}}, dan augmentasi kuat menambah sisanya. Penurunan tingkat gagal Shenzhen dari E0 ke E2 sebesar {{exp2/main/tables/T3_clinical | fold=ho_shenzhen, arm=E2 | failure_diff_vs_e0_pct | .1f}} poin persentase (IK 95% {{exp2/main/tables/T3_clinical | fold=ho_shenzhen, arm=E2 | failure_diff_ci_low_pct | .1f}} sampai {{exp2/main/tables/T3_clinical | fold=ho_shenzhen, arm=E2 | failure_diff_ci_high_pct | .1f}}), sedangkan penurunan di Montgomery ({{exp2/main/tables/T3_clinical | fold=ho_montgomery, arm=E2 | failure_diff_vs_e0_pct | .1f}} poin) belum pasti karena IK-nya melewati nol.

Hasil ini menegaskan temuan Percobaan 1. Masalah terbesar lintas sumber adalah perbedaan definisi label, yang tidak dapat diperbaiki oleh pra-pemrosesan apa pun. Memisahkan konvensi label di tingkat keluaran model jauh lebih efektif daripada mengubah tampilan citra.

[[figure: results/paper/figures/G3_dice_box.png | Sebaran Dice per citra pada sumber asing; angka di bawah lengan adalah tingkat gagal. Skala sumbu tegak panel (a) berbeda dari (b) dan (c)]]

## Alarm Kesiapan Tanpa Label

[[table: readiness | Keputusan kesiapan dari alarm dibandingkan dengan label kesiapan sebenarnya]]

Alarm A2 makin berguna saat modelnya lebih baik. AUROC A2 di Shenzhen naik dari {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E0, alarm=A2 | auroc | .2f}} pada E0 menjadi {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E2, alarm=A2 | auroc | .2f}} pada E2, dan di Darwin dari {{exp2/main/tables/T5_alarm | fold=ho_darwin, scenario=E0, alarm=A2 | auroc | .2f}} menjadi {{exp2/main/tables/T5_alarm | fold=ho_darwin, scenario=E2, alarm=A2 | auroc | .2f}} (Gambar 5). Pada E1, keputusan kesiapan A2 benar di semua sumber asing (Tabel 6). Pada E1 Shenzhen, misalnya, alarm menyala pada {{exp2/main/tables/T6_readiness | alarm=A2, fold=ho_shenzhen, scenario=E1, group=foreign | alarm_rate_pct | .1f}}% citra dengan tingkat gagal {{exp2/main/tables/T6_readiness | alarm=A2, fold=ho_shenzhen, scenario=E1, group=foreign | failure_rate_pct | .1f}}%. Kesalahan A2 pada E2 Shenzhen terjadi di dekat batas: tingkat gagal {{exp2/main/tables/T6_readiness | alarm=A2, fold=ho_shenzhen, scenario=E2, group=foreign | failure_rate_pct | .1f}}% sedikit di atas batas {{cfg:readiness.max_failure_rate | .0%}}, sedangkan alarm hanya {{exp2/main/tables/T6_readiness | alarm=A2, fold=ho_shenzhen, scenario=E2, group=foreign | alarm_rate_pct | .1f}}%. Keputusan dari {{cfg:stats.sample_size_check}} citra acak sama dengan keputusan dari seluruh citra pada {{exp2/main/tables/T7_sample50 | fold=ho_shenzhen, scenario=E2, alarm=A2 | decision_agreement_pct | .0f}}% sampel di kasus tersebut, sehingga sedikit citra tanpa *mask* sudah cukup.

Alarm A1 tidak berguna: AUROC-nya sekitar 0,5 di semua lengan, misalnya {{exp2/main/tables/T5_alarm | fold=ho_shenzhen, scenario=E2, alarm=A1 | auroc | .2f}} pada E2 Shenzhen. A1 hanya mengukur perbedaan gaya citra, bukan kemampuan model, sehingga di Montgomery alarm ini menyala pada {{exp2/main/tables/T6_readiness | alarm=A1, fold=ho_montgomery, scenario=E2, group=foreign | alarm_rate_pct | .1f}}% citra meskipun E2 sudah siap. Sebagai pembanding eksploratif, alarm A3 yang menggabungkan sembilan faktor penjelas memberi AUROC {{exp2/main/tables/T5_alarm | fold=ho_darwin, scenario=E2, alarm=A3 | auroc | .2f}} di Darwin, tetapi menyala pada {{exp2/main/tables/T5_alarm | fold=ho_montgomery, scenario=E2, alarm=A3 | alarm_rate_pct | .1f}}% citra Montgomery yang sebenarnya siap, sehingga belum layak dipakai berdiri sendiri.

[[figure: results/paper/figures/G4_alarm_e2.png | Skor alarm terhadap Dice per citra pada E2 di sumber asing; segitiga merah adalah citra gagal, garis titik-titik adalah ambang alarm]]

## Adaptasi Few-shot untuk Konvensi Label Baru

Karena *head* per konvensi tidak menolong konvensi yang belum pernah dilihat, Darwin diadaptasi dengan sedikit citra berlabel. Tingkat gagal Darwin turun dari {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=0, model=E2 | fail_pct_seed_mean | .1f}}% tanpa adaptasi (dihitung pada citra validasi dan uji Darwin yang tidak dipakai adaptasi, sehingga sedikit berbeda dari angka seluruh citra di Tabel 4) menjadi {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=10, model=E2+k | fail_pct_seed_mean | .1f}}% dengan 10 citra dan {{exp2/main/tables/T8_fewshot | fold=ho_darwin, k=50, model=E2+k | fail_pct_seed_mean | .1f}}% dengan 50 citra (rata-rata tiga *seed*, Gambar 6). Montgomery sudah tidak gagal sejak k = 5, sedangkan Shenzhen tidak berubah (sekitar {{exp2/main/tables/T8_fewshot | fold=ho_shenzhen, k=50, model=E2+k | fail_pct_seed_mean | .0f}}%) karena konvensinya sudah dilatih. Jadi untuk sumber dengan konvensi label baru, menyiapkan beberapa puluh *mask* jauh lebih efektif daripada mengubah pra-pemrosesan.

[[figure: results/paper/figures/G5_fewshot.png | Tingkat gagal setelah adaptasi few-shot E2 dengan k citra berlabel dari sumber baru (garis: rata-rata 3 seed, pita: rentang seed, ×: E0) | 12.5]]

## Kasus Gagal, Uji Sensitivitas, dan Keterbatasan

Kasus terburuk Darwin adalah rontgen anak dengan pneumonia, ketika model hanya menandai sebagian paru (Gambar 7). Pada E2, tiga kasus terburuk Shenzhen adalah tiga rontgen anak posisi AP dengan nomor berurutan, dan polanya berbeda dari kegagalan biasa. Prediksi untuk CHNCXR_0074_0 menutupi {{exp2/main/tables/T11_flagged_cases | id=shenzhen/CHNCXR_0074_0, scenario=E2 | coverage | .1%}} *mask* asli, tetapi luasnya {{exp2/main/tables/T11_flagged_cases | id=shenzhen/CHNCXR_0074_0, scenario=E2 | area_error_pct | .0f}}% lebih besar, dan pola yang sama muncul pada ketiga citra di E0, E1, dan E2. Rata-rata {{paper/tables/excess_location | id=semua | medial_pct | .0f}}% piksel berlebih berada di sisi tengah, yaitu antara tepi dalam *mask* asli dan garis tengah tubuh, dan hanya {{paper/tables/excess_location | id=semua | vertical_pct | .0f}}% di atas atau di bawah *mask*. Data ini tidak dapat memastikan apakah *mask* asli terlalu sempit di sisi mediastinum atau model yang melebar ke mediastinum. Dugaan kami lebih ke yang kedua: tepi dalam prediksi lurus mengikuti tulang belakang, dan pada lipatan ini model ikut belajar dari Darwin, yang banyak memuat rontgen anak dengan konvensi paru anatomis. Bila dugaan ini benar, perbedaan konvensi label dapat terbawa ke sumber lain melalui kelompok pasien tertentu. Karena itu ketiga citra ditandai untuk ditinjau, bukan dibuang. Tanpa kelima citra yang ditandai, tingkat gagal E2 di Shenzhen berubah dari {{exp2/main/tables/T10_sensitivity_flagged | fold=ho_shenzhen, scenario=E2 | failure_rate_pct_all | .1f}}% menjadi {{exp2/main/tables/T10_sensitivity_flagged | fold=ho_shenzhen, scenario=E2 | failure_rate_pct_without_flagged | .1f}}%, dan tidak ada label kesiapan yang berubah pada lengan mana pun (Tabel 7).

[[table: sensitivity | Uji sensitivitas: tingkat gagal sumber asing dengan dan tanpa citra yang ditandai]]

[[figure: results/paper/figures/G6_worst_e2.png | Tiga kasus terburuk E2 per sumber asing (garis kuning: mask asli, garis putus-putus merah muda: prediksi E2)]]

Penelitian ini memiliki beberapa keterbatasan. Pertama, Percobaan 2 bersifat post-hoc: E1 dan E2 dirancang setelah melihat hasil Percobaan 1 pada sumber asing, sehingga perbaikannya perlu dikonfirmasi pada sumber data keempat yang belum pernah dipakai. Kedua, hanya ada tiga sumber, sehingga hubungan antara jarak sumber dan celah generalisasi tidak dapat diuji secara statistik. Ketiga, konvensi label ditentukan dari pemeriksaan visual, dan *head* untuk sumber baru dipilih dari metadata yang di dunia nyata belum tentu tersedia. Keempat, hanya satu arsitektur dengan resolusi {{cfg:data.image_size}}×{{cfg:data.image_size}} yang diuji, dan metadata pasien tidak tersedia sehingga pembagian dalam sumber tidak dapat dipisahkan per pasien. Risiko terakhir ini tidak menyentuh uji sumber asing yang menjadi dasar kesimpulan utama.

# Kesimpulan

Segmentasi paru yang bagus di sumber latih belum tentu siap di sumber baru. Pada benchmark lintas sumber, U-Net satu *head* gagal pada hampir semua citra Darwin dan separuh citra Shenzhen, dan peningkatan kontras, termasuk CLAHE yang dituning, tidak menutup celah tersebut. Penyebab utamanya adalah perbedaan konvensi label antar sumber. Model dengan satu *head* per konvensi dan augmentasi kuat menghilangkan celah di sumber yang konvensinya sudah dikenal, sedangkan untuk konvensi baru diperlukan sedikit citra berlabel untuk adaptasi. Alarm berbasis entropi prediksi dapat membantu memutuskan kesiapan tanpa *mask*, dan kegunaannya meningkat seiring membaiknya model, meskipun keputusannya masih keliru pada sebagian lengan (misalnya E2 Shenzhen), sedangkan jarak histogram citra tidak dapat dipakai sebagai alarm. Penelitian lanjutan perlu mengonfirmasi temuan ini pada sumber data keempat, menyeragamkan atau mendokumentasikan konvensi label sejak awal, dan mengkalibrasi ambang alarm pada lebih banyak sumber.

# Ucapan Terima Kasih {-}

Penulis mengucapkan terima kasih kepada Program Studi Informatika, Fakultas Teknologi Informasi dan Sains Data, Universitas Sebelas Maret atas dukungan fasilitas komputasi dan akademik selama pengerjaan penelitian ini. Apresiasi juga disampaikan kepada penyedia dataset publik di Mendeley Data [@danilov2022] yang memungkinkan evaluasi lintas sumber dilakukan secara terbuka.

# Deklarasi {-}

**Kontribusi penulis.** DPP: kontrak kode dan penyiapan data, penulisan proposal dan naskah, integrasi, serta review. MMU: implementasi dan pelatihan U-Net, tuning CLAHE, 36 pelatihan Percobaan 1, serta rancangan dan pelatihan Percobaan 2 (dua *head*, augmentasi kuat, *few-shot*, alarm A3). NRZ: kontrol kualitas data, protokol evaluasi, alarm A1/A2, analisis statistik, tabel, gambar, dan analisis Percobaan 2.

**Pendanaan.** Penelitian ini tidak menerima pendanaan khusus.

**Konflik kepentingan.** Para penulis menyatakan tidak ada konflik kepentingan.

**Informasi tambahan.** Tidak ada informasi tambahan untuk artikel ini.

# Ketersediaan Data dan Perangkat Lunak {-}

Data tersedia secara terbuka di Mendeley Data (doi: 10.17632/8gf9vpkhgy.2, lisensi CC BY 4.0). Kode, konfigurasi, dan tiga notebook Google Colab (colab_analysis.ipynb, colab_training_percobaan1.ipynb, dan colab_training_percobaan2.ipynb) tersedia di cabang final/kode pada https://github.com/Dylansius11/tugas-biomedik/tree/final/kode. Seluruh tabel hasil, gambar, dan metrik per citra yang dikutip naskah ini tersedia di cabang final/hasil pada https://github.com/Dylansius11/tugas-biomedik/tree/final/hasil. Prediksi model (sekitar 400 MB) tidak disimpan di repositori karena ukurannya dan dapat diminta kepada penulis korespondensi; prediksi yang sama dapat dibuat ulang dengan melatih ulang model memakai kode di repositori.

# Daftar Pustaka {-}

[[references]]
