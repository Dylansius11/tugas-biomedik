# Artikel (template gaya IJAIN)

Naskah ditulis di `naskah.md`, lalu `build_paper.py` mengubahnya menjadi `out/artikel.docx`.

```
python paper/artikel/build_paper.py           # bangun docx
python paper/artikel/build_paper.py --check   # cek placeholder, sitasi, gambar tanpa menulis docx
```

Ringkasan hasil cetak: jumlah bab, tabel, gambar, referensi, sisa `[TULIS]`, dan daftar KESALAHAN.
Exit code 1 bila ada kesalahan (angka tidak ketemu, referensi tidak ada, gambar hilang).

## Aturan
- **Angka hasil tidak boleh diketik manual.** Pakai `{{tabel | filter | kolom | format}}`, contohnya
  `{{exp2/main/tables/T2_arms | fold=ho_shenzhen, arm=E2 | mean_diff_dice | .3f}}` → `0.055`.
  Path tabel relatif ke `results/`, tanpa `.csv`. Filter harus cocok tepat 1 baris.
  Di dalam tabel Markdown, tulis `\|` sebagai pengganti `|`.
- Sitasi: `[@kunci]`, kunci di `referensi.yaml`. Nomor diberikan otomatis menurut urutan kutipan pertama (IEEE).
- Tabel data: `[[table: nama | judul]]`. Nama yang tersedia ada di `TABLES` dalam `build_paper.py`.
- Gambar: `[[figure: path | keterangan | lebar_cm]]`, path relatif ke root repo.
- `[TULIS: ...]` akan disorot kuning di docx.
- Pemisah desimal diatur di front matter (`decimal: "."` untuk bahasa Inggris, `","` untuk bahasa Indonesia).

## Template
Taruh template Word asli di `template/template.docx`. Kalau berkas itu ada, builder memakai style
milik template (Heading 1–5, `figure caption`, `table head`, `references`, `bullet list`), margin, dan
kolomnya, serta tidak memberi nomor heading secara manual (template yang memberi nomor).
Kalau belum ada, dipakai format cadangan `FALLBACK` di `build_paper.py`. Nilai yang ditandai
TEBAKAN di sana belum tercantum di ekspor Markdown template dan harus dicocokkan dengan versi Word aslinya.
