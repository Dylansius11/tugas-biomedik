# Artikel (tata letak template IJAIN)

Bahasa Indonesia, judul Indonesia, abstrak dua bahasa (`abstrak` + `abstract`, `kata_kunci` + `keywords`
di front matter), header dan footer jurnal dikosongkan.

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
`TEMPLATE BIOMEDIK.pdf` adalah acuan tata letak. `TEMPLATE BIOMEDIK.docx` sebenarnya berkas Word 97-2003 (.doc)
yang diberi ekstensi .docx, jadi tidak bisa dibaca python-docx. Angka tata letak (margin kiri 3,0 cm, kanan 2,4 cm,
isi 11 pt dengan inden 0,5 cm, Heading 1 tebal 12 pt, Heading 2 tebal 11 pt, keterangan 10 pt, pustaka 10 pt,
kotak INFO ARTIKEL 7 pt dan ABSTRAK 10 pt) diukur dari PDF dan disimpan di `LAYOUT` dalam `build_paper.py`.

Kalau suatu saat ada template Word asli yang bisa dibaca, simpan sebagai `template/template.docx`. Builder akan
memakai style milik template itu dan tidak memberi nomor heading secara manual.

Nomor tabel/gambar yang disebut di teks (mis. "Tabel 6") masih ditulis tangan: cek ulang setelah menambah atau
memindah tabel.
