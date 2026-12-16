# Native Muon pada Tesla T4

## Polar Express, 3e55da88

Uji T4 D12 FP16 memakai input sintetis berulang, seed 42, 4 warmup dan 10 langkah terukur. Dua proses per varian berjalan dalam urutan compact, polar, polar, compact. Nilai berikut adalah rata-rata dua median. Hasil 2717d5a5 memakai runtime T4 terdahulu.

| Ukuran | Compact terdahulu | Compact sesi ini | Polar sesi ini |
| --- | ---: | ---: | ---: |
| Muon (ms) | 340,91 | 412,72 | 348,10 |
| Step (ms) | 561,17 | 628,65 | 594,99 |
| Puncak alokasi aktif (MiB) | 6403,74 | 6403,74 | 6403,74 |
| Loss setelah 14 update | 0,24611735 | 0,24611735 | 0,24611267 |

Setelah 10 update compact, dua grup rectangular beralih ke lima iterasi tanpa menghitung ulang Gram. Perkalian skalar GEMM di tiga grup utama berkurang dari 516,40 menjadi 412,22 miliar per update. Nsight pada update ke-14 mencatat 162 dan 174 peluncuran SGEMM dengan total 327,07 dan 284,91 ms. Target 300 ms untuk fase Muon keseluruhan belum tercapai.

Sampel step utama mencakup enam update sebelum peralihan dan empat sesudahnya. Dalam uji terpisah dengan 10 warmup dan 10 step, median step compact adalah 648,58 ms dan polar 594,71 ms. Muon masing-masing 420,95 dan 355,49 ms. Loss akhir 0,12144677 dan 0,12144588. Uji tambahan ini hanya satu pasangan.

Uji 20 pembaruan dengan gradien identik pada tiga bentuk menghasilkan galat L2 relatif maksimum 3,84e-6 untuk bobot dan 5,38e-7 untuk varians terhadap compact. Momentum identik. Pada 32 update seed 42, loss compact dan polar mencapai 0,07825030 dan 0,07823982. Kedua jalur menghasilkan loss non-finite pada seed 73 setelah 30 update dan seed 123 setelah 14 update. Pemeriksaan seed 123 pada update 13 dan 14 mendapati gradien dan bobot masih finite. Loss berikutnya non-finite pada kedua jalur. Penyebabnya belum terisolasi. Compact tetap menjadi default. Jalur polar bersifat eksperimental.


## Stabilitas dan workspace, e0d41ffa

Profil full T4 Highmem selesai dengan 46 pengukuran, tanpa masalah terlapor atau fallback CPU saat training. Dua belas unit test lokal lulus. Bandingkan ZIP `results-e0d41ffa.zip` dengan `results-f4356316.zip` secara langsung. Kolom previous.csv dalam notebook masih merujuk pada kontrol lama 791c7901.

| D12 | f4356316 | e0d41ffa |
| --- | ---: | ---: |
| Workspace Gram MiB | 432.141 | 54.023 |
| Puncak alokasi aktif Fire FP16 MiB | 6754.833 | 6376.716 |
| Selisih loss FP16 Gram terhadap kontrol | 0.01870695 | 0.00021273 |
| Step Gram FP16 ms | 800.386 | 824.212 |
| Step Gram FP32 ms | 1033.483 | 1063.461 |
| Step PyTorch FP16 ms | 729.745 | 749.537 |
| Step PyTorch FP32 ms | 1157.091 | 1152.955 |

Native langsung mempertahankan urutan reduksi FP32 dan menghitung suku residual secara terpisah. Matriks persegi memakai XXᵀ untuk Polar Express dan varians per baris. Pada tiga update terisolasi, parameter dan kedua momen native langsung identik dengan kontrol. Pada uji diagnostik dengan workspace lebih besar, 15 titik loss D12 FP16 juga identik. Benchmark akhir dengan tile 6 matriks persegi atau 2 rectangular mengonfirmasi kesamaan loss akhir pada kedua urutan. Gram lolos ambang semula, dengan waktu step 824,212 dan 817,494 ms, lebih singkat 25,54% dan 26,92% dari kontrol satu sesi.

Seluruh pengukuran memakai batch sintetis berulang. Trace diagnostik memperlihatkan lonjakan loss pada update ke-9 di kontrol maupun kedua jalur baru. Kesamaan numerik ini belum membuktikan stabilitas training jangka panjang. Angka VRAM mencakup alokasi aktif yang dilacak Fire.

## Eksperimen awal

Run `f4356316` memakai profil full, 8 thread, scoped, seed 42, batch sintetis berulang 4 × 512, 4 warmup dan 10 step terukur. Angka adalah median dalam ms. Pengukuran fase Muon memakai sinkronisasi terpisah. Seluruh training Fire melaporkan nol operasi fallback CPU.

| D12 FP16 | Step | Muon | Token/s | Puncak alokasi aktif MiB |
| --- | ---: | ---: | ---: | ---: |
| Fire fused sebelumnya 791c7901 | 1117.735 | 757.103 | 1832.28 | 6322.69 |
| PyTorch eager | 729.745 | 526.602 | 2806.46 | 5364.31 |
| Fire lama A | 1117.799 | 756.644 | 1832.17 | 6322.69 |
| Native langsung A | 884.681 | 529.830 | 2314.96 | 6754.83 |
| Native Gram A | 800.386 | 433.010 | 2558.77 | 6754.83 |
| Native Gram B | 797.557 | 435.485 | 2567.84 | 6754.83 |
| Native langsung B | 895.987 | 526.649 | 2285.75 | 6754.83 |
| Fire lama B | 1119.368 | 757.130 | 1829.60 | 6322.69 |

Muon memakai FP32 dalam kedua mode training. Native Gram mengurangi waktu step FP16 sebesar 28,39% terhadap hasil sebelumnya. Terhadap native langsung, Gram menghemat 9,53% dan 10,99% dalam dua urutan. Pada D12 FP32, step turun dari 1357,661 menjadi 1033,483 ms. PyTorch eager mencatat 1157,091 ms dalam sesi ini.

## Batas validasi

Uji terpisah dengan layout persisten dan optimizer lama menghasilkan 15 nilai loss yang identik dengan kontrol. Setelah update pertama, native langsung berbeda sekitar 2,86e-6 dan Gram sekitar 9,54e-7. Perbedaan sudah muncul pada jalur native tanpa Gram. Uji ini belum mengisolasi operasi aritmetika penyebabnya.

Ketiga grup utama memiliki layout [48,768,768], [12,768,3072] dan [12,3072,768]. Gram dipakai untuk dua grup terakhir. Pada tiga update terisolasi dengan gradien yang sama, galat relatif L2 maksimum bobot 1,69e-6, momentum pertama 0 dan momen kedua 1,09e-6.

Perbandingan loss FP16 terhadap jalur lama gagal dalam kedua urutan. Semua tiga entri issues merujuk selisih yang sama. Setelah 14 update loss sintetis Fire lama 0,245980, native langsung 0,266864 dan Gram 0,264687. Ini pengukuran batch training yang diulang. Hasil ini belum membuktikan konvergensi atau kualitas model yang setara. Pertahankan jalur eksperimen terpisah dari optimizer umum.

Untuk mengulang pemeriksaan loss tanpa timing, jalankan `python benchmark/muon_trace.py` dari root hasil ekstraksi setelah build benchmark pada T4. Hasil disimpan di `muon_trace.json`.
