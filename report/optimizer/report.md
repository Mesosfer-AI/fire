# Diagnostik optimizer Fire D12 di Tesla T4

Warmup dan decay menurunkan rata-rata loss validasi akhir dari 9,70369 ke 8,75900. Dua seed membaik dan satu memburuk. Semua run memburuk setelah titik validasi terbaiknya.

| Seed | Konstan akhir | Jadwal baru akhir | Delta | Terbaik jadwal baru | Update terbaik |
|---|---:|---:|---:|---:|---:|
| 42 | 9,72660 | 7,61160 | -2,11500 | 6,73858 | 650 |
| 73 | 9,72948 | 10,00517 | +0,27569 | 7,37467 | 200 |
| 123 | 9,65500 | 8,66022 | -0,99478 | 6,78042 | 450 |

## Parameter dan update Muon

Kedua kolom lambda menunjukkan nilai absolut maksimum antarblok. Nilai awal masing-masing 0,20 dan 1,15. Rasio dihitung per matriks sebagai RMS perubahan aktual dibagi RMS bobot sebelum satu update. Matriks dengan bobot awal nol tidak masuk median. Sampling dilakukan pada update 1, 2, 10 dan setiap kelipatan 50.

| Jadwal | Seed | Update | x0 | resid | Median rasio | Matriks tanpa perubahan dari 78 |
|---|---:|---:|---:|---:|---:|---:|
| Konstan | 73 | 450 | 77,53 | 1,99 | 0,7274% | 0 |
| Konstan | 73 | 750 | 216,53 | 2,83 | 0,0673% | 20 |
| Konstan | 73 | 1000 | 292,93 | 3,73 | 0% | 49 |
| Warmup dan decay | 73 | 450 | 23,81 | 2,14 | 0,4835% | 5 |
| Warmup dan decay | 73 | 750 | 48,07 | 3,00 | <0,0001% | 39 |
| Warmup dan decay | 73 | 1000 | 77,55 | 3,29 | 0% | 56 |
| Warmup dan decay | 42 | 1000 | 190,62 | 2,74 | <0,0001% | 37 |
| Warmup dan decay | 123 | 1000 | 203,41 | 2,96 | 0% | 43 |

Pada update 1000, semua 33 matriks Muon blok 7 sampai 11 (indeks mulai 0) memiliki bobot nonnol dan perubahan tepat nol di keempat run. Pengamatan ini terbatas pada satu langkah. Rasio sudah menurun ketika loss memburuk. Data belum memisahkan pengaruh gradien, state Muon dan pembulatan FP32. Periksa gradien sebelum dan sesudah cast FP16, momentum dan perubahan sebelum penulisan bobot pada blok tersebut.

Kedua lambda diatur AdamW. LR dasar x0 0,5 tanpa weight decay dan LR dasar resid 0,005 dengan weight decay 0,05. Pada seed 73, pertumbuhan x0 lebih kecil dengan jadwal baru tetapi loss lebih buruk. Kenaikan x0 saja belum menjelaskan perbedaan tersebut.

## Kontrol

[Baseline](../projection32/report.md) memakai Fire dengan output proyeksi FP32, ClimbMix 1000 batch unik 4 x 512 dan delapan batch validasi setiap 50 update. Pengulangan konstan seed 73 mereproduksi seluruh loss training, validasi dan hash akhir secara eksak. Untuk seed 42 dan 123, pembanding konstan berasal dari arsip tanpa instrumentasi. Ketiga seed memakai wheel dan hash batch yang sama. Saat runtime berganti, 18 sampel awal seed 42 cocok persis pada pengulangan.

Pengali LR seluruh grup naik linier dari 0,02 ke 1 selama 50 update, tetap 1 sampai update 500, lalu turun linier ke 0,1. Jumlah pengali 750,05 dibanding 1000 untuk konstan. Uji ini tidak mengisolasi efek warmup, decay atau total LR. Tidak ada perubahan default produksi.

[Reproduksi](../../docs/recovery.md#compare-optimizer-schedules) dan [data tiap sampel](summary.json). Hash snapshot diambil terpisah di Colab. Runner lokal kini juga menyertakannya dalam JSON.
