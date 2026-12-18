# Stabilitas Fire D12 FP16 di Colab Tesla T4

Ketiga seed mencapai loss validasi terendah pada pengukuran terakhir. Rata-rata loss pada update ke-1.000 turun 9,41% dibanding [LR konstan dengan x0 0,05](../x0-cap/report.md). Baseline berakhir pada 1.000 update. Kolom terakhir mencatat percobaan backward yang diulang karena gradien nonfinite.

| Seed | Lama 1.000 | Baru 1.000 | Baru 3.000 | Retry |
|---|---:|---:|---:|---:|
| 42 | 6,65009 | 5,97275 | 5,08007 | 14 |
| 73 | 6,49211 | 5,88774 | 5,02488 | 13 |
| 123 | 6,45773 | 5,89510 | 5,00011 | 12 |
| Rata-rata | 6,53331 | 5,91853 | 5,03502 | 13 |

## Metode

Setiap seed menggunakan 3.000 batch unik ClimbMix berukuran 4 × 512 (6.144.000 token). Delapan batch validasi tetap memuat 16.384 token. Validasi dilakukan sebelum training dan setiap 50 update. Seluruh 9.000 loss training dan 183 pengukuran validasi bernilai finite. Hash bobot awal per seed, hash gabungan 1.000 batch pertama dan validasi, loss training pertama serta loss validasi awal cocok dengan baseline.

Fire menggunakan 80 layer linear dengan operand FP16 dan hasil gradien bobot FP32. Gradien input tetap FP16. Nsight merekam tiga kernel Turing s1688 GEMM untuk forward dan backward pada uji linear terpisah dengan X [2048, 3072] dan W [768, 3072]. Scaler dimulai dari 256, naik dua kali setelah 100 update sukses dan turun separuh saat overflow. Loop mengulang batch yang sama sebelum memanggil optimizer. Semua LR turun linear sampai 10% pada langkah terakhir, termasuk x0 dari 0,05 ke 0,005.

Runtime pertama terputus setelah seed 73 selesai. Seed 42 diulang dari awal dan seed 123 dijalankan pada T4 pengganti memakai wheel yang sama (SHA-256 19054c9b3354c5d5cc8d8ec3918d406c64a0f40ca387792cbc230329b4c15ec2). Hasil parsial tidak dihitung.

## Diagnostik

Angka berpasangan menunjukkan update ke-1.000 dan ke-3.000 pada konfigurasi baru. Lambda diukur sebagai maksimum absolut antarblok. Rasio Muon adalah median RMS perubahan bobot dibagi RMS bobot sebelum update pada 78 matriks.

| Seed | x0_lambdas | resid_lambdas | Rasio Muon |
|---|---:|---:|---:|
| 42 | 9,49 → 17,41 | 1,61 → 2,06 | 0,467% → 0,0556% |
| 73 | 9,39 → 15,82 | 1,56 → 1,85 | 0,481% → 0,0573% |
| 123 | 9,77 → 17,36 | 1,67 → 2,02 | 0,481% → 0,0567% |

Pada update ke-1.000, maksimum absolut x0 di baseline berkisar 30,02–30,87. Nilainya kini lebih rendah dan masih tumbuh. Semua matriks Muon berubah pada kedua titik pengamatan. Momentum juga dapat menggerakkan bobot saat gradien nol.

Pada seed 73 di update ke-1.000, fraksi elemen gradien nonnol keluaran c_proj MLP yang menjadi nol saat cast FP16 turun dari 80,7858% ke 0,0001854% di 12 blok. Pengukuran baru memakai gradien yang sudah dikalikan loss scale sebelum cast. Baseline hanya merekam cast untuk seed 73.

Perubahan dW, scaling dan decay diuji bersamaan sehingga kontribusi masing-masing belum terpisah. Hasil berlaku untuk rangkaian batch dan horizon ini. Pengujian tidak mengukur throughput atau pemulihan checkpoint.

[Data, hash dan riwayat validasi](summary.json) · [Cara menjalankan](../../docs/recovery.md#d12-stability-over-3000-updates)
