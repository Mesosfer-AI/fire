# Fire D12 FP16 di Colab Tesla T4

Rata-rata loss validasi pada update ke-1.000 turun 9,58% dari baseline konstan. Waktu per update bertambah 4,49% jika persentase dihitung per seed lalu dirata-ratakan. Dibanding [run 3.000 update](../long3k/report.md) pada titik yang sama, loss berubah dari 5,91853 ke 5,90738. Kedua run menggunakan konfigurasi yang sama. Selisih ini menunjukkan variasi pengulangan.

## Perbandingan

| Varian | Loss 42 | Loss 73 | Loss 123 | Rata-rata loss | ms/update | ms/update terakhir 500 | token/detik |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline konstan | 6,65009 | 6,49211 | 6,45773 | 6,53331 | 380,56 | 377,96 | 5.382 |
| Lengkap | 5,93719 | 5,88788 | 5,89707 | 5,90738 | 397,52 | 396,54 | 5.152 |
| Tanpa dynamic loss scaling | 6,44194 | 6,23598 | 6,24831 | 6,30874 | 377,05 | 376,26 | 5.432 |
| Tanpa dW FP32 | 5,93591 | 5,89940 | 5,89272 | 5,90934 | 399,58 | 399,29 | 5.125 |
| Tanpa decay | 6,11579 | 6,00482 | 6,09152 | 6,07071 | 388,03 | 395,27 | 5.278 |

Baseline memakai LR x0 sebesar 0,05, tanpa ketiga fitur. Varian lengkap mengaktifkan dynamic loss scaling, gradien bobot linear FP32 dengan operand FP16 dan decay linear semua grup sampai 10% pada update ke-3.000. Tiga baris berikutnya mematikan satu fitur dari konfigurasi lengkap. Efek ini bergantung pada dua fitur lain dan tidak bisa dijumlahkan.

- Tanpa scaling, loss naik 0,40136 dan waktu berkurang 20,47 ms. Prioritaskan pengukuran kernel unscale dan pemeriksaan overflow sebelum mengubah algoritme.
- Tanpa decay, loss naik 0,16333. Rata-rata waktu di seed 123 berubah selama run ini. Selisih waktu terhadap konfigurasi lengkap menyusut dari 9,49 ms ke 1,28 ms jika hanya menghitung 500 langkah terakhir lintas seed.
- Tanpa dW FP32, loss naik 0,00196 secara rata-rata. Dua seed membaik sedikit dan satu memburuk. Mengulang varian ini pada T4 lain untuk seed 42 menghasilkan 5,91538 dibanding 5,93591. Belum ada bukti kuat bahwa dW FP32 meningkatkan kualitas pada horizon ini.

## Metode dan batasan

Lima proses training terpisah per seed, masing-masing 1.000 update ClimbMix [4, 512], validasi delapan batch tetap setiap 50 update dan pada awal training. Hash 3.000 batch beserta validasi, LR dasar dan hash bobot awal dicocokkan dengan [rekaman sebelumnya](../long3k/summary.json). Baseline mereproduksi seluruh loss training, validasi dan hash akhir dari [baseline x0](../x0-cap/report.md). Loss training konfigurasi lengkap pertama kali berbeda dari run sebelumnya pada update 717, 712 dan 697 untuk seed 42, 73 dan 123. Penyebab belum terisolasi. Run terdahulu memakai probe tensor tambahan.

Colab memutus dua runtime. Untuk setiap seed, kelima hasil yang dihitung berasal dari satu T4 yang sama, driver 580.82.07, wheel SHA-256 19054c9b3354c5d5cc8d8ec3918d406c64a0f40ca387792cbc230329b4c15ec2. Urutan varian mengikuti tabel di atas dengan dua baris pertama ditukar untuk seed 73. Seed 42 dimulai dari tanpa scaling dan seed 123 dari tanpa decay, lalu berputar mengikuti urutan seed 73. Tiga seed memakai tiga runtime berbeda. Tidak ada pengulangan penuh untuk memperkirakan variasi waktu.

Waktu mencakup penjadwalan LR, pemindahan batch, forward, backward, retry, optimizer, pembersihan gradien dan sinkronisasi GPU. Validasi, startup, penyalinan tensor diagnostik dan checkpoint berada di luar pengukuran. Rata-rata waktu memakai langkah 11–1.000. Throughput gabungan memakai 2.048 token dibagi waktu rata-rata dalam detik. Overhead per seed adalah 4,73%, 4,79% dan 3,96% untuk 42, 73 dan 123. Seluruh 15.000 loss training dan 315 titik validasi finite.

## Pemulihan checkpoint

Pada seed 73, proses baru memuat checkpoint setelah update 150. Seluruh 70 loss training berikutnya dan validasi di 150, 200 dan 220 sama persis. Hash akhir, state optimizer, LR dan scaler cocok. Scaler naik dari 512 ke 1.024 di update 200 dan mencatat 20 langkah sukses setelahnya. Tidak terjadi overflow pada rentang replay. Uji ini belum mencakup pemulihan sesudah overflow atau restart lintas GPU.

[Ringkasan per seed dan bukti replay](summary.json) · [Perintah pengujian](../../docs/recovery.md#paired-d12-benchmark-and-scaler-recovery)
