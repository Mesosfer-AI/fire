# NanoChat D12 FP16 di Tesla T4

Run `beb7dbb2` selesai dengan 46 pengukuran tanpa masalah terlapor. Profil full memakai 8 thread, scoped, batch sintetis berulang 4 × 512, seed 42, 4 warmup dan median 10 step. Tabel membandingkan raw.json langsung, karena previous.csv di ZIP tetap memakai 791c7901.

| Varian | Forward dan loss (ms) | Backward (ms) | Step (ms) | Token/s |
|---|---:|---:|---:|---:|
| Fire e0d41ffa | 99.649 | 273.324 | 824.212 | 2484.80 |
| Kontrol software A | 97.410 | 268.606 | 824.969 | 2482.52 |
| Hardware A | 99.404 | 269.291 | 823.199 | 2487.85 |
| Reuse A | 76.123 | 139.009 | 616.032 | 3324.50 |
| Reuse B | 75.592 | 139.979 | 626.362 | 3269.67 |
| Hardware B | 98.814 | 263.549 | 810.863 | 2525.70 |
| Kontrol software B | 96.785 | 270.612 | 830.174 | 2466.95 |
| PyTorch eager | 54.694 | 88.661 | 738.338 | 2773.80 |

Loss akhir Fire identik (0,2461923063) di keenam pengukuran. PyTorch memakai inisialisasi framework sendiri dan mencapai 0,0756732896. Perbandingan waktu ini tidak menjamin konvergensi yang sama. Seluruh training Fire melaporkan nol fallback CPU. Fase diukur dengan sinkronisasi terpisah.

Nsight Systems merekam 1.914 cuMemFree dan 2.125 cuMemAlloc dalam proses diagnostik awal, termasuk inisialisasi dan dua forward/backward. Cache training menaikkan hit dari 16.538 menjadi 28.095 dari 29.253 permintaan alokasi. Puncak aktif Fire tetap 6.376,716 MiB. Cache idle saat pengambilan statistik meningkat dari 510,674 menjadi 4.606,113 MiB. Penghematan waktu step terbesar berasal dari konfigurasi pool. Perubahan konversi dan indexing saja hanya mengurangi waktu step sebesar 0,2–2,3% dalam dua urutan.

## Pengujian batas cache

Satu proses per konfigurasi dengan ukuran bucket training. Nilai memori proses dari nvidia-smi diambil setelah benchmark, sehingga tidak mewakili puncak saat training.

| Batas idle (MiB) | Forward (ms) | Backward (ms) | Step (ms) | Memori proses setelah run (MiB) |
|---|---:|---:|---:|---:|
| 512 | 96.387 | 289.272 | 841.770 | 3666 |
| 2048 | 92.052 | 195.104 | 730.613 | 5244 |
| 3072 | 64.704 | 167.006 | 676.740 | 6498 |
| 4608 | 75.351 | 140.501 | 623.849 | 8244 |
| 6144 | 80.244 | 140.319 | 611.907 | 8464 |
| 4608 software | 84.635 | 150.776 | 645.398 | 8246 |

Batas 4608 MiB diuji dua kali dalam benchmark utama. Batas 6144 MiB hanya diuji sekali dan cache yang terpakai sekitar 4804 MiB. Pilih 3072 MiB bila perlu mengurangi memori idle. Lihat README untuk menjalankan ulang eksperimen.
