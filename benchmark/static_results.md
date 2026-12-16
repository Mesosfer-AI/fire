# Static memory planner dan attention backward

Run `84fe3935` di Tesla T4 Highmem, PyTorch eager, batch sintetis berulang [4, 512], seed 42, 8 thread, scoped. Empat warmup lalu median sepuluh step. Semua varian Fire D12 FP16 di bawah memakai Muon Gram, AdamW fused dan batas cache 4608 MiB. Ada 48 pengukuran dalam suite, tanpa kegagalan atau fallback CPU saat training.

| Varian | Step A / B (ms) | Forward A / B (ms) | Backward A / B (ms) |
|---|---:|---:|---:|
| Pool | 618.266 / 622.024 | 75.899 / 75.673 | 139.441 / 140.352 |
| Fusion | 623.289 / 623.354 | 75.567 / 76.000 | 139.805 / 139.664 |
| Plan | 617.941 / 617.434 | 80.522 / 80.980 | 141.319 / 141.352 |
| Keduanya | 620.435 / 618.144 | 80.667 / 80.436 | 140.298 / 139.943 |

A mengikuti urutan tabel, B membalik urutannya. Waktu step gabungan berubah +0,35% lalu −0,62% terhadap pool. Fase backward membaik 1,02 dan 1,41 ms saat fusion diaktifkan di atas planner. Forward pada planner sekitar 5 ms lebih lambat daripada pool. Pengukuran fase memakai sinkronisasi terpisah. Seluruh delapan loss akhir sama persis, 0,2461923063. Step utama sebelumnya di `beb7dbb2` adalah 616,032 ms.

## Memori

Plan menyediakan 670 slot dengan alignment 256 byte dalam arena 3931,70 MiB. Dari satu replay warmup dan sepuluh step terukur, 22.671 permintaan cocok dan nol meleset. Memori yang diinisialisasi langsung dari host tetap melewati pool. Planner mencatat seluruh arena sebagai alokasi aktif. Puncak aktif Fire menjadi 6939,43 MiB dari 6376,72 MiB. Memori idle saat snapshot turun dari 4606,11 MiB ke nol. Kedua statistik ini diambil pada waktu yang berbeda dan tidak boleh dijumlahkan.

Pada pengujian terpisah dengan fusion aktif, nvidia-smi merekam maksimum 8464 MiB untuk kedua proses (169 sampel tanpa planner, 165 dengan planner). Sampling tiap 100 ms meliputi warmup dan dapat melewatkan lonjakan singkat. Pengukuran ini belum menunjukkan penurunan puncak VRAM.

## Lingkup fusion

Nsight Systems mencatat 96 peluncuran `cast_17dtype_kernel` sebelum fusion dan 48 sesudahnya untuk dua backward, dengan 24 peluncuran softmax backward pada masing-masing varian. Artinya dua konversi per layer atau 24 peluncuran per step D12 berhasil dihilangkan. Kernel cast strided lain tetap 546 peluncuran.

Satu kernel mengerjakan konversi Q dan K, dot product dO dengan O, rekonstruksi P dan perhitungan dS. GEMM tetap memakai cuBLAS. Output dan gradien Q/K/V Fire identik dengan fusion dimatikan pada kasus kausal [1,2,257,64] dan sliding mask [4,6,512,128]. Uji terhadap PyTorch juga lolos toleransi benchmark.

Jalankan `python benchmark/verify_static.py` setelah full build. Lihat README untuk batasan. Kedua optimasi tetap opsional di backend.
