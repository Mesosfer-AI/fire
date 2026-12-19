# Proyeksi MLP FP32 pada NanoChat D12

Ketiga seed menyelesaikan 1.000 update. Seluruh loss training dan validasi yang dicatat serta bobot dan state optimizer yang diperiksa pada akhir run bernilai finite. Loss training dan validasi kembali naik pada ketiga seed. Learning rate bawaan belum menghasilkan training yang stabil hingga akhir.

## Perbandingan dengan [baseline FP16](../default-lr/report.md)

| Seed | Update lama | Update baru | Validasi terbaik lama | Terbaik baru (update) | Validasi akhir baru | Rata-rata training 20 terakhir |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 784 | 1000 | 6.80171 | 6.81254 (450) | 9.72660 | 9.67216 |
| 73 | 587 | 1000 | 6.79340 | 6.82515 (450) | 9.72948 | 9.62936 |
| 123 | 506 | 1000 | 6.70168 | 6.70363 (450) | 9.65500 | 9.53002 |

Validasi terakhir yang tersedia untuk kedua versi pada update yang sama. Delta positif berarti loss versi baru lebih tinggi.

| Seed | Update | FP16 | FP32 | Delta |
|---|---:|---:|---:|---:|
| 42 | 750 | 7.44005 | 7.63274 | +0.19268 |
| 73 | 550 | 6.93853 | 6.94472 | +0.00619 |
| 123 | 500 | 6.80513 | 6.80555 | +0.00042 |

## Loss validasi dengan proyeksi FP32

| Update | 42 | 73 | 123 |
|---:|---:|---:|---:|
| 50 | 7.45752 | 7.46127 | 7.41865 |
| 100 | 7.39890 | 7.42021 | 7.37799 |
| 150 | 7.03391 | 7.01327 | 6.96792 |
| 200 | 6.93908 | 6.92132 | 6.88965 |
| 250 | 7.03580 | 7.02495 | 6.96974 |
| 300 | 6.94953 | 6.89618 | 6.86442 |
| 350 | 6.86473 | 6.84075 | 6.80519 |
| 400 | 6.86731 | 6.83146 | 6.76545 |
| 450 | 6.81254 | 6.82515 | 6.70363 |
| 500 | 6.88052 | 6.91503 | 6.80555 |
| 550 | 6.98273 | 6.94472 | 6.87082 |
| 600 | 7.02530 | 7.00504 | 6.88958 |
| 650 | 7.09366 | 7.14778 | 6.91022 |
| 700 | 7.27777 | 7.33211 | 7.02596 |
| 750 | 7.63274 | 7.93199 | 7.25098 |
| 800 | 8.68154 | 8.83369 | 7.70734 |
| 850 | 9.21919 | 9.30865 | 8.66224 |
| 900 | 9.40876 | 9.52283 | 9.12614 |
| 950 | 9.63805 | 9.67082 | 9.47898 |
| 1000 | 9.72660 | 9.72948 | 9.65500 |

## Metode

Colab Tesla T4, Fire 0.2.0, NanoChat 92d63d4e, 12 blok, ClimbMix. Setiap seed menggunakan 1.000 batch berbeda berukuran 4 x 512 token. Hash batch sama dengan baseline. Delapan batch validasi tetap setiap 50 update. Snapshot awal dibuat PyTorch sebelum update pertama. Seluruh update yang dibandingkan dijalankan Fire. Learning rate bawaan setiap grup tetap pada skala 1 tanpa scheduler atau clipping tambahan. Checkpoint disimpan setelah 450 update.

Input proyeksi dan bobot FP16, akumulasi dan output FP32, lalu residual + 4 kali output dalam FP32. Gradien proyeksi dikalikan empat sebelum dibulatkan ke FP16 untuk GEMM backward. Nsight Systems merekam turing_s1688gemm_fp16_128x128_ldg8_tn untuk [2048,3072] @ [3072,768] pada uji terpisah. Uji keluaran hingga +/-98304 dan gradien cocok persis dengan referensi PyTorch pada data yang dapat direpresentasikan secara eksak. Regresi residual lama dan CUDA attention juga lulus.

Pengukuran ini tidak mencakup waktu per step, replay checkpoint atau perbandingan training penuh dengan PyTorch. Nilai finite tidak menjamin konvergensi. Penyebab kenaikan loss belum diisolasi. Lihat [reproduksi](../../docs/recovery.md) dan [hasil terstruktur](summary.json).
