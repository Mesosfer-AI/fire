# Stabilitas FP16 pada learning rate bawaan

Fire 0.2.0, Colab Tesla T4, NanoChat D12, ClimbMix. Target setiap seed adalah 1.000 batch unik berukuran 4 × 512. Validasi menggunakan delapan batch tetap setiap 50 update. Bobot awal dibuat oleh PyTorch. Fire menjalankan training dan pengujian ulang.

Learning rate tetap mengikuti setup_optimizer() tanpa scheduler atau clipping tambahan. Urutan grup AdamW adalah 0,004 / 0,2 / 0,1 / 0,005 / 0,5 / 0,2 dan empat grup Muon memakai 0,02. Residual disimpan dalam FP32. MLP memakai scaled ReLU², proyeksi FP16, lalu penjumlahan residual FP32 dengan faktor 4.

| Seed | Update selesai | Forward gagal | Validasi terbaik (update) | Validasi terakhir (update) | Tensor pertama yang terdeteksi | Inf |
|---|---:|---:|---:|---:|---|---:|
| 73 | 587 | 588 | 6.79340 (450) | 6.93853 (550) | h.11.mlp.c_proj.out | 13 |
| 42 | 784 | 785 | 6.80171 (450) | 7.44005 (750) | h.9.mlp.c_proj.out | 1 |
| 123 | 506 | 507 | 6.70168 (450) | 6.80513 (500) | h.7.mlp.c_proj.out | 1 |

Indeks blok pada nama tensor dimulai dari 0. Pengukuran berhenti pada keluaran pertama yang tidak finite di antara batas modul yang dipantau.

## Pemeriksaan ulang satu batch

Input dan bobot proyeksi yang sudah dibulatkan ke FP16 dikonversi ke FP32 untuk perkalian matriks NumPy. Masker overflow dihitung dengan membulatkan hasil kembali ke FP16. Pengujian loss mengulang forward dengan data dan parameter yang sama. Hanya hasil proyeksi yang bermasalah dipertahankan dalam FP32 sampai penjumlahan residual. Kesamaan input proyeksi diperiksa secara eksak.

| Seed | Puncak absolut hasil FP32 | Inf hasil cast | Posisi identik | Loss satu batch |
|---|---:|---:|---|---:|
| 73 | 65991.6328 | 12 | Tidak | 6.79994 |
| 42 | 65736.0938 | 1 | Ya | 7.72461 |
| 123 | 65564.2812 | 1 | Ya | 6.40542 |

Pada seed 73, GPU menghasilkan 13 Inf. Dua belas dari 13 posisi tersebut juga overflow pada referensi. Satu hasil referensi bernilai -65512,918 dan masih membulat ke -65504. Perbedaan dekat batas ini belum diisolasi lebih lanjut. Pada update 586 dan 587 semua 91 gradien dan 125 tensor bobot atau state yang diperiksa per update masih finite.

Kontrol seed 73 mereproduksi semua 11 hasil validasi dan rata-rata 20 loss pada arsip sebelumnya. Diagnostik seed 73 dan 42 memakai checkpoint 550 yang lolos verifikasi hash. Seed 123 diulang dari inisialisasi karena gagal sebelum 550. Semua nilai validasi pada pengulangan seed 123 sama dengan kontrol.

## Batas pengujian

Pemeriksaan FP32 hanya mencakup forward batch gagal tanpa backward atau update tambahan. Kenaikan loss validasi sebelum overflow masih perlu diteliti. Hasil ini belum membuktikan stabilitas training setelah perubahan presisi atau penyebab pertumbuhan aktivasi. Tidak ada perubahan learning rate atau kernel produksi.

Petunjuk reproduksi tersedia di docs/recovery.md.
