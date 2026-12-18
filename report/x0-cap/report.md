# LR x0 dan hilangnya gradien pada Fire D12

Keempat run di Colab Tesla T4 memakai ClimbMix, 1.000 batch unik 4 × 512, delapan batch validasi tetap, output proyeksi MLP FP32 dan GEMM backward FP16. Hanya LR AdamW x0_lambdas yang diturunkan dari 0,5 ke 0,05. Seluruh LR tetap konstan. Lihat [hasil sebelumnya](../optimizer/report.md) dan [data diagnostik](summary.json).

| Seed | Konstan lama | Warmup dan decay | LR x0 0,05 | Terbaik (update) | Matriks tetap pada update 1.000 |
|---|---:|---:|---:|---:|---:|
| 42 | 9,72660 | 7,61160 | 6,65009 | 6,30273 (700) | 6/78 |
| 73 | 9,72948 | 10,00517 | 6,49211 | 6,37445 (800) | 0/78 |
| 123 | 9,65500 | 8,66022 | 6,45773 | 6,35559 (700) | 0/78 |
| Rata-rata | 9,70369 | 8,75900 | 6,53331 | | |

Angka pada tiga kolom pertama setelah seed adalah loss validasi akhir. Seluruh seed membaik dibanding kedua pembanding. Pada semua seed, loss akhir masih lebih tinggi dari titik terbaik. Uji ini belum menetapkan LR optimal atau kestabilan jangka panjang.

## Diagnosis seed 73

Snapshot awal dan hash batch cocok dengan eksperimen sebelumnya untuk ketiga seed. Kontrol baru seed 73 mereproduksi 1.000 loss training, seluruh 21 validasi serta hash akhir parameter dan state optimizer secara eksak. Perbandingan terperinci di bawah hanya untuk seed 73. Pengukuran dilakukan pada update 1, 50, 150 hingga 950 setiap 100 langkah, lalu 1.000.

| Metrik pada update 1.000 | LR x0 0,5 | LR x0 0,05 |
|---|---:|---:|
| Maksimum absolut x0_lambdas | 292,93 | 30,36 |
| Maksimum absolut resid_lambdas | 3,735 | 2,143 |
| Gradien nonnol menjadi nol saat cast FP16 | 99,94% | 80,79% |
| Matriks native dengan gradien seluruhnya nol | 64/72 | 41/72 |
| Median RMS momentum per matriks | 2,83e-19 | 7,41e-8 |
| Median RMS buffer variance per matriks | 5,88e-15 | 1,32e-3 |
| Usulan perubahan nonnol hilang saat pengurangan FP32 | 39,750% | 0,00462% |
| Matriks native tanpa usulan perubahan nonnol | 23 | 0 |
| Matriks native dengan semua usulan nonnol hilang | 21 | 0 |

Cast diukur dengan mengulang konversi GPU pada gradien FP32 keluaran MLP c_proj yang disimpan setelah backward. Pada kontrol, 80,40% elemen nonnol menjadi nol di update 450, termasuk seluruh blok 7–11. Saat itu hanya 0,01803% usulan perubahan nonnol yang hilang pada pengurangan FP32. Pada LR x0 rendah, angka tersebut masing-masing 18,65% dan 0,00033%. Di update 1.000 dengan LR rendah, gradien proyeksi blok 0, 1, 2 dan 11 menjadi nol seluruhnya setelah cast.

Kedua buffer Muon masih nonnol pada semua 72 matriks native di langkah terakhir kedua run. Momentum dapat bertahan setelah gradien saat ini hilang. Penghitung CUDA mencakup perubahan gabungan dengan weight decay sebelum pengurangan FP32. Perubahan bobot tidak membuktikan bahwa gradien baru masih mengalir. Enam matriks di luar kernel native hanya diukur dari perubahan bobot aktual. Persentase underflow menghitung elemen, tanpa pembobotan besar gradien. Penyebab hilangnya gradien di setiap operasi backward belum diisolasi.

## Reproduksi

Ikuti [persiapan D12](../../docs/recovery.md#compare-optimizer-schedules) dengan wheel terpasang dan snapshot awal tiap seed. Jalankan dari root dalam direktori hasil baru.

```bash
nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC -DFIRE_MUON_ROUND_PROBE benchmark/muon.cu -lcublas -o target/muon_probe.so
python benchmark/optimizer_study.py --seed 73 --init target/p73/init.npz --mode constant --diagnose --out target/probes/control_73.json
python benchmark/optimizer_study.py --seed 73 --init target/p73/init.npz --mode constant --diagnose --x0-cap 0.05 --out target/probes/cap_73.json
for seed in 42 123; do
    python benchmark/optimizer_study.py --seed "$seed" --init "target/p$seed/init.npz" --mode constant --x0-cap 0.05 --out "target/probes/cap_$seed.json"
done
```
