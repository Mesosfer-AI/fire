# Fire vs PyTorch

## Google Colab

1. Buka [Colab](https://colab.research.google.com/) dan unggah `Fire_vs_PyTorch.ipynb` melalui **File → Upload notebook**.
2. Pilih **Runtime → Change runtime type → T4 GPU**. Untuk membandingkan dengan hasil 9e9523e7, pertahankan `full`, 8 thread, dan `scoped`, lalu jalankan **Run all**.
3. Simpan ZIP berisi `baseline.csv` (9e9523e7), `previous.csv` (791c7901), `comparison.csv` dan `raw.json`. Periksa `environment.complete`, peringatan kedua pembanding, `issues` dan `checks` sebelum memakai angkanya. Jika proses terputus tetapi runtime masih aktif, jalankan sel unduhan untuk mengambil hasil parsial.

## Profil latest dan data nyata

Notebook memakai `AB=latest`. Profil full mengukur PyTorch eager, Fire standar dan Fire dengan optimizer native. Untuk D12 FP16, kedua versi Fire memakai residual FP32, pengembalian skala MLP FP32 dan RMSNorm gabungan. Versi optimizer native menguji Muon compact dan Tensor Core dalam urutan ABBA. Waktu per langkah memakai batch sintetis tetap. Profil PyTorch tidak memakai `torch.compile`.

Dengan `REAL_DATA=True`, notebook juga menjalankan pengujian terpisah setelah pengukuran waktu. Untuk mengulang dari root Fire di T4 dengan dependensi Colab, gunakan perintah berikut.

```bash
python benchmark/run.py --profile full --ab latest --threads 8 --workers scoped
python benchmark/real_data.py
python -u benchmark/real_train.py
```

Pengujian memakai [ClimbMix](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) dari NanoChat. Tokenizer ByteLevel BPE dengan 32.768 token dilatih dari sekitar 8 juta karakter pertama shard 00000. Dokumen setelahnya menghasilkan 300 batch training unik. Delapan batch validasi berasal dari shard 06542. Setiap dokumen diakhiri token 0. Target adalah token berikutnya. `target/climbmix/manifest.json` merekam hash berkas dan urutan token.

Tiap seed memakai snapshot bobot awal PyTorch yang dimuat kembali oleh Fire. Kedua model memakai masukan yang sama, residual FP32 dan penskalaan MLP. Fire memakai kernel gabungan, AdamW fused dan Muon Tensor Core. PyTorch memakai operator eager dan optimizer NanoChat. Loss validasi dihitung sebelum training dan setiap 50 update. Untuk uji singkat gunakan `--seeds 73 --steps 50`. Hasil ini menguji stabilitas awal pada sampel kecil dan tidak mengukur kualitas model setelah pretraining penuh.

## Perbandingan forward D12 FP16

Profil latest untuk Fire D12 FP16 menggabungkan dua perkalian skalar, penjumlahan residual dan RMSNorm 768. Proyeksi MLP FP16 dikali empat dalam FP32 dan langsung dijumlahkan ke stream FP32. Set `FIRE_NANOCHAT_RESIDUAL_MIX=0` sebelum memulai proses untuk memakai jalur sebelumnya. Opsi ini tidak mengubah softcap, attention atau Muon.

Sesudah build full dan persiapan data melalui `benchmark/real_data.py`, gunakan perintah berikut untuk mengukur kedua jalur di GPU yang sama.

```bash
python benchmark/compare_forward.py --real-steps 200
```

Tanpa `--real-steps`, skrip hanya menjalankan tes kernel, benchmark sintetis lama–baru–baru–lama dan pengecekan checksum gradien update 15 serta 20. Setiap run memakai proses baru, 4 warmup dan 10 step terukur. Di Colab, jalankan sel berikut setelah benchmark dan sebelum mengunduh ZIP agar hasilnya ikut diunduh.

```python
subprocess.run([sys.executable, "benchmark/compare_forward.py", "--real-steps", "200",
                "--out", str(output / "forward-results")], cwd=root, check=True)
```

File `real-<seed>-0.json` dan `real-<seed>-1.json` membandingkan Fire lama dan Fire dengan fusion. PyTorch menyediakan bobot awal bersama. Kedua run memakai batch ClimbMix yang sama.

## Profil backward D12 FP16

Profil latest memakai softcap 15 fused untuk logits NanoChat FP16 dengan residual FP32. Cast logits ke FP32 dan softcap dihitung bersama. Backward menghitung ulang tanh dari input FP16 dan mengembalikan gradien FP16. Gunakan `python benchmark/check_softcap.py` setelah build untuk membandingkan dengan ekspresi eager, termasuk input transpose.

Untuk mengisolasi perubahan dalam proses baru, set `FIRE_NANOCHAT_SOFTCAP=0` untuk kembali ke ekspresi lama, `FIRE_CUDA_ATTN_REUSE=0` untuk kembali ke kernel attention tanpa precompute delta, atau `FIRE_CUDA_RMS128_BWD=0` untuk memaksa kernel RMSNorm umum. Ketiga opsi ini tidak mengganti implementasi autograd. Untuk membandingkan autograd gunakan build baseline terpisah.

Opsi `--framework fire` pada profiler membatasi pengukuran ke Fire. Setiap trace menyimpan `grad_sha256` per parameter dari gradien yang dikonversi ke FP32 di CPU setelah perekaman. Bandingkan digest antara build pada framework, input dan nomor update yang sama.

Di T4 setelah build profil full, jalankan `python benchmark/profile_backward.py` dari root Fire. Di notebook gunakan sel opsional berikut setelah benchmark dan sebelum mengunduh ZIP.

```python
subprocess.run([sys.executable, "benchmark/profile_backward.py",
                "--out", str(output / "backward-profile")], cwd=root, check=True)
```

Skrip memerlukan Nsight Systems (`nsys`). Setiap framework menjalankan kontrol tanpa profiler, lalu dua proses baru untuk merekam hanya backward pada update 15 dan 20. Keduanya memakai konfigurasi sintetis D12 FP16 dari profil latest. Hasil kontrol berisi median 10 pengukuran setelah 4 warmup. Bandingkan waktu normal dari kontrol. Trace memiliki overhead dan dipakai untuk melacak kernel, konfigurasi peluncuran dan transfer. Norma gradien diambil sesudah perekaman. Verifikasi loss update 15 terhadap validation_loss kontrol framework yang sama.

Di JSON, `kernel_busy_ms` menghitung gabungan interval kernel. `gap_ms` adalah waktu tanpa kernel di antara kernel pertama dan terakhir, yang bisa mencakup transfer memori. Waktu API host bisa tumpang tindih dengan eksekusi GPU. Jangan menjumlahkannya dengan waktu kernel. Jumlah register dan shared memory adalah alokasi per thread dan per blok, bukan pengukuran occupancy.

Untuk mengukur persiapan autograd di CPU, jalankan `python benchmark/profile_backward_host.py` secara terpisah setelah build. Skrip memakai salinan sementara crate Rust, mengompilasi ulang mode release dan memuat library tersebut hanya di proses pengujian. Hasil `backward-host.json` mencatat waktu dalam mikrodetik dari 24 backward. Median diambil dari 10 pengukuran fase terakhir. Jalankan saat GPU bebas agar proses lain tidak memengaruhi hasil.

## Muon Tensor Core pada D12

Gunakan build GPU dari notebook terbaru agar `target/muon.so` mendukung mode ini. Jalankan dari root Fire.

```bash
python benchmark/verify_compact.py --tc
python benchmark/benchmark_residual.py --tc-muon
python benchmark/verify_fp16.py --fused --fp32-residual --fused-rms --tc-muon --updates 300
python benchmark/verify_fp16.py --fused --fp32-residual --fused-rms --updates 300 --seeds 73
```

`FIRE_MUON_TC=1` membutuhkan mode compact dan simetris dengan `FIRE_MUON_POLAR=0`. Matriks 768×768, 768×3072 dan 3072×768 memakai operand FP16 untuk pembentukan Gram, kuadrat Gram, dan aplikasi transformasi. cuBLAS mengakumulasi ke FP32. Momentum, varians, koefisien, produk antartransformasi dan bobot tetap FP32. Cabang ini masih eksperimental. Uji perbandingan state memakai gradien yang sama selama 10 update per bentuk, dengan ambang galat relatif 0,001 pada bobot dan varians serta kesamaan eksak pada momentum.

Pada residual FP32, keluaran proyeksi MLP sekarang dikonversi ke FP32 sebelum faktor 4 dikembalikan. Gunakan `--legacy-restore` untuk mengulang perilaku lama pada seed 73. Dalam replay lama dengan RMSNorm gabungan, loss pertama yang tidak finite muncul setelah 213 update. Di blok 11, kuadrat ReLU masih finite dan keluaran MLP mengandung 8192 Inf. Lihat [log diagnostik](results/probe213.log).

### Pengukuran Tesla T4

Kedua mode memakai RMSNorm gabungan dan mengembalikan skala MLP dalam FP32. Uji seed 42 menjalankan urutan compact, Tensor Core, Tensor Core, compact. Tiap proses memakai 4 step pemanasan dan 10 step terukur. Waktu training adalah median gabungan 20 sampel per mode. Waktu Muon adalah rerata dua median fase tersinkronisasi, diukur terpisah dari training step.

| Metrik | Compact FP32 | Tensor Core |
|---|---:|---:|
| Muon (ms) | 347,27 | 191,36 |
| Training step (ms) | 566,03 | 410,26 |
| Token/detik | 3.618 | 4.992 |
| VRAM aktif puncak (MiB) | 6.601,74 | 6.628,73 |

| Seed | Loss @200 | Loss @300 | Rerata 281–300 |
|---|---:|---:|---:|
| 42 | 0,03266 | 0,02660 | 0,02586 |
| 73 | 0,01372 | 0,02119 | 0,02112 |
| 123 | 0,02978 | 0,02089 | 0,02809 |

Semua 903 loss Tensor Core finite pada batch sintetis tetap. Pada seed 73, [kontrol compact FP32](results/control73.log) dengan pengembalian skala FP32 masih gagal setelah 235 update. Penyebab kegagalan kedua ini belum dilokalisasi. Ini belum mengukur konvergensi pada data nyata. Lihat [perbandingan](results/muon-tc.json), [sampel waktu](results/tc-final.log), [riwayat loss](results/tc300.log), dan [grafik seed 73](results/muon-seed73.svg).

## Profil attention forward D12 FP16

Jalankan dari root Fire di Colab setelah setup profil full dan build release. Gunakan GPU yang sama tanpa pekerjaan CUDA lain. Dua perintah profil memerlukan Nsight Systems.

```bash
python benchmark/real_data.py
FIRE_CUDA_HEAD128_PACK=0 FIRE_CUDA_SOFTMAX512=0 python benchmark/profile_forward.py att-old.json
FIRE_CUDA_HEAD128_PACK=1 FIRE_CUDA_SOFTMAX512=1 python benchmark/profile_forward.py att-new.json
python benchmark/compare_forward.py --attention --real-steps 200 --out attention-results
```

Profil merekam forward kelima. Untuk tensor FP16 rank 4 dengan dimensi terakhir 128 yang contiguous dan baris selaras 16 byte, kernel pack menyalin 128 bit per thread. Softmax khusus menangani attention FP16 [B,H,512,128] tanpa GQA ketika seluruh 512 query diproses sekaligus dan jumlah baris maksimal 65.535. Setiap blok 256 thread mereduksi dua skor per thread dalam FP32. Bentuk lain tetap memakai jalur umum untuk operasi yang tidak memenuhi syarat.

Opsi `--attention` menahan residual mix aktif pada kedua jalur. Skrip membandingkan output dan dQ/dK/dV, mengukur urutan lama–baru–baru–lama, lalu membandingkan hash gradien update 15 dan 20. Pengujian ClimbMix memakai snapshot awal yang sama per pasangan seed 73, 42 dan 123. Hilangkan `--real-steps 200` untuk melewati ClimbMix.

## Stabilitas forward D12 FP16

Setelah build GPU, jalankan dari root Fire di Colab dengan batch sintetis tetap 4 × 512.

```bash
python benchmark/verify_fp16.py --original
python benchmark/verify_fp16.py
python benchmark/verify_fp16.py --polar --updates 32
python benchmark/verify_fp16.py --fused --updates 200
python benchmark/verify_fp16.py --fused --fp32-backout --updates 200
python benchmark/verify_fp16.py --fused --fp32-residual --updates 200
python benchmark/verify_fp16.py --fused --fp32-residual --fused-rms --updates 200
```

Perintah pertama menguji baseline dan mengembalikan kode keluar 1 jika loss tidak finite. Dua perintah berikutnya memakai penskalaan terpisah. Empat perintah terakhir menjalankan kernel CUDA gabungan dengan Muon compact untuk seed 73, 42 dan 123. Indeks 0 pada `loss` adalah forward sebelum update pertama. Jika loss tidak finite, `finite_prefix` memuat sampel sebelum kegagalan.

### Fusi residual dan RMSNorm

Jalankan `python benchmark/benchmark_residual.py` setelah build GPU. Skrip memeriksa nilai residual, hasil normalisasi, dan gradien kedua input terhadap operasi terpisah. Pengukuran D12 memakai seed 42 dalam empat proses terpisah dengan urutan lama, baru, baru, lama. Tiap proses menjalankan 4 step pemanasan lalu 10 step terukur, termasuk optimizer.

Aktifkan `--fused-rms` bersama `--fp32-residual` untuk uji stabilitas, atau tambahkan `FIRE_NANOCHAT_FUSED_RMS=1` pada konfigurasi residual FP32. Kernel CUDA khusus lebar 768 menjumlahkan dua kontribusi residual sebelum attention, lalu menjumlahkan keluaran attention dan residual sebelum MLP. Setiap pemanggilan menghasilkan residual FP32 dan RMSNorm FP16 dengan epsilon 1e-5. Penjumlahan setelah MLP tetap terpisah karena ada perkalian koefisien antarblok. Backward memakai gradien RMSNorm FP32 yang sudah ada.

Opsi `--fp32-residual` menyimpan residual [4, 512, 768] dalam FP32 dari sebelum blok pertama sampai RMSNorm akhir. Setiap blok menghitung RMSNorm pada residual FP32, mengirim hasil FP16 ke attention dan MLP, lalu mengubah keluaran tiap cabang ke FP32 sebelum penjumlahan. Proyeksi logit tetap menerima FP16. Pada forward pertama skrip memeriksa dtype masuk dan keluar dari 12 blok dan 24 cabang. Untuk memakai mode ini di benchmark biasa, aktifkan `FIRE_NANOCHAT_SCALE_MLP=fused` dan `FIRE_NANOCHAT_FP32_RESIDUAL=1`.

Pada seed 73, kernel gabungan saja menghasilkan Inf setelah 187 update di input RMSNorm terakhir. Semua keluaran blok masih finite. Opsi `--fp32-backout` mengaktifkan `FIRE_NANOCHAT_FP32_BACKOUT=1` untuk menghitung `x - backout_lambda * x_backout` dan RMSNorm dalam FP32, lalu mengembalikan dtype semula sebelum proyeksi logit. Ini hanya mengubah instance GPT yang diuji dan memeriksa ekspresi sumber NanoChat sebelum menggantinya. Pantau juga tren loss karena semua nilai finite belum menjamin konvergensi.

Untuk mengaktifkannya pada benchmark Fire D12 FP16, gunakan `FIRE_NANOCHAT_SCALE_MLP=fused`. Kernel membaca FP16, menghitung `h = max(x, 0) / 2` dalam FP32, lalu menyimpan `h * h` sebagai FP16. Backward menghitung `grad * h` langsung dari input asli dalam FP32. Akumulasi FP32 berlangsung di GEMM proyeksi cuBLAS. Faktor 4 tetap diterapkan sesudah proyeksi tanpa bias. Periksa `fused_fp16_mlp` dan `scaled_fp16_mlp` saat membandingkan hasil.

Pada T4, kuadrat ReLU pertama yang menghasilkan Inf terjadi di blok 0 setelah 14 update untuk seed 123 dan blok 4 setelah 30 update untuk seed 73. Aktivasi 261 dan 263,25 menghasilkan kuadrat yang melampaui 65.504. Dengan `FIRE_NANOCHAT_SCALE_MLP=1`, Fire D12 FP16 menghitung `4 * c_proj((relu(c_fc(x)) * 0.5).square())`. Proyeksi harus tanpa bias. Penskalaan memperluas rentang kuadrat hingga hampir 512, tetapi pembulatan dan underflow FP16 bisa mengubah lintasan loss. Benchmark biasa mempertahankan baseline. Bandingkan hasil dengan nilai `scaled_fp16_mlp` yang sama.

### Hasil fusi RMSNorm pada T4

Dalam dua putaran pengukuran, median gabungan 40 step per mode berubah dari 591,235 menjadi 586,187 ms. Selisih antarversi per putaran mencapai 7,458 dan 0,450 ms. VRAM aktif puncak turun dari 6781,739 menjadi 6565,739 MiB. Profil dua forward dan backward mencatat 48 pemanggilan kernel baru serta 120 peluncuran kernel lebih sedikit. Lihat [ringkasan dan loss](results/rms-comparison.json), [putaran pertama](results/rms-bench.log), [pengulangan](results/rms-repeat.log), dan [profil GPU](results/rms-kernels.csv).

| Seed | Loss @200 terpisah | Loss @200 gabungan | Rerata 181–200 terpisah | Rerata 181–200 gabungan |
|---|---:|---:|---:|---:|
| 42 | 0,05534 | 0,03297 | 0,04006 | 0,03073 |
| 73 | 0,11688 | 0,08418 | 0,08518 | 0,09564 |
| 123 | 0,03040 | 0,03036 | 0,03033 | 0,03027 |

Semua loss finite. Perbedaan lintasan pada batch sintetis berulang belum cukup untuk menyimpulkan kualitas training pada data nyata.

### Hasil uji T4 pada 200 update

| Seed | Terpisah @48 | Fused @48 | Fused @200 | Fused + backout FP32 @200 | Fused + residual FP32 12 blok @200 |
|---|---:|---:|---:|---:|---:|
| 42 | 0,06159 | 0,06070 | 0,03771 | Gagal @173 | 0,05534 |
| 73 | 0,06061 | 0,05040 | Gagal @187 | 0,28403 | 0,11688 |
| 123 | 0,04523 | 0,04233 | 0,03310 | 0,06512 | 0,03040 |

Residual FP32 sepanjang 12 blok menghasilkan 201 loss finite per seed, termasuk nilai awal. Seed 73 mencapai 0,01940 pada update 58 sebelum naik lagi. Lihat [grafik](results/residual200.svg), [hasil per seed](results/residual200.json), dan [profil Nsight](results/residual200-kernels.csv). Profil terpisah merekam dua forward dan backward tanpa optimizer.

Pada replay seed 42 dengan backout FP32, puncak absolut keluaran blok 10 mencapai 65.248. Keluaran blok 11 sudah mengandung Inf sebelum operasi backout. Kedua opsi tetap eksperimental. Lihat [riwayat loss](results/fused-relu2-stability.json) dan log replay [seed 42](results/debug42.log) serta [seed 73](results/relu2debug.log). Baseline sebelumnya hanya diuji sampai 48 update.

## Polar Express dengan satu Gram untuk lima iterasi

Pilih `--ab polar` dengan profil full pada Tesla T4 untuk membandingkan compact, polar, polar, compact. Eksperimen ini hanya berlaku pada matriks 768×3072 dan 3072×768 dengan lima iterasi FP32. Sepuluh update awal setiap grup memakai jalur compact agar fase awal tetap sama. Mulai update ke-11, jalur polar memakai satu Gram dan satu aplikasi transformasi. Produk polinomial dari Gram yang sama simetris dalam aritmetika eksak. Pembulatan FP32 dapat mengubah simetri, sehingga hasil pencerminan blok perlu diuji terhadap compact.

Untuk satu update setelah peralihan, total perkalian skalar dalam GEMM tiga grup utama D12 turun dari 1140×768³ ke 910×768³. Angka ini menghitung blok diagonal secara penuh dan tidak memasukkan operasi elemen per elemen atau grup 6×12. Jalankan `python benchmark/polar_report.py benchmark/results/results-3e55da88.zip` untuk memisahkan sampel sebelum dan sesudah peralihan. Pada konfigurasi standar, median step meliputi update 5–14, sedangkan pengukuran fase Muon memakai update 15–24. Gunakan `--warmup 10 --steps 10` untuk mengukur sepuluh step setelah peralihan.

Pada checkout T4 yang sudah dibangun, jalankan `python benchmark/verify_compact.py --polar` untuk uji 20 update dengan gradien yang sama. Uji tiga update bawaan hanya mencapai fase awal. Untuk profil step 14, aktifkan `FIRE_MUON_SYMMETRIC=1 FIRE_MUON_COMPACT=1` dan bandingkan `FIRE_MUON_POLAR=0` dengan `FIRE_MUON_POLAR=5` memakai `python benchmark/profile_muon.py`. Profil quick tidak menguji jalur lima iterasi ini.

## Polar Express dengan batch lebih besar

Profil full memakai `--ab compact`. Urutan D12 FP16 adalah simetris, compact, compact, simetris. Keduanya memakai lima iterasi Polar Express, koefisien NanoChat, FP32 dan restart Gram setelah tiga iterasi pada matriks rectangular. Periksa `checks.symmetric_then_compact` dan `checks.compact_then_symmetric`. Kedua urutan mewajibkan loss akhir identik.

Pada D12, Y menampung matriks sementara sampai transformasi terakhir tiap chunk. Akumulator akhir berada di luar Y. Buffer untuk jumlah per baris dipakai sementara sebagai tabel pointer cuBLAS. Dengan batas 82 MiB, satu batch memuat 12 matriks persegi atau 4 matriks rectangular, dibandingkan 6 atau 2 pada versi simetris. Blok simetris berukuran 128×128 sehingga hanya 21 dari 36 blok dihitung. Pada iterasi tengah chunk tiga langkah, M×acc dan M×G memakai satu panggilan batched GEMM. Kedua hasil tetap diperlukan. Pengurangan jumlah peluncuran kernel tidak sama dengan pengurangan FLOP.

Setelah build, jalankan `python benchmark/verify_compact.py` untuk membandingkan bobot dan kedua momen terhadap versi simetris setelah 10 update per bentuk, termasuk batch terakhir yang tidak penuh. Profilkan kedua jalur dengan `FIRE_MUON_SYMMETRIC=1 FIRE_MUON_COMPACT=0 python benchmark/profile_muon.py`, lalu ulangi dengan `FIRE_MUON_COMPACT=1`. Di luar benchmark, kedua flag harus aktif agar jalur compact dipilih.

## Muon simetris FP32

Gunakan `--ab symmetric` untuk mengulang eksperimen simetris. D12 FP16 berjalan dalam urutan Gram, simetris, simetris, Gram dengan seed 42, 4 warmup, 10 step terukur, fused AdamW, cache 4608 MiB dan Tensor Core attention backward pada kedua jalur. Lihat `checks.gram_then_symmetric`, `checks.symmetric_then_gram` dan `runs.muon/fire` di raw.json.

`FIRE_MUON_SYMMETRIC=1` mengaktifkan optimasi khusus engine Gram di benchmark. Untuk sisi pendek 768, produk X Xᵀ dan kuadrat pertama Gram per chunk memakai enam blok FP32 256×256 dari sembilan. Kernel transpose mengisi tiga blok sisanya. Tabel pointer cuBLAS memakai buffer Y sebelum dipakai untuk transformasi. Setelah pembaruan G melalui M G Mᵀ, pembulatan FP32 dapat mematahkan simetri sehingga kuadrat berikutnya tetap memakai GEMM penuh. Bentuk lain memakai jalur lama.

Setelah build di T4, jalankan `FIRE_MUON_SYMMETRIC=0 python benchmark/profile_muon.py` lalu ulangi dengan nilai 1. Diperlukan Nsight Systems. Skrip mengukur durasi kernel dari grup compute Muon pada step ke-14. Benchmark fase juga mencakup reduce, sinkronisasi dan operasi Python. Bandingkan waktu step secara terpisah.

## Tensor Core attention backward di Tesla T4

Pilih `--ab tensorcore` untuk mengulang eksperimen attention. Urutan D12 FP16 adalah P3, Tensor Core, Tensor Core, P3. Semua memakai native FP16, cache 4608 MiB, Gram Muon dan AdamW fused. Bandingkan `checks.p3_then_tensorcore` dan `checks.tensorcore_then_p3`. Nilai negatif pada delta waktu berarti Tensor Core lebih cepat. Validasi loss memakai toleransi karena urutan akumulasi berubah.

Di luar benchmark, aktifkan dengan `FIRE_CUDA_TC_ATTN_BWD=1` dan `FIRE_CUDA_TILED_ATTN=0`. Forward tetap memakai cuBLAS. Kernel khusus menangani FP16 MHA dengan D=128, panjang Q dan K sama dan kelipatan 32 hingga 32768, B×H hingga 65535, serta mask biasa, causal, window atau bias aditif. Bentuk lain mengikuti jalur lama.

Kernel utama memakai 256 thread dan 32.384 byte shared memory per blok. Q, K dan dO memakai load 128-bit jika alamat sejajar 16 byte dan load skalar untuk view lain. Swizzle XOR pada kolom menempatkan delapan baris dalam kelompok bank yang berbeda untuk `ldmatrix`. Setiap blok menghitung skor dan dP sekali per tile 32×32 dan memiliki 32 baris dK dan dV.

Untuk T ≤ 512 dan workspace hingga 32 MiB, blok menyimpan dS sebagai dua komponen FP16 dalam urutan fragmen MMA. Workspace membutuhkan 4×B×H×T² byte (24 MiB pada D12). Kernel kedua mengakumulasi dQ dalam FP32 sesuai urutan K dan langsung menulis FP16. Jika salah satu batas terlampaui, Fire memakai atomicAdd ke buffer FP32 sebesar 4×B×H×T×D byte, lalu mengonversinya ke FP16. Urutan penjumlahan pada jalur atomik dapat berubah antar-run.

Setelah build, jalankan `python benchmark/verify_tensorcore.py` dari root ekstraksi T4 dengan Nsight Systems. Skrip membandingkan gradien dengan P3, memeriksa hasil identik pada dua run D12, menguji T=544 dan memeriksa 24 peluncuran masing-masing kernel utama dan dQ dalam dua backward D12.

## Static memory planner dan attention backward

Pilih `--ab static` untuk eksperimen ini. Di luar benchmark kedua fitur perlu diaktifkan secara eksplisit. Urutan D12 FP16 adalah pool, fusion, plan, combined, combined, plan, fusion, pool. Semua memakai native FP16, cache 4608 MiB, Gram Muon, AdamW fused dan attention dense. Tabel utama memakai pengukuran combined pertama. Gunakan `--ab fp16` untuk mengulang eksperimen sebelumnya.

- `FIRE_STATIC_STEP=1` pada runner merekam satu step setelah inisialisasi optimizer. Alokasi uninitialized dan zeroed menggunakan slot 256-byte aligned berdasarkan ukuran dan masa hidup saat warmup. Slot dengan view aktif atau ukuran berbeda memicu alokasi pool biasa. Buffer yang diinisialisasi langsung dari host tetap melalui pool. Satu alokasi arena menahan seluruh ruang sampai plan dan view terakhir dilepas. `static_plan` mencatat kapasitas byte, jumlah slot, permintaan per step, hit dan miss untuk satu warmup replay dan step terukur. Validasi loss berlangsung di luar replay.
- `FIRE_CUDA_FUSED_ATTN_BWD=1` menyatukan konversi Q/K ke FP32 dengan softmax backward pada jalur cuBLAS P3 FP16 tanpa tiling untuk panjang Q dan K sama serta jumlah head sama. Perkalian matriks tetap dijalankan oleh cuBLAS. Jalur GQA, tiling dan panjang berbeda memakai konversi biasa.
- Eksperimen planner terbatas pada CUDA:0, thread yang sama dan stream default. Jangan gunakan dengan CUDA Graph capture, stream tambahan atau tensor yang dibagikan lintas thread.
- Setelah full build, jalankan `python benchmark/verify_static.py` dari root hasil ekstraksi untuk membandingkan output dan gradien, jumlah kernel lewat nsys serta penggunaan memori proses dengan sampling nvidia-smi. Pengujian ini terpisah dari pengukuran waktu.

## Forward dan backward FP16

Pilih `--ab fp16` untuk eksperimen cache. Ketiga varian training D12 FP16 memakai Gram Muon, AdamW fused, attention dense, dan seed 42. Urutannya software, hardware, reuse, reuse, hardware, software. `train/d12/float16/fire_fused` adalah pengukuran reuse pertama. Periksa `checks` untuk delta fase dan kesamaan loss akhir. Waktu fase memakai sinkronisasi terpisah. Jangan menjumlahkannya untuk menghitung durasi step.

- Software memakai konversi FP16 berbasis operasi bit dan indeks broadcast 64-bit. Gunakan `FIRE_CUDA_NATIVE_FP16=0` sebelum proses dimulai untuk mengulang kontrol ini.
- Hardware memakai instruksi konversi PTX dengan pembulatan ke terdekat genap dan penanganan payload NaN. Broadcast FP16 memakai pembagian indeks 32-bit jika jumlah elemen muat, dengan offset dan stride tetap lebar.
- Reuse juga menetapkan `FIRE_CUDA_TRAIN_CACHE_MIB=4608` untuk training D12 FP16. Variabel opsional ini menentukan batas memori idle per pool, menaikkan batas jumlah slab per ukuran, dan membulatkan alokasi besar ke kelipatan 256 KiB. Memori cache dilepas saat CUDA menolak alokasi karena kehabisan memori, lalu Fire mencoba sekali lagi. Di luar eksperimen, tanpa variabel ini batas cache tetap 512 MiB. `peak_active_mib` hanya mengukur alokasi aktif dan tidak mencakup cache.
- Setelah build Colab, jalankan `python benchmark/cache_sweep.py` dari root hasil ekstraksi untuk mengukur beberapa batas cache. `post_run_process_mib` adalah sampel nvidia-smi sesudah training saat model sudah dilepas. Untuk melihat kernel, jalankan `nsys profile --trace=cuda --sample=none --cpuctxsw=none -o prof python benchmark/profile_fp16.py` dengan FIRE_FFI_LIB mengarah ke target/release/libfire_ffi.so.

## Uji Muon

Gunakan `--ab gram` untuk eksperimen Muon. Pilih `--ab engine` untuk membandingkan hanya native langsung dengan Muon lama tanpa iterasi Gram. Skrip Colab memakai `GOOGLE_CLOUD_PROJECT` atau proyek aktif di `gcloud`. Jalankan `python -u benchmark/colab.py --interval 45` dari checkout yang sudah terhubung ke T4. Diperlukan nvcc dan cuBLAS di runtime. Profil quick hanya memeriksa kernel baru dan memakai optimizer lama untuk timing training.

D12 FP16 dengan AdamW fused diuji dalam urutan lama, native, Gram, Gram, native, lama. Lihat `ab/legacy_first/fire_fused`, `ab/native_first/fire_fused`, `train/d12/float16/fire_fused`, `ab/gram_first/fire_fused`, `ab/native_last/fire_fused`, dan `ab/legacy_last/fire_fused`. Untuk tabel utama training, `fire_fused` memakai Gram pada grup rectangular yang memenuhi syarat. Uji parity AdamW dan microbenchmark terpisah tetap memakai Muon lama.

- `native_muon.py` memasang engine khusus benchmark pada NanoChat sebelum forward pertama. Setiap grup matriks FP32 dengan kedua dimensi kelipatan 32 berbagi satu alokasi parameter. Gradien dibaca melalui daftar pointer saat step dan disalin bila tidak contiguous. Momentum dan workspace persisten dialokasikan melalui Fire. Target workspace 56 MiB, dengan minimal satu matriks per peluncuran. D12 memakai 6 matriks persegi atau 2 matriks rectangular per peluncuran. Irisan terakhir memakai sisa jumlah matriks. Stride bobot dan momentum pertama adalah R × C, sedangkan stride momen kedua adalah max(R,C). Grup kecil yang tidak selaras tetap memakai NanoChat.
- `muon.cu` menjalankan Nesterov, normalisasi baris, Polar Express, variance reduction dan cautious weight decay. Jalur langsung menghitung Gram baru pada tiap iterasi. Untuk rasio dimensi minimal 2, varian Gram memperbarui G dengan M G Mᵀ dan mengakumulasi transformasi M dalam blok 3 lalu 2 iterasi agar galat FP32 tidak terus terakumulasi. Koefisien berasal dari revisi NanoChat yang sama.
- `runs.muon/fire` membandingkan galat L2 relatif bobot dan kedua momen terhadap Fire lama pada tiga update termasuk gradien nol. Jalur native langsung harus identik pada ketiga tensor. Toleransi L2 relatif untuk Gram tetap 0,001. D12 FP16 juga memeriksa loss akhir native langsung terhadap jalur lama secara eksak pada kedua urutan dalam mode Gram. Periksa juga loss dan waktu step pada kedua urutan. Fase yang diukur dengan sinkronisasi terpisah tidak bisa dijumlahkan untuk menghitung waktu step.
- Eksperimen hanya mendukung satu GPU pada stream default dengan urutan parameter tetap dan graph yang telah dilepas setelah backward. Batas nama runtime ganda ditangani dengan koneksi langsung ke proxy Jupyter T4 yang memerlukan paket Python `websockets` dengan API sync. Kernel menulis storage langsung tanpa memperbarui version counter autograd. State engine ini belum mendukung checkpoint optimizer, penggunaan ulang graph, atau training terdistribusi. Statistik alokasi Fire tidak mencakup workspace internal cuBLAS.

## Uji pengindeksan Muon

Pilih `--ab muon` untuk mengulang eksperimen indexing lama. Fire d12 FP16 dengan fused AdamW dan attention dense berjalan dalam urutan kontrol, optimasi, optimasi, kontrol. Setiap proses membaca `FIRE_CUDA_STACK_INDEXING` sekali. Nilai 0 memakai pengindeksan umum, nilai 1 mengaktifkan pengindeksan khusus untuk broadcast skala dan perbandingan skalar pada tensor FP32 tiga dimensi.

Periksa `checks.generic_then_optimized` dan `checks.optimized_then_generic`. Nilai negatif pada `muon_delta_ms` dan `step_delta_pct` menunjukkan pengurangan waktu. Status passed memeriksa konfigurasi dan loss sintetis. Run d6a8dda3 memakai tiled pada perbandingan utama, jadi gunakan pasangan dalam sesi yang sama untuk menilai pengaruh perubahan Muon.

## Uji attention per blok

Jalankan `python benchmark/run.py --profile full --threads 8 --ab attention` untuk menguji urutan dense, tiled, tiled, dense. Run tiled pertama juga dipakai untuk perbandingan utama. Baca `checks.dense_then_tiled` dan `checks.tiled_then_dense` di raw.json. Nilai negatif pada step_delta_pct, backward_delta_ms dan peak_delta_mib menguntungkan tiled. Jika dua urutan menghasilkan arah berbeda, ulangi eksperimen. Status passed hanya memeriksa kesamaan konfigurasi dan kedekatan loss sintetis. Periksa juga gradien di attention/cuda dan attention/d12_mask.

Runner mengaktifkan `FIRE_CUDA_TILED_ATTN=1` kecuali pada kontrol dense. Di luar benchmark, Fire tetap memakai jalur lama secara default. Eksperimen berlaku untuk self-attention FP16 dengan jumlah head Q dan KV sama, panjang di atas 256, mask kausal, sliding window atau bias. Gunakan Q/K/V bernilai hingga. Melewati key masa depan dapat mengubah propagasi NaN/Inf. Batas ukuran dispatch P3 tetap berlaku.

Pada bentuk [4, 6, 512, 128], blok 256 query mengurangi kapasitas dua buffer FP32 S dan dP dari 48 menjadi 24 MiB. Akumulasi dV lintas blok memakai FP32 dan ada peluncuran kernel tambahan. Periksa VRAM dan waktu step utuh untuk menilai hasil bersih.

Profil full juga merekam operator ATen PyTorch untuk d12 FP16 setelah pengukuran waktu. Lihat [analisis kode PyTorch dan Fire](pytorch_reference.md) untuk membaca hasilnya.

Notebook membawa snapshot source lokal. Jalankan `python benchmark/package_colab.py` dari root repo untuk membuat ulang setelah perubahan. Generator menyertakan file core yang terdaftar di Git, modul Rust baru di bawah crates/*/src, kedua worker lama, dan skrip benchmark baru. Notebook hasil generasi diabaikan Git. Jangan bagikan notebook jika source bersifat privat.

| Profil | Pengukuran |
| --- | --- |
| cpu | Linear FP32 dengan bobot transpose, forward, backward, output, gradien input dan bobot |
| quick | CPU + linear CUDA, transfer 16 MiB dua arah, NanoChat d6 FP16, kesesuaian numerik, training dan inferensi KV cache |
| full | Quick + d6 FP32, training d12 FP16 dan FP32, Fire fused AdamW, pemeriksaan state, profil per operator |

## CLI

Gunakan Python dengan NumPy dan PyTorch, Rust stable dan Cargo. Profil GPU ditujukan untuk Linux CUDA. Runner membangun fire-ffi release dengan Cargo.lock dan mengambil revisi NanoChat yang ditetapkan di scripts/run_colab_t4_suite.py. Sediakan ruang disk untuk snapshot optimizer d12 sekitar 2 GiB di luar hasil kompilasi.

```sh
python benchmark/run.py --profile cpu
python benchmark/run.py --profile cpu --threads 2 --workers persistent
python benchmark/run.py --profile quick
python benchmark/run.py --profile full --threads 8 --workers scoped
python benchmark/run.py --profile full --warmup 5 --steps 20
python -m unittest discover -s benchmark -p "test_*.py"
```

Gunakan `--skip-build` untuk library yang sudah dibangun. Jika perlu, arahkan `FIRE_FFI_LIB` ke file DLL atau SO yang sesuai. Hasil default masuk ke direktori baru di `benchmark/results/`. Exit code 1 menandai masalah yang perlu diperiksa, termasuk fallback CPU yang terdeteksi atau worker gagal.

## Baseline training T4

[Data asli](baselines/t4-9e9523e7.json) berasal dari raw.json di results-9e9523e7.zip. SHA-256 data tersebut adalah `bb975fb678ed863c095f9b8a07c15550f56568d5bc0918d15ef9c0e08deda90c`. Snapshot Fire tercatat di environment.source. Setiap kasus memakai 4 warmup dan 10 step terukur.

| Median step (ms) | PyTorch | Fire eager | Fire fused AdamW |
|---|---:|---:|---:|
| d6 FP16 | 63,319 | 96,180 | 105,472 |
| d6 FP32 | 86,770 | 124,970 | 134,494 |
| d12 FP16 | 751,564 | 1.381,533 | 1.211,945 |
| d12 FP32 | 1.165,874 | 1.770,872 | 1.531,410 |

Profil full menghasilkan `baseline.csv` untuk setiap varian. Nilai negatif pada `step_delta_pct` berarti waktu turun. `relative_speedup` membandingkan rasio waktu PyTorch terhadap Fire sekarang dengan rasio pada baseline. Nilai di atas 1 berarti Fire makin cepat relatif terhadap PyTorch. Periksa juga `pytorch_delta_pct` karena kondisi GPU bisa berbeda antar sesi. Fase diukur terpisah sehingga delta fase tidak bisa langsung dijumlahkan. Ulangi pengukuran jika perubahannya kecil atau muncul peringatan konfigurasi.

Proyeksi CUDA FP16 dan FP32 diperiksa di luar timer linear memakai input [4,32,128] dan bobot [256,128]. Gradien bobot diharapkan contiguous. Penggabungan token mengubah urutan penjumlahan sehingga hasil diperiksa terhadap PyTorch dengan atol 0,001 untuk FP16 dan 1e-5 untuk FP32, rtol 1e-4.

## Cara membaca hasil

- `THREADS` mengatur batas thread CPU untuk kedua framework. Nilai awal di notebook adalah 8 dan di CLI adalah 1. Fire membaca `FIRE_NUM_THREADS` saat GEMM pertama, kemudian memakai `OMP_NUM_THREADS` jika variabel pertama tidak valid. Batas aktual mengikuti jumlah CPU yang tersedia. PyTorch juga menerima pengaturan OMP dan MKL yang sama.
- Untuk menguji penggunaan ulang thread, pilih minimal dua thread dan bandingkan `scoped` dengan `persistent` pada jumlah thread yang sama. Mode persistent menyalin panel terbatas dan memproses satu permintaan GEMM per pool pada satu waktu. Ukur dampaknya pada beban yang dituju.
- `timed_execution_stats` menjumlahkan operasi selama seluruh step training yang diukur. `timed_step_execution_stats` menyimpan rincian per step. `step_execution_stats` tetap menunjuk step terakhir untuk kompatibilitas.
- Quick dan full membandingkan output serta gradien Q, K, V attention kausal FP16 dengan input dan gradien upstream yang sama pada [1,2,257,64]. Pemeriksaan memakai atol 0,005 dan rtol 0,01. Profil full juga membandingkan norm kolom FP32 [12,768,3072] dengan operasi square, sum dan sqrt terpisah tanpa toleransi.

- `speedup` di atas 1 berarti Fire lebih cepat. Latensi memakai PyTorch/Fire, throughput memakai Fire/PyTorch. `fire_delta_pct` selalu 100 × (Fire/PyTorch − 1).
- Setiap pasangan dijalankan di proses terpisah dengan urutan PyTorch lalu Fire. Training eager memakai token sintetis, seed 42, d6 [4,256] atau d12 [4,512]. Seed sama antarframework tidak menjamin nilai RNG sama. Waktu step mencakup forward, loss, backward, optimizer dan zero grad. Pengukuran fase dilakukan terpisah dengan sinkronisasi CUDA.
- Default training dan transfer memakai 1 warmup + 3 sampel untuk quick, 4 + 10 untuk full. Linear mencatat satu panggilan awal tambahan. P95 dari sedikit sampel hanya indikatif. Untuk keputusan performa ulangi di runtime yang sebanding. Pengujian transfer mencakup alokasi tujuan dan sinkronisasi.
- Parity d6 memakai bobot dan batch PyTorch yang disalin ke Fire. Runner memberi peringatan jika selisih absolut maksimum empat loss melebihi 0,02 atau cosine similarity 64 logit prefill/decode di bawah 0,97. Ini ambang diagnostik awal. Linear memakai rtol 1e-4 dan atol 1e-5. State AdamW d6 dan d12 dibandingkan antara Fire eager dan fused. Parity d12 lintas framework belum diukur.
- KV cache d6 memakai batch 1 dan 8, prefill 128 token, decode 32 langkah dan 3 repetisi. Microbenchmark memakai konfigurasi worker asli, termasuk embedding, RMSNorm, matmul, RoPE, attention, MLP, softcap, cross-entropy, Muon dan AdamW.
- RAM adalah VmHWM proses Linux. VRAM aktif berasal dari allocator masing-masing framework. Reserved pool Fire dan peak reserved PyTorch dicatat terpisah di JSON. Statistik fallback tersedia untuk bagian yang diinstrumentasi worker.
- Durasi build hanya untuk Fire. PyTorch memakai wheel bawaan. Perbandingan clean build kedua framework, torch.compile, multi-GPU, ROCm, iGPU dan konvergensi dataset nyata belum diukur oleh suite ini.
