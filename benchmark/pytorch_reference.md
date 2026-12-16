# Mengapa satu step NanoChat lebih cepat di PyTorch?

Pada [run a5668f6a](baselines/t4-a5668f6a.json), d12 FP16 di T4 memakai 8 thread dan mode scoped. Waktu satu step Fire dengan fused AdamW turun dari [1.211,945 ms](baselines/t4-9e9523e7.json) menjadi 1.152,316 ms. Dibandingkan PyTorch pada sesi kedua, Fire masih membutuhkan tambahan 390,941 ms per step.

| Pengukuran (ms) | PyTorch | Fire fused AdamW | Fire − PyTorch |
| --- | ---: | ---: | ---: |
| Step utuh | 761,375 | 1.152,316 | +390,941 |
| Forward | 55,261 | 100,059 | +44,798 |
| Backward | 91,314 | 274,974 | +183,660 |
| Muon | 559,265 | 791,530 | +232,265 |
| AdamW | 74,454 | 24,041 | −50,413 |

Fase diukur terpisah dengan sinkronisasi. Gunakan selisih fase untuk menentukan prioritas. Penjumlahan fase tidak merekonstruksi waktu step utuh.

## Jalur kode yang perlu dibandingkan

Referensi lokal PyTorch v2.14.1 berada di commit `5c4886908584029761b579af026dcfb627c84070`. Colab melaporkan 2.14.1+cu130. Run lama belum menyimpan hash build. [Runner](../scripts/benchmark_nanochat_colab_t4.py) menonaktifkan torch.compile untuk perbandingan eager.

1. **Muon.** [Optimizer NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py) mengolah tumpukan matriks. Setiap tensor sementara sebesar tumpukan menambah lalu lintas memori. PyTorch dapat melewatkan [skalar CPU sebagai nilai kernel](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/Loops.cuh#L213) dan [menggabungkan salinan beberapa tensor](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/ForeachBinaryOpList.cu#L413) jika syaratnya terpenuhi. Fire membentuk [tensor skalar](../python/fire/tensor.py) dan [menyalin per parameter](../crates/fire-tensor/src/ops/foreach.rs). Perubahan pertama di [sub_](../crates/fire-tensor/src/tensor/inplace_surface.rs) memperbarui tumpukan FP32 langsung saat no_grad, bentuk sama, penyimpanan terpisah dan data kontigu. Pengaruh masing-masing operasi pada waktu GPU masih perlu diukur.
2. **Attention backward.** [Seleksi SDPA PyTorch](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp#L455) mengecualikan T4 (SM75) dari FlashAttention bawaan dan cuDNN SDPA. Jalur efficient attention [forward](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/transformers/cuda/attention.cu#L1925) dan [backward](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/transformers/cuda/attention_backward.cu#L810) dapat memakai stride Q/K/V dan memproses blok. Mask dan bentuk tensor memengaruhi pemilihan backend. Jalur math juga mungkin dipakai.
3. **Layout dan memori.** [Jalur cuBLAS P3 Fire](../crates/fire-backend/src/cuda/ops_dispatch_p2.rs) merapikan view BTHD → BHTD ketika diperlukan. Saat backward, dua buffer FP32 untuk skor dan dP berukuran 4 × 6 × 512 × 512 masing-masing memerlukan 24 MiB. Angka 48 MiB ini hanya untuk dua buffer saat aktif bersamaan. Perubahan sekarang menyalin baris yang selaras dalam unit 8 byte. Salinan dan buffer kuadratik masih ada.

## Cara menguji dugaan ini

Jalankan profil full. Di raw.json buka `runs["trace/d12/float16/pytorch"]`. Cocokkan git_version lalu periksa attention_ops untuk nama efficient, math atau backend lain. Beberapa jalur bisa muncul sekaligus karena NanoChat memakai attention kausal penuh dan berjendela. Periksa optimizer untuk operasi copy, mul dan matmul. Hitungan ATen berasal dari sisi CPU setelah benchmark dan tidak menunjukkan jumlah peluncuran kernel atau durasi GPU.

Periksa output dan gradien Q/K/V pada view nonkontigu, loss, state optimizer serta fallback. Bandingkan step utuh di previous.csv dan baseline.csv. Untuk mengisolasi kontribusi tiap perubahan, ulangi dengan satu perubahan per run pada GPU dan konfigurasi yang sama.
