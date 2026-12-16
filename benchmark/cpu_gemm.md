# Pengukuran worker GEMM Fire pada Windows

14 Desember 2026 · Rust 1.98.1 · 12 CPU logis tersedia · FP32 · empat thread · release

Setiap angka adalah median dari 31 operasi setelah 10 pemanasan dalam satu proses. Urutan proses adalah scoped, persistent, persistent, scoped. Beban lain di mesin, termasuk kompilasi, dapat memengaruhi hasil. Ini pengukuran internal Fire dengan matriks sintetis. Perbandingan PyTorch, RAM dan GPU tidak diukur dalam percobaan ini.

| Bentuk A × B | Scoped 1 (ms) | Persistent 1 (ms) | Persistent 2 (ms) | Scoped 2 (ms) |
|---|---:|---:|---:|---:|
| [32,128] × [128,128] | 0,268 | 0,078 | 0,065 | 0,321 |
| [128,384] × [384,384] | 1,551 | 1,783 | 1,958 | 1,858 |
| [2,1,32,128] × [1,4,128,128] | 0,459 | 0,696 | 0,823 | 0,647 |

Worker persisten mengurangi biaya pembuatan thread untuk kasus kecil. Dua bentuk lain belum menunjukkan keuntungan yang konsisten. Karena mode persisten memerlukan penyalinan panel dan berbagi satu pool, mode ini tetap opsional.

Untuk mengulangi pengukuran dengan contoh Rust yang sama dari root repo, jalankan perintah PowerShell berikut.

```powershell
cargo build --release --locked -p fire-backend --example gemm_compare
$env:FIRE_NUM_THREADS = "4"
foreach ($mode in @("scoped", "persistent", "persistent", "scoped")) {
    $env:FIRE_CPU_GEMM_WORKERS = $mode
    & ./target/release/examples/gemm_compare.exe
}
```
