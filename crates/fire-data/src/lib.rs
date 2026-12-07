#![forbid(unsafe_code)]
//! Native Rust streaming `Dataset`, `Sampler`, multi-threaded prefetch `DataLoader`,
//! and causal LLM `TokenBatchLoader` for the Fire deep learning framework.

pub mod dataloader;
pub mod dataset;
pub mod sampler;
pub mod sampler_ext;
pub mod token_stream;

pub use dataloader::{DataLoader, DataLoaderConfig, DataLoaderIter};
pub use dataset::{Dataset, TensorDataset};
pub use sampler::{BatchSampler, RandomSampler, Sampler, SequentialSampler};
pub use sampler_ext::{DistributedSampler, WeightedRandomSampler};
pub use token_stream::{TokenBatchLoader, TokenFileFormat, TokenStreamDataset};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;

    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::{
        BatchSampler, DataLoader, DataLoaderConfig, Dataset, RandomSampler, Sampler,
        SequentialSampler, TensorDataset, TokenBatchLoader, TokenFileFormat, TokenStreamDataset,
    };

    fn unique_temp_path(label: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("fire_data_{label}_{}.bin", std::process::id()));
        p
    }

    #[test]
    fn tensor_dataset_zero_copy_and_validation() -> FireResult<()> {
        let features = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
        let labels = Tensor::from_i32(&[10, 20, 30], &[3], Device::Cpu)?;
        let feat_sid = features.storage_id();
        let lbl_sid = labels.storage_id();

        let ds = TensorDataset::new(vec![features, labels])?;
        assert_eq!(ds.len(), 3);
        assert!(!ds.is_empty());

        let sample = ds.get(1)?;
        assert_eq!(sample.len(), 2);
        assert!(sample[0].is_view());
        assert!(sample[1].is_view());
        assert_eq!(sample[0].storage_id(), feat_sid);
        assert_eq!(sample[1].storage_id(), lbl_sid);
        assert_eq!(sample[0].dims(), &[2]);
        assert_eq!(sample[0].to_f32_vec()?, vec![3.0, 4.0]);
        assert_eq!(sample[1].dims(), &[] as &[usize]);
        assert_eq!(sample[1].to_i32_vec()?, vec![20]);

        // Out-of-bounds checks, including usize::MAX wraparound guard.
        assert!(matches!(ds.get(3), Err(FireError::OutOfBounds(_))));
        assert!(matches!(ds.get(usize::MAX), Err(FireError::OutOfBounds(_))));

        // Empty list, scalar tensor, and dim-0 mismatch checks.
        assert!(matches!(
            TensorDataset::new(vec![]),
            Err(FireError::InvalidArgument(_))
        ));
        let scalar = Tensor::from_f32(&[1.0], &[], Device::Cpu)?;
        assert!(matches!(
            TensorDataset::new(vec![scalar]),
            Err(FireError::ShapeMismatch(_))
        ));
        let a = Tensor::zeros(&[4, 2], DType::F32, Device::Cpu)?;
        let b = Tensor::zeros(&[3, 2], DType::F32, Device::Cpu)?;
        assert!(matches!(
            TensorDataset::new(vec![a, b]),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn sequential_and_random_sampler_determinism() {
        let mut seq = SequentialSampler::new(5);
        assert_eq!(seq.len(), 5);
        assert!(!seq.is_empty());
        assert_eq!(seq.indices(), vec![0, 1, 2, 3, 4]);
        assert_eq!(seq.indices(), vec![0, 1, 2, 3, 4]);

        let mut empty_seq = SequentialSampler::new(0);
        assert!(empty_seq.is_empty());
        assert!(empty_seq.indices().is_empty());

        let mut r1 = RandomSampler::new(16, 1337);
        let mut r2 = RandomSampler::new(16, 1337);
        let epoch0_a = r1.indices();
        let epoch0_b = r2.indices();
        assert_eq!(epoch0_a, epoch0_b);
        assert_eq!(epoch0_a.len(), 16);

        // Verify valid permutation of 0..16.
        let mut sorted = epoch0_a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());

        // Subsequent epoch differs yet remains deterministic across identical samplers.
        let epoch1_a = r1.indices();
        let epoch1_b = r2.indices();
        assert_eq!(epoch1_a, epoch1_b);
        assert_ne!(epoch0_a, epoch1_a);

        // Resetting seed reproduces epoch 0 identically.
        r1.set_seed(1337);
        assert_eq!(r1.indices(), epoch0_a);

        // Degenerate sizes 0 and 1.
        let mut r0 = RandomSampler::new(0, 7);
        assert!(r0.is_empty());
        assert!(r0.indices().is_empty());
        let mut r_one = RandomSampler::new(1, 7);
        assert_eq!(r_one.indices(), vec![0]);
    }

    #[test]
    fn batch_sampler_parity() -> FireResult<()> {
        assert!(matches!(
            BatchSampler::new(SequentialSampler::new(10), 0, false),
            Err(FireError::InvalidArgument(_))
        ));

        let mut bs_keep = BatchSampler::new(SequentialSampler::new(10), 3, false)?;
        assert_eq!(bs_keep.num_batches(), 4);
        assert!(!bs_keep.is_empty());
        assert_eq!(
            bs_keep.batches(),
            vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8], vec![9]]
        );

        let mut bs_drop = BatchSampler::new(SequentialSampler::new(10), 3, true)?;
        assert_eq!(bs_drop.num_batches(), 3);
        assert_eq!(
            bs_drop.batches(),
            vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]]
        );

        let mut bs_empty = BatchSampler::new(SequentialSampler::new(2), 3, true)?;
        assert_eq!(bs_empty.num_batches(), 0);
        assert!(bs_empty.is_empty());
        assert!(bs_empty.batches().is_empty());
        Ok(())
    }

    fn make_sample_dataset(n: usize) -> FireResult<Arc<TensorDataset>> {
        let feat_data: Vec<f32> = (0..(n * 3)).map(|v| v as f32).collect();
        let label_data: Vec<i32> = (0..n).map(|v| v as i32).collect();
        let x = Tensor::from_f32(&feat_data, &[n, 3], Device::Cpu)?;
        let y = Tensor::from_i32(&label_data, &[n], Device::Cpu)?;
        Ok(Arc::new(TensorDataset::new(vec![x, y])?))
    }

    type BatchRecord = (Vec<usize>, Vec<f32>, Vec<i32>);

    fn collect_loader_epoch(
        loader: &mut DataLoader<TensorDataset>,
    ) -> FireResult<Vec<BatchRecord>> {
        let mut out = Vec::new();
        for batch in loader.iter_epoch() {
            let tensors = batch?;
            assert_eq!(tensors.len(), 2);
            out.push((
                tensors[0].dims().to_vec(),
                tensors[0].to_f32_vec()?,
                tensors[1].to_i32_vec()?,
            ));
        }
        Ok(out)
    }

    #[test]
    fn dataloader_sync_and_multiworker_deterministic_ordering() -> FireResult<()> {
        let ds = make_sample_dataset(23)?;

        // Invalid config validation.
        assert!(matches!(
            DataLoader::new(
                Arc::clone(&ds),
                DataLoaderConfig {
                    batch_size: 0,
                    ..DataLoaderConfig::default()
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            DataLoader::new(
                Arc::clone(&ds),
                DataLoaderConfig {
                    prefetch_factor: 0,
                    ..DataLoaderConfig::default()
                }
            ),
            Err(FireError::InvalidArgument(_))
        ));

        let base_cfg = DataLoaderConfig {
            batch_size: 4,
            shuffle: true,
            drop_last: false,
            num_workers: 0,
            prefetch_factor: 2,
            seed: 4242,
            device: Device::Cpu,
        };
        let mut sync_loader = DataLoader::new(Arc::clone(&ds), base_cfg.clone())?;
        let mut w1_loader = DataLoader::new(
            Arc::clone(&ds),
            DataLoaderConfig {
                num_workers: 1,
                prefetch_factor: 1,
                ..base_cfg.clone()
            },
        )?;
        let mut w4_loader = DataLoader::new(
            Arc::clone(&ds),
            DataLoaderConfig {
                num_workers: 4,
                prefetch_factor: 2,
                ..base_cfg
            },
        )?;

        assert_eq!(sync_loader.len(), 6);
        assert_eq!(w1_loader.len(), 6);
        assert_eq!(w4_loader.len(), 6);

        // Two consecutive shuffled epochs must match bit-for-bit across 0, 1, and 4 workers.
        let sync_ep0 = collect_loader_epoch(&mut sync_loader)?;
        let w1_ep0 = collect_loader_epoch(&mut w1_loader)?;
        let w4_ep0 = collect_loader_epoch(&mut w4_loader)?;
        assert_eq!(sync_ep0, w1_ep0);
        assert_eq!(sync_ep0, w4_ep0);
        assert_eq!(sync_ep0.last().map(|b| b.0.clone()), Some(vec![3, 3]));

        let sync_ep1 = collect_loader_epoch(&mut sync_loader)?;
        let w1_ep1 = collect_loader_epoch(&mut w1_loader)?;
        let w4_ep1 = collect_loader_epoch(&mut w4_loader)?;
        assert_eq!(sync_ep1, w1_ep1);
        assert_eq!(sync_ep1, w4_ep1);
        assert_ne!(sync_ep0, sync_ep1);

        // Verify ExactSizeIterator and clean early drop with multiple active workers.
        let mut early_iter = w4_loader.iter_epoch();
        assert_eq!(early_iter.len(), 6);
        let first = early_iter.next();
        assert!(matches!(first, Some(Ok(_))));
        assert_eq!(early_iter.len(), 5);
        drop(early_iter);

        // Empty dataset works cleanly with multiple workers.
        let empty_x = Tensor::zeros(&[0, 3], DType::F32, Device::Cpu)?;
        let empty_ds = Arc::new(TensorDataset::new(vec![empty_x])?);
        let mut empty_loader = DataLoader::new(
            empty_ds,
            DataLoaderConfig {
                batch_size: 4,
                num_workers: 4,
                ..DataLoaderConfig::default()
            },
        )?;
        assert!(empty_loader.is_empty());
        assert!(empty_loader.iter_epoch().next().is_none());
        Ok(())
    }

    struct FailingDataset {
        len: usize,
        fail_index: usize,
    }

    impl Dataset for FailingDataset {
        type Item = Vec<Tensor>;

        fn len(&self) -> usize {
            self.len
        }

        fn get(&self, index: usize) -> FireResult<Vec<Tensor>> {
            if index == self.fail_index {
                return Err(FireError::InvalidArgument(format!(
                    "injected error at sample {index}"
                )));
            }
            Ok(vec![Tensor::from_i32(&[index as i32], &[1], Device::Cpu)?])
        }
    }

    #[test]
    fn dataloader_multiworker_propagates_errors_in_order() -> FireResult<()> {
        let ds = Arc::new(FailingDataset {
            len: 10,
            fail_index: 5,
        });
        let mut loader = DataLoader::new(
            ds,
            DataLoaderConfig {
                batch_size: 2,
                shuffle: false,
                drop_last: false,
                num_workers: 3,
                prefetch_factor: 2,
                seed: 0,
                device: Device::Cpu,
            },
        )?;
        let results: Vec<FireResult<Vec<Tensor>>> = loader.iter_epoch().collect();
        assert_eq!(results.len(), 5);
        assert!(results[0].is_ok());
        assert!(results[1].is_ok());
        assert!(matches!(results[2], Err(FireError::InvalidArgument(_))));
        assert!(results[3].is_ok());
        assert!(results[4].is_ok());
        Ok(())
    }

    #[test]
    fn token_batch_loader_causal_shift_and_epochs() -> FireResult<()> {
        assert!(matches!(
            TokenStreamDataset::from_tokens(vec![1, 2, 3], 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            TokenBatchLoader::from_tokens(vec![1, 2, 3], 0, 2, true, false, 0, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));

        // 15 tokens, seq_len=4 => (15 - 1) / 4 = 3 samples:
        // s0: x=[0,1,2,3], y=[1,2,3,4]
        // s1: x=[4,5,6,7], y=[5,6,7,8]
        // s2: x=[8,9,10,11], y=[9,10,11,12]
        let tokens: Vec<i32> = (0..15).collect();
        let stream_ds = TokenStreamDataset::from_tokens(tokens.clone(), 4)?;
        assert_eq!(stream_ds.len(), 3);
        assert_eq!(stream_ds.get(0)?, (vec![0, 1, 2, 3], vec![1, 2, 3, 4]));
        assert_eq!(stream_ds.get(2)?, (vec![8, 9, 10, 11], vec![9, 10, 11, 12]));
        assert!(matches!(stream_ds.get(3), Err(FireError::OutOfBounds(_))));

        let mut loader_drop =
            TokenBatchLoader::from_tokens(tokens.clone(), 2, 4, true, false, 0, Device::Cpu)?;
        assert_eq!(loader_drop.num_batches(), 1);
        let batches_drop = loader_drop.collect_all_batches()?;
        assert_eq!(batches_drop.len(), 1);
        assert_eq!(batches_drop[0].0.dims(), &[2, 4]);
        assert_eq!(batches_drop[0].0.dtype(), DType::I32);
        assert_eq!(
            batches_drop[0].0.to_i32_vec()?,
            vec![0, 1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            batches_drop[0].1.to_i32_vec()?,
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
        assert!(loader_drop.next_batch()?.is_none());

        let mut loader_keep =
            TokenBatchLoader::from_tokens(tokens.clone(), 2, 4, false, false, 0, Device::Cpu)?;
        assert_eq!(loader_keep.num_batches(), 2);
        let batches_keep = loader_keep.collect_all_batches()?;
        assert_eq!(batches_keep.len(), 2);
        assert_eq!(batches_keep[1].0.dims(), &[1, 4]);
        assert_eq!(batches_keep[1].0.to_i32_vec()?, vec![8, 9, 10, 11]);
        assert_eq!(batches_keep[1].1.to_i32_vec()?, vec![9, 10, 11, 12]);

        // Deterministic shuffled epochs via reset().
        let long_tokens: Vec<i32> = (0..41).collect();
        let mut shuf_a =
            TokenBatchLoader::from_tokens(long_tokens.clone(), 2, 4, true, true, 99, Device::Cpu)?;
        let mut shuf_b =
            TokenBatchLoader::from_tokens(long_tokens, 2, 4, true, true, 99, Device::Cpu)?;

        let ep0_a: Vec<Vec<i32>> = shuf_a
            .collect_all_batches()?
            .into_iter()
            .map(|(x, _)| x.to_i32_vec())
            .collect::<FireResult<_>>()?;
        let ep0_b: Vec<Vec<i32>> = shuf_b
            .collect_all_batches()?
            .into_iter()
            .map(|(x, _)| x.to_i32_vec())
            .collect::<FireResult<_>>()?;
        assert_eq!(ep0_a, ep0_b);

        shuf_a.reset();
        shuf_b.reset();
        let ep1_a: Vec<Vec<i32>> = shuf_a
            .collect_all_batches()?
            .into_iter()
            .map(|(x, _)| x.to_i32_vec())
            .collect::<FireResult<_>>()?;
        let ep1_b: Vec<Vec<i32>> = shuf_b
            .collect_all_batches()?
            .into_iter()
            .map(|(x, _)| x.to_i32_vec())
            .collect::<FireResult<_>>()?;
        assert_eq!(ep1_a, ep1_b);
        assert_ne!(ep0_a, ep1_a);

        // Short stream with fewer than seq_len + 1 tokens yields 0 batches cleanly.
        let mut short_loader =
            TokenBatchLoader::from_tokens(vec![1, 2, 3, 4], 1, 4, false, false, 0, Device::Cpu)?;
        assert_eq!(short_loader.num_batches(), 0);
        assert!(short_loader.is_empty());
        assert!(short_loader.next_batch()?.is_none());

        // Meta device dry-run preserves shapes and dtype with zero host materialization.
        let mut meta_loader =
            TokenBatchLoader::from_tokens(tokens, 2, 4, true, false, 0, Device::Meta)?;
        let (mx, my) = meta_loader
            .next_batch()?
            .ok_or_else(|| FireError::InvalidArgument("expected meta batch".into()))?;
        assert_eq!(mx.device(), Device::Meta);
        assert_eq!(my.device(), Device::Meta);
        assert_eq!(mx.dims(), &[2, 4]);
        assert_eq!(my.dims(), &[2, 4]);
        assert_eq!(mx.dtype(), DType::I32);
        Ok(())
    }

    #[test]
    fn token_batch_loader_bin_file_roundtrip_and_errors() -> FireResult<()> {
        let raw_tokens = [10i32, 20, 30, 40, 50, 60, 70, 80, 90];

        // U16Le round-trip.
        let u16_path = unique_temp_path("u16");
        let u16_bytes: Vec<u8> = raw_tokens
            .iter()
            .flat_map(|&t| (t as u16).to_le_bytes())
            .collect();
        fs::write(&u16_path, &u16_bytes).map_err(|e| FireError::IoError(e.to_string()))?;
        let mut u16_loader = TokenBatchLoader::from_bin_file(
            &u16_path,
            TokenFileFormat::U16Le,
            2,
            4,
            true,
            false,
            0,
            Device::Cpu,
        )?;
        let _ = fs::remove_file(&u16_path);
        let (x, y) = u16_loader
            .next_batch()?
            .ok_or_else(|| FireError::InvalidArgument("expected U16Le batch".into()))?;
        assert_eq!(x.dims(), &[2, 4]);
        assert_eq!(x.to_i32_vec()?, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(y.to_i32_vec()?, vec![20, 30, 40, 50, 60, 70, 80, 90]);

        // U32Le round-trip.
        let u32_path = unique_temp_path("u32");
        let u32_bytes: Vec<u8> = raw_tokens
            .iter()
            .flat_map(|&t| (t as u32).to_le_bytes())
            .collect();
        fs::write(&u32_path, &u32_bytes).map_err(|e| FireError::IoError(e.to_string()))?;
        let mut u32_loader = TokenBatchLoader::from_bin_file(
            &u32_path,
            TokenFileFormat::U32Le,
            2,
            4,
            true,
            false,
            0,
            Device::Cpu,
        )?;
        let _ = fs::remove_file(&u32_path);
        let (x, y) = u32_loader
            .next_batch()?
            .ok_or_else(|| FireError::InvalidArgument("expected U32Le batch".into()))?;
        assert_eq!(x.to_i32_vec()?, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(y.to_i32_vec()?, vec![20, 30, 40, 50, 60, 70, 80, 90]);

        // I32Le round-trip.
        let i32_path = unique_temp_path("i32");
        let i32_bytes: Vec<u8> = raw_tokens.iter().flat_map(|&t| t.to_le_bytes()).collect();
        fs::write(&i32_path, &i32_bytes).map_err(|e| FireError::IoError(e.to_string()))?;
        let mut i32_loader = TokenBatchLoader::from_bin_file(
            &i32_path,
            TokenFileFormat::I32Le,
            2,
            4,
            true,
            false,
            0,
            Device::Cpu,
        )?;
        let _ = fs::remove_file(&i32_path);
        let (x, y) = i32_loader
            .next_batch()?
            .ok_or_else(|| FireError::InvalidArgument("expected I32Le batch".into()))?;
        assert_eq!(x.to_i32_vec()?, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(y.to_i32_vec()?, vec![20, 30, 40, 50, 60, 70, 80, 90]);

        // Misaligned file length must be rejected.
        let bad_align_path = unique_temp_path("bad_align");
        fs::write(&bad_align_path, [1u8, 2, 3]).map_err(|e| FireError::IoError(e.to_string()))?;
        let bad_align =
            TokenStreamDataset::from_bin_file(&bad_align_path, TokenFileFormat::U16Le, 2);
        let _ = fs::remove_file(&bad_align_path);
        assert!(matches!(bad_align, Err(FireError::InvalidArgument(_))));

        // U32Le value exceeding i32::MAX must be rejected.
        let overflow_path = unique_temp_path("u32_overflow");
        fs::write(&overflow_path, u32::MAX.to_le_bytes())
            .map_err(|e| FireError::IoError(e.to_string()))?;
        let overflow_res =
            TokenStreamDataset::from_bin_file(&overflow_path, TokenFileFormat::U32Le, 2);
        let _ = fs::remove_file(&overflow_path);
        assert!(matches!(overflow_res, Err(FireError::InvalidArgument(_))));

        // Missing file must return IoError.
        let missing_path = unique_temp_path("does_not_exist");
        let _ = fs::remove_file(&missing_path);
        assert!(matches!(
            TokenStreamDataset::from_bin_file(&missing_path, TokenFileFormat::I32Le, 2),
            Err(FireError::IoError(_))
        ));
        Ok(())
    }
}
