//! Guards the public index-output contract: argmax/argmin/min_dim/max_dim write `i64` elements.

use fire_backend::{
    igpu_is_available, run_argmax, run_argmin, run_max_dim, run_min_dim, StorageBuffer, TensorView,
};
use fire_types::{DType, Device, FireResult, Shape, Strides};

fn check_device(dev: Device) -> FireResult<()> {
    // Rows: [3, 9, 1], [7, 2, 7]; argmax = [1, 0], argmin = [2, 1].
    let vals = [3.0f32, 9.0, 1.0, 7.0, 2.0, 7.0];
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = StorageBuffer::from_bytes(dev, &bytes)?;
    let shape = Shape::new(&[2, 3]);
    let strides = Strides::contiguous(&shape);
    let x = TensorView {
        buf: &buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };

    let (_, amax) = run_argmax(x, 1, false)?;
    assert_eq!(amax.copy_to_host_i64()?, vec![1, 0], "argmax on {dev}");
    let (_, amin) = run_argmin(x, 1, false)?;
    assert_eq!(amin.copy_to_host_i64()?, vec![2, 1], "argmin on {dev}");
    let (_, _, imax) = run_max_dim(x, 1, false)?;
    assert_eq!(imax.copy_to_host_i64()?, vec![1, 0], "max_dim on {dev}");
    let (_, _, imin) = run_min_dim(x, 1, false)?;
    assert_eq!(imin.copy_to_host_i64()?, vec![2, 1], "min_dim on {dev}");

    let i16_vals = [3i16, 9, 1, 7, 2, 7];
    let i16_bytes: Vec<u8> = i16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let i16_buf = StorageBuffer::from_bytes(dev, &i16_bytes)?;
    let x16 = TensorView {
        buf: &i16_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::I16,
    };
    let (_, amax16) = run_argmax(x16, 1, false)?;
    assert_eq!(
        amax16.copy_to_host_i64()?,
        vec![1, 0],
        "i16 argmax on {dev}"
    );
    let (_, amin16) = run_argmin(x16, 1, false)?;
    assert_eq!(
        amin16.copy_to_host_i64()?,
        vec![2, 1],
        "i16 argmin on {dev}"
    );
    let (_, _, imax16) = run_max_dim(x16, 1, false)?;
    assert_eq!(
        imax16.copy_to_host_i64()?,
        vec![1, 0],
        "i16 max_dim on {dev}"
    );
    let (_, _, imin16) = run_min_dim(x16, 1, false)?;
    assert_eq!(
        imin16.copy_to_host_i64()?,
        vec![2, 1],
        "i16 min_dim on {dev}"
    );
    Ok(())
}

#[test]
fn index_outputs_are_i64() -> FireResult<()> {
    check_device(Device::Cpu)?;
    if igpu_is_available() {
        check_device(Device::Igpu)?;
    }

    let shape = Shape::new(&[2, 3]);
    let strides = Strides::contiguous(&shape);
    let mbuf = StorageBuffer::alloc_zeroed(Device::Meta, 6 * DType::F32.byte_size())?;
    let mx = TensorView {
        buf: &mbuf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    let (s_amx, b_amx) = run_argmax(mx, 1, false)?;
    assert_eq!(
        (s_amx.dims(), b_amx.byte_len()),
        (&[2][..], 2 * DType::I64.byte_size())
    );
    let (s_amn, b_amn) = run_argmin(mx, 1, false)?;
    assert_eq!(
        (s_amn.dims(), b_amn.byte_len()),
        (&[2][..], 2 * DType::I64.byte_size())
    );
    let (_, _, b_mx) = run_max_dim(mx, 1, false)?;
    assert_eq!(b_mx.byte_len(), 2 * DType::I64.byte_size());
    let (_, _, b_mn) = run_min_dim(mx, 1, false)?;
    assert_eq!(b_mn.byte_len(), 2 * DType::I64.byte_size());
    Ok(())
}
