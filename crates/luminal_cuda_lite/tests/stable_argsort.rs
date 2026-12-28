//! `stable_argsort` on the device, against a stable sort on the host.
#![cfg(feature = "device")]
mod support;
use luminal::{dtype::PlanDtype, prelude::*, shape::SymbolBounds};
use luminal_cuda_lite::{CudaRuntime, HostBuffer, harness_search_options};
use rand::{Rng, SeedableRng, rngs::StdRng};
use support::TestTransfers;

/// The stable order of `values` along `axis`: NaN above every number, equal
/// values by position.
fn expected<T: PartialOrd + Copy>(
    values: &[T],
    shape: &[usize],
    axis: usize,
    descending: bool,
) -> Vec<i32> {
    let is_nan = |v: T| v.partial_cmp(&v).is_none();
    let above = |x: T, y: T| x > y || (is_nan(x) && !is_nan(y));
    let inner: usize = shape[axis + 1..].iter().product();
    let extent = shape[axis];
    let mut out = vec![0; values.len()];
    for first in (0..values.len()).filter(|i| (i / inner).is_multiple_of(extent)) {
        let at = |position: usize| values[first + position * inner];
        let mut order: Vec<usize> = (0..extent).collect();
        order.sort_by(|&a, &b| {
            let (x, y) = if descending { (b, a) } else { (a, b) };
            above(at(x), at(y))
                .cmp(&above(at(y), at(x)))
                .then(a.cmp(&b))
        });
        for (rank, position) in order.into_iter().enumerate() {
            out[first + rank * inner] = position as i32;
        }
    }
    out
}

/// Argsort `values` on the device, after `prepare`.
fn argsort_of(
    values: impl Into<HostBuffer>,
    dtype: DType,
    shape: &[usize],
    axis: usize,
    descending: bool,
    prepare: impl Fn(GraphTensor) -> GraphTensor,
) -> Vec<i32> {
    let mut cx = Graph::new();
    let x = cx.tensor(shape.to_vec(), dtype);
    let out = prepare(x).stable_argsort(axis, descending);
    let mut rt = CudaRuntime::load(&cx).unwrap();
    rt.search(
        &Default::default(),
        &Default::default(),
        &Default::default(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    let mut staging = rt.allocate_staging().unwrap();
    rt.upload(&mut arena, x.id, values).unwrap();
    rt.execute(arena.arena(), &mut staging).unwrap();
    rt.read_i32(&arena, out.id).unwrap()
}

/// Few distinct values, so that every line has ties, and some NaN and -0.0.
fn tied_floats(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| match rng.random_range(0..20) {
            0 => f32::NAN,
            1 => -0.0,
            2 => f32::INFINITY,
            v => (v as f32 - 10.0) * rng.random_range(0..(n / 8).max(2)) as f32,
        })
        .collect()
}

fn check(shape: &[usize], axis: usize, descending: bool) {
    let values = tied_floats(shape.iter().product(), 7);
    let got = argsort_of(values.clone(), DType::F32, shape, axis, descending, |x| x);
    // Not `assert_eq!`: a failure would print every element.
    assert!(
        got == expected(&values, shape, axis, descending),
        "{shape:?} axis {axis} descending {descending}"
    );
}

#[test]
fn short_lengths() {
    for n in [1, 2, 3, 5, 1025, 2047, 2048, 2049, 4095, 4096, 4097] {
        check(&[n], 0, n % 2 == 0);
    }
}

#[test]
fn long_lengths() {
    for (n, descending) in [
        (6145, false),
        (10_000, true),
        (65537, false),
        (300_000, true),
    ] {
        check(&[n], 0, descending);
    }
}

#[test]
fn every_axis_of_a_batch() {
    check(&[3, 5, 7], 0, false);
    check(&[3, 5, 7], 1, true);
    check(&[3, 5, 7], 2, false);
    check(&[3, 1500, 2], 1, true);
    check(&[3, 5000, 2], 1, false);
    check(&[700, 9], 1, false);
}

#[test]
fn integers_compare_exactly() {
    let mut rng = StdRng::seed_from_u64(3);
    let shape = [2, 1500];
    let wide: Vec<i64> = (0..3000)
        .map(|_| (1i64 << 53) + rng.random_range(0..500))
        .collect();
    assert!(
        argsort_of(wide.clone(), DType::I64, &shape, 1, true, |x| x)
            == expected(&wide, &shape, 1, true)
    );
    let ints: Vec<i32> = (0..3000)
        .map(|i| {
            if i % 7 == 0 {
                i32::MIN
            } else {
                rng.random_range(-200..200)
            }
        })
        .collect();
    assert!(
        argsort_of(ints.clone(), DType::Int, &shape, 1, false, |x| x)
            == expected(&ints, &shape, 1, false)
    );
}

#[test]
fn other_float_widths() {
    let shape = [1500];
    let values = tied_floats(1500, 11);
    let doubles: Vec<f64> = values.iter().map(|&v| f64::from(v) + 1e-12).collect();
    let bytes = doubles.iter().flat_map(|v| v.to_ne_bytes()).collect();
    assert!(
        argsort_of(
            HostBuffer::new(PlanDtype::F64, bytes).unwrap(),
            DType::F64,
            &shape,
            0,
            false,
            |x| x
        ) == expected(&doubles, &shape, 0, false)
    );
    let halves: Vec<_> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
    assert!(
        argsort_of(values, DType::F32, &shape, 0, true, |x| x.cast(DType::F16))
            == expected(&halves, &shape, 0, true)
    );
}

#[test]
fn every_other_type() {
    let shape = [1500];
    let values: Vec<i32> = (0..1500).map(|i| i * 7919 % 256 - 128).collect();
    let small = values.iter().map(|&v| v + 128).collect::<Vec<_>>();
    let bools: Vec<i32> = small.iter().map(|&v| (v != 0).into()).collect();
    for (dtype, source, order) in [
        (DType::Bf16, &values, &values),
        (DType::I8, &values, &values),
        (DType::I16, &values, &values),
        (DType::U8, &small, &small),
        (DType::Bool, &small, &bools),
    ] {
        assert!(
            argsort_of(source.clone(), DType::Int, &shape, 0, false, |x| x
                .cast(dtype))
                == expected(order, &shape, 0, false),
            "{dtype:?}"
        );
    }

    let wide: Vec<i64> = values.iter().map(|&v| i64::from(v) << 55).collect();
    let unsigned: Vec<u64> = wide.iter().map(|&v| v as u64).collect();
    for descending in [false, true] {
        assert!(
            argsort_of(wide.clone(), DType::I64, &shape, 0, descending, |x| x
                .cast(DType::U64))
                == expected(&unsigned, &shape, 0, descending)
        );
    }
}

#[test]
fn extreme_floats() {
    let values: Vec<f32> = [
        f32::MAX,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x7f_ffff),
        1.0,
        1.0 + f32::EPSILON,
        1.0 - f32::EPSILON / 2.0,
        0.0,
        -0.0,
        f32::NAN,
    ]
    .into_iter()
    .flat_map(|v| [v, -v, v])
    .collect();
    let doubles: Vec<f64> = [
        f64::MAX,
        f64::INFINITY,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        1.0,
        1.0 + f64::EPSILON,
        0.0,
        f64::NAN,
    ]
    .into_iter()
    .flat_map(|v| [v, -v, v])
    .collect();
    for descending in [false, true] {
        let shape = [values.len()];
        assert_eq!(
            argsort_of(values.clone(), DType::F32, &shape, 0, descending, |x| x),
            expected(&values, &shape, 0, descending)
        );
        let shape = [doubles.len()];
        let bytes = doubles.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let input = HostBuffer::new(PlanDtype::F64, bytes).unwrap();
        assert_eq!(
            argsort_of(input, DType::F64, &shape, 0, descending, |x| x),
            expected(&doubles, &shape, 0, descending)
        );
    }
}

#[test]
fn a_permuted_operand() {
    let (rows, columns) = (6, 1100);
    let values = tied_floats(rows * columns, 5);
    let permuted: Vec<f32> = (0..columns * rows)
        .map(|i| values[i % rows * columns + i / rows])
        .collect();
    assert!(
        argsort_of(values, DType::F32, &[rows, columns], 0, false, |x| x
            .permute(vec![1, 0]))
            == expected(&permuted, &[columns, rows], 0, false)
    );
}

#[test]
fn a_symbolic_extent_sorts_its_live_length() {
    let mut cx = Graph::new();
    let x = cx.tensor(vec!['b', 'n'], DType::F32);
    let out = x.stable_argsort(1, false);
    let mut rt = CudaRuntime::load(&cx).unwrap();
    rt.search(
        &SymbolBounds::from_ranges([('b'.into(), (1, 4)), ('n'.into(), (1, 20_000))]).unwrap(),
        &[('b'.into(), 2), ('n'.into(), 9)].into_iter().collect(),
        &Default::default(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    let mut staging = rt.allocate_staging().unwrap();
    for (batch, n) in [(2, 9), (4, 20_000), (1, 1), (3, 2049), (2, 4096), (3, 9000)] {
        rt.set_dim('b', batch);
        rt.set_dim('n', n);
        let values = tied_floats(batch * n, n as u64);
        rt.upload(&mut arena, x.id, values.clone()).unwrap();
        rt.execute(arena.arena(), &mut staging).unwrap();
        assert!(
            rt.read_i32(&arena, out.id).unwrap() == expected(&values, &[batch, n], 1, false),
            "{batch} x {n}"
        );
    }
}
