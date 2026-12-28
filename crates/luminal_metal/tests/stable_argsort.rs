//! `sort` and top-k on the device.
#![cfg(target_os = "macos")]

mod support;
use luminal::prelude::*;
use luminal_metal::{MetalRuntime, harness_search_options};
use support::TestTransfers;

fn run(values: &[f32], shape: &[usize], build: impl Fn(GraphTensor) -> GraphTensor) -> Vec<f32> {
    let mut cx = Graph::new();
    let x = cx.tensor(shape.to_vec(), DType::F32);
    let out = build(x);
    let mut rt = MetalRuntime::load(&cx).unwrap();
    rt.search(
        &Default::default(),
        &Default::default(),
        &[(x.id, values.to_vec().into())].into_iter().collect(),
        &harness_search_options(),
    )
    .unwrap();
    let mut arena = support::allocate_arena(&rt).unwrap();
    rt.upload(&mut arena, x.id, values.to_vec()).unwrap();
    rt.execute(arena.buffer()).unwrap();
    rt.read_f32(&arena, out.id).unwrap()
}

#[test]
fn sort_orders_every_row() {
    let values = [3.0, -1.0, 2.0, 0.5, 6.0, -5.0];
    assert_eq!(
        run(&values, &[2, 3], |x| x.sort(1, false)),
        [-1.0, 2.0, 3.0, -5.0, 0.5, 6.0]
    );
}

#[test]
fn topk_keeps_ties_in_order() {
    let values = [1.0, 7.0, 7.0, -2.0, 3.0];
    assert_eq!(
        run(&values, &[5], |x| x.topk_indexes(3, 0).cast(DType::F32)),
        [1.0, 2.0, 4.0]
    );
}

#[test]
fn integer_running_sums_wrap() {
    let sums = run(&[1.0, 2.0, 3.0, -4.0], &[4], |x| {
        x.trunc_cast(DType::Int)
            .wrapping_cumsum(vec![0])
            .cast(DType::F32)
    });
    assert_eq!(sums, [1.0, 3.0, 6.0, 2.0]);
    // MAX, -2, MAX - 2, -4
    let negative = run(&[0.0; 4], &[4], |x| {
        let zero = x.graph().constant_i32(0).expand_rhs(x.dims());
        let max = x.graph().constant_i32(i32::MAX).expand_rhs(x.dims());
        let is_zero = x.lt(x.graph().constant_f32(1.0).expand_rhs(x.dims()));
        let sums = is_zero.select(max, zero).wrapping_cumsum(vec![0]);
        sums.lt(zero).cast(DType::F32)
    });
    assert_eq!(negative, [0.0, 1.0, 0.0, 1.0]);
}
