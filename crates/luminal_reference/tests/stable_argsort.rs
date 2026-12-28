//! `stable_argsort` and `sort` on the reference runtime.
use luminal::prelude::*;
use luminal_reference::{TypedBuffer, harness::run_reference};

fn argsort(
    values: impl Into<TypedBuffer>,
    dtype: DType,
    shape: &[usize],
    axis: usize,
    descending: bool,
) -> Vec<i32> {
    let mut cx = Graph::new();
    let x = cx.tensor(shape.to_vec(), dtype);
    let out = x.stable_argsort(axis, descending);
    let rt = run_reference(&cx, &[(x.id, values.into())]);
    rt.get_i32(out.id).unwrap().to_vec()
}

#[test]
fn ties_keep_their_order_in_both_directions() {
    let values = vec![2.0f32, 1.0, 2.0, 0.0, -0.0, 1.0];
    assert_eq!(
        argsort(values.clone(), DType::F32, &[6], 0, false),
        [3, 4, 1, 5, 0, 2]
    );
    assert_eq!(
        argsort(values, DType::F32, &[6], 0, true),
        [0, 2, 1, 5, 3, 4]
    );
}

#[test]
fn nan_orders_above_infinity() {
    let values = vec![f32::NAN, f32::INFINITY, 1.0, -f32::NAN, f32::NEG_INFINITY];
    assert_eq!(
        argsort(values.clone(), DType::F32, &[5], 0, false),
        [4, 2, 1, 0, 3]
    );
    assert_eq!(argsort(values, DType::F32, &[5], 0, true), [0, 3, 1, 2, 4]);
}

#[test]
fn sorts_along_an_outer_axis() {
    let values = vec![3.0f32, 1.0, 1.0, 2.0, 2.0, 3.0];
    assert_eq!(
        argsort(values, DType::F32, &[3, 2], 0, false),
        [1, 0, 2, 1, 0, 2]
    );
}

#[test]
fn integers_compare_exactly() {
    let big = 1i64 << 53;
    assert_eq!(
        argsort(
            vec![big + 1, big, i64::MIN, i64::MAX],
            DType::I64,
            &[4],
            0,
            false
        ),
        [2, 1, 0, 3]
    );
}

#[test]
fn unsigned_integers_order_above_the_signed_range() {
    let mut cx = Graph::new();
    let x = cx.tensor(vec![4], DType::I64);
    let out = x.cast(DType::U64).stable_argsort(0, false);
    let rt = run_reference(&cx, &[(x.id, vec![-1i64, 5, i64::MIN, 0].into())]);
    assert_eq!(rt.get_i32(out.id).unwrap().to_vec(), [3, 1, 2, 0]);
}

#[test]
fn sort_orders_every_row() {
    let mut cx = Graph::new();
    let x = cx.tensor(vec![2, 3], DType::F32);
    let out = x.sort(1, false);
    let values = vec![3.0f32, 1.0, 2.0, 4.0, 6.0, 5.0];
    let rt = run_reference(&cx, &[(x.id, values.into())]);
    assert_eq!(
        rt.get_f32(out.id).unwrap().to_vec(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}
