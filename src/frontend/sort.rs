//! Sorting, as a radix sort. Every step is an op that each backend executes:
//! the elements' digits come from arithmetic.
use crate::prelude::*;

/// Bits sorted per round, and the buckets they select. More buckets take fewer
/// rounds, but the table that counts them grows.
const DIGIT_BITS: usize = 2;
const BUCKETS: usize = 1 << DIGIT_BITS;

impl GraphTensor {
    /// The indexes that sort this tensor along an axis. See
    /// [`Self::stable_argsort`].
    pub fn argsort(self, axis: usize, descending: bool) -> GraphTensor {
        self.stable_argsort(axis, descending)
    }

    /// The indexes that sort this tensor along an axis. Equal values keep their
    /// original order in both directions, and NaN orders above every number.
    ///
    /// Each round moves the indexes into buckets by the next digit of their
    /// elements, lowest digit first, and keeps their order within a bucket.
    pub fn stable_argsort(self, axis: usize, descending: bool) -> GraphTensor {
        let dims = self.dims();
        assert!(
            axis < dims.len(),
            "argsort axis {axis} out of range for rank {}",
            dims.len()
        );
        // One line per row.
        let last = dims.len() - 1;
        let lines = self.transpose(axis, last);
        let line_dims = lines.dims();
        let length = dims[axis];
        let rows = line_dims[..last]
            .iter()
            .fold(IntExpr::from(1), |acc, d| acc * *d)
            .simplify();
        let words = lines
            .flatten()
            .unflatten_to(&[rows, length])
            .radix_words(descending);

        let g = self.graph();
        let shape = [rows, length];
        let row = g.iota(shape, |c| c[0]);
        // A running count over a whole line would be sequential, so count
        // within blocks, then over the totals of the blocks.
        let block = length
            .to_usize()
            .map_or(1024, |n| 2 * (n * BUCKETS).isqrt().next_power_of_two());
        let blocks = ((length + (block - 1)) / block).simplify();
        let block_of = g.iota(shape, |c| c[1] / block);
        let place_in_block = g.iota(shape, |c| c[1] % block);
        let one = g.constant_i32(1).expand_rhs(shape);
        let unmarked = g
            .constant_i32(0)
            .expand_rhs([rows, BUCKETS.into(), blocks, block.into()]);

        let mut order = g.iota(shape, |c| c[1]);
        for (mut word, bits) in words {
            word = word.gather(&[row, order]);
            for _ in 0..bits.div_ceil(DIGIT_BITS) {
                let (digit, rest) = word.split_digit();
                let count = unmarked
                    .scatter(&[row, digit, block_of, place_in_block], one)
                    .wrapping_cumsum(vec![3]);
                // Every element of a lower bucket or an earlier block comes
                // first. The -1 turns the count through an element into its
                // place.
                let earlier = count
                    .slice_along(block - 1..block, 3)
                    .squeeze(3)
                    .merge_dims(1, 2)
                    .slice_along(..blocks * BUCKETS - 1, 1)
                    .pad_with(vec![(0, 0), (1, 0)], g.constant_i32(-1))
                    .wrapping_cumsum(vec![1])
                    .split_dims(1, blocks);
                let place = earlier
                    .gather(&[row, digit, block_of])
                    .wrapping_add(count.gather(&[row, digit, block_of, place_in_block]));
                // Every slot is overwritten, so the initial values don't matter.
                order = order.scatter(&[row, place], order);
                word = rest.scatter(&[row, place], rest);
            }
        }
        order
            .flatten()
            .unflatten_to(&line_dims)
            .transpose(axis, last)
    }

    /// Sort the tensor along an axis
    pub fn sort(self, axis: usize, descending: bool) -> GraphTensor {
        self.gather_elements(self.stable_argsort(axis, descending), axis)
    }

    /// Sort and retrieve top-k **indexes**
    pub fn topk_indexes(self, k: usize, axis: usize) -> GraphTensor {
        self.stable_argsort(axis, true).slice_along(..k, axis)
    }

    /// Sort and retrieve top-k **values** (largest first)
    pub fn topk_values(self, k: usize, axis: usize) -> GraphTensor {
        let top_k_idx = self.topk_indexes(k, axis);
        self.gather_elements(top_k_idx, axis)
    }

    /// The lowest digit of nonnegative whole numbers, as Int, and the rest.
    fn split_digit(self) -> (GraphTensor, GraphTensor) {
        let g = self.graph();
        if self.dtype == DType::Int {
            let base = g.constant_i32(BUCKETS).expand_rhs(self.dims());
            return (self.trunc_rem(base), self.trunc_div(base));
        }
        let splat = |value| self.float_splat(value);
        let rest = (self * splat(1.0 / BUCKETS as f64)).floor();
        let digit = self - rest * splat(BUCKETS as f64);
        // Count the smaller digits, so that no integer passes through a float.
        let digit = (0..BUCKETS - 1)
            .map(|smaller| splat(smaller as f64).lt(digit).cast(DType::Int))
            .reduce(GraphTensor::wrapping_add)
            .unwrap();
        (digit, rest)
    }

    /// Nonnegative whole words that order as the elements do, and the bits each
    /// one uses. The last word is the most significant.
    fn radix_words(self, descending: bool) -> Vec<(GraphTensor, usize)> {
        use DType::*;
        match self.dtype {
            Bool | I4 | U4 | I8 | U8 => self.cast(Int).integer_words(&[9], descending),
            I16 | U16 => self.cast(Int).integer_words(&[17], descending),
            Int => self.integer_words(&[17, 17], descending),
            I64 => self.integer_words(&[31, 31, 4], descending),
            U64 => {
                // The signed number with the top bit inverted orders the same.
                let lowest = self.graph().constant_i64(i64::MIN);
                self.cast(I64)
                    .wrapping_add(lowest.expand_rhs(self.dims()))
                    .integer_words(&[31, 31, 4], descending)
            }
            F64 => self.float_words(descending),
            _ => self.cast(F32).float_words(descending),
        }
    }

    /// Division truncates, so the parts of a negative number are negative. They
    /// order as the number does, and a word of `bits` holds a part plus
    /// `2^(bits - 1)`.
    fn integer_words(self, widths: &[usize], descending: bool) -> Vec<(GraphTensor, usize)> {
        let g = self.graph();
        let mut splat = |value: i64, dtype: DType| {
            let scalar = match dtype {
                DType::Int => g.constant_i32(value),
                _ => g.constant_i64(value).cast(dtype),
            };
            scalar.expand_rhs(self.dims())
        };
        let mut rest = self;
        let mut words = vec![];
        for (i, &bits) in widths.iter().enumerate() {
            let half = 1i64 << (bits - 1);
            let part = if i + 1 < widths.len() {
                let base = splat(half, self.dtype);
                let part = rest.trunc_rem(base);
                rest = rest.trunc_div(base);
                part
            } else {
                rest
            };
            let part = part.cast(DType::Int);
            let word = if descending {
                splat(half - 1, DType::Int).wrapping_add(part.wrapping_mul(splat(-1, DType::Int)))
            } else {
                part.wrapping_add(splat(half, DType::Int))
            };
            words.push((word, bits));
        }
        words
    }

    /// The significand below the exponent, both from exact scaling by powers of
    /// two.
    fn float_words(self, descending: bool) -> Vec<(GraphTensor, usize)> {
        let (digits, max_exponent) = match self.dtype {
            DType::F64 => (53, 1024),
            _ => (24, 128),
        };
        let splat = |value| self.float_splat(value);
        let (zero, one, two) = (splat(0.0), splat(1.0), splat(2.0));
        let (below, above) = (self.lt(zero), zero.lt(self));
        let mut size = below.select(self * splat(-1.0), self);

        // Bring the size into 1..2. `shrink` counts how far below the largest
        // exponent it was: its high part is the number of these two steps, for
        // sizes below 1 and for subnormal ones.
        let mut shrink = zero;
        for exponent in [max_exponent - 2, digits] {
            let small = size.lt(one);
            size = small.select(size * splat(2f64.powi(exponent)), size);
            shrink += small.cast(self.dtype);
        }
        let mut step = max_exponent / 2;
        while step > 0 {
            let scaled = size * splat(2f64.powi(-step));
            let small = scaled.lt(one);
            size = small.select(size, scaled);
            shrink += shrink;
            shrink += small.cast(self.dtype);
            step /= 2;
        }
        // Infinity stays infinite, and gets the one value that no finite number
        // has.
        let unit = 2f64.powi(digits - 1);
        let short = size.lt(two).select((two - size) * splat(unit), zero);

        // Both parts shrink as the size grows, so they order negative numbers.
        // Zero and NaN are neither negative nor positive.
        let (negative, positive) = if descending {
            (above, below)
        } else {
            (below, above)
        };
        let range = (4 * max_exponent) as f64;
        let nan = splat(if descending { 0.0 } else { 2.0 * range - 1.0 });
        let other = self.is_nan().select(nan, splat(range));
        let low = negative.select(
            short,
            positive.select(splat(2.0 * unit - 1.0) - short, zero),
        );
        let high = negative.select(
            shrink + one,
            positive.select(splat(2.0 * range - 2.0) - shrink, other),
        );
        vec![(low, digits as usize), (high, range.log2() as usize + 1)]
    }
}
