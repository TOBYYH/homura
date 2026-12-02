//! Strided iteration over several tensors of the same shape.

use std::ops::Range;

use crate::Strides;
use crate::tensor::Layout;

/// The strides to walk `l` with: its own, or zeros if it has no elements. An empty layout touches
/// no memory, so its strides may be arbitrary (see `as_strided`); kernels that walk only part of
/// its shape, such as the kept dimensions of a reduction, mustn't do offset arithmetic with them.
pub(crate) fn walk_strides(l: &Layout) -> Strides {
    if l.num_elements() == 0 {
        Strides::new(&vec![0; l.strides.len()])
    } else {
        l.strides.clone()
    }
}

/// A precomputed loop nest over a shape, tracking one element offset per operand.
///
/// Size-1 dimensions are dropped and neighbouring dimensions that are contiguous with each other
/// in every operand are merged, so contiguous tensors run as a single flat loop.
pub(crate) struct Plan<const N: usize> {
    /// `(size, stride per operand)` from the outermost to the innermost dimension.
    dims: Vec<(usize, [usize; N])>,
    empty: bool,
}

impl<const N: usize> Plan<N> {
    pub fn new(shape: &[usize], strides: [&[usize]; N]) -> Self {
        for s in &strides {
            debug_assert_eq!(s.len(), shape.len());
        }
        // Empty layouts touch no memory, so their strides may be arbitrary: don't look at them.
        if shape.contains(&0) {
            return Plan {
                dims: vec![],
                empty: true,
            };
        }
        let mut dims: Vec<(usize, [usize; N])> = Vec::with_capacity(shape.len());
        for (i, &size) in shape.iter().enumerate() {
            if size == 1 {
                continue;
            }
            let st: [usize; N] = std::array::from_fn(|k| strides[k][i]);
            if let Some(outer) = dims.last_mut()
                && (0..N).all(|k| st[k].checked_mul(size) == Some(outer.1[k]))
            {
                outer.0 *= size;
                outer.1 = st;
                continue;
            }
            dims.push((size, st));
        }
        Plan { dims, empty: false }
    }

    /// Calls `f` with the offsets of every element, in row-major order, starting from `base`.
    #[inline]
    pub fn for_each(&self, base: [usize; N], mut f: impl FnMut([usize; N])) {
        if self.empty {
            return;
        }
        if self.dims.is_empty() {
            f(base);
        } else {
            recurse(&self.dims, base, &mut f);
        }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        if self.empty {
            0
        } else {
            self.dims.iter().map(|d| d.0).product()
        }
    }

    /// Like [`for_each`](Plan::for_each), for the elements whose row-major positions are in
    /// `range` (inside `0..self.len()`), in row-major order.
    pub fn for_range(&self, base: [usize; N], range: Range<usize>, mut f: impl FnMut([usize; N])) {
        debug_assert!(range.end <= self.len());
        if range.is_empty() {
            return;
        }
        let Some((&(inner, step), outer)) = self.dims.split_last() else {
            // No dimensions: the one element.
            f(base);
            return;
        };
        // The coordinates of the first element, and the offsets of the start of its row.
        let mut idx = vec![0; outer.len()];
        let mut rest = range.start / inner;
        let mut j = range.start % inner;
        let mut row = base;
        for (d, &(size, strides)) in outer.iter().enumerate().rev() {
            idx[d] = rest % size;
            rest /= size;
            for k in 0..N {
                row[k] += idx[d] * strides[k];
            }
        }
        let mut left = range.len();
        loop {
            let end = inner.min(j + left);
            let mut off = row;
            for k in 0..N {
                off[k] += j * step[k];
            }
            for _ in j..end {
                f(off);
                for k in 0..N {
                    off[k] += step[k];
                }
            }
            left -= end - j;
            if left == 0 {
                return;
            }
            j = 0;
            // The next row.
            let mut d = outer.len();
            loop {
                d -= 1;
                let (size, strides) = outer[d];
                idx[d] += 1;
                for k in 0..N {
                    row[k] += strides[k];
                }
                if idx[d] < size {
                    break;
                }
                idx[d] = 0;
                for k in 0..N {
                    row[k] -= size * strides[k];
                }
            }
        }
    }
}

#[inline]
fn recurse<const N: usize>(
    dims: &[(usize, [usize; N])],
    base: [usize; N],
    f: &mut impl FnMut([usize; N]),
) {
    let (size, strides) = dims[0];
    let mut off = base;
    if dims.len() == 1 {
        for _ in 0..size {
            f(off);
            for k in 0..N {
                off[k] += strides[k];
            }
        }
    } else {
        for _ in 0..size {
            recurse(&dims[1..], off, f);
            for k in 0..N {
                off[k] += strides[k];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect<const N: usize>(shape: &[usize], strides: [&[usize]; N]) -> Vec<[usize; N]> {
        let mut out = vec![];
        Plan::new(shape, strides).for_each([0; N], |o| out.push(o));
        out
    }

    #[test]
    fn contiguous_and_transposed() {
        let c = collect(&[2, 3], [&[3, 1], &[1, 2]]);
        assert_eq!(c, vec![[0, 0], [1, 2], [2, 4], [3, 1], [4, 3], [5, 5]]);
        // Fully contiguous operands merge into one dimension.
        assert_eq!(Plan::new(&[2, 3, 4], [&[12, 4, 1]]).dims.len(), 1);
        assert_eq!(collect::<1>(&[2, 0], [&[1, 1]]).len(), 0);
        assert_eq!(collect::<1>(&[], [&[]]), vec![[0]]);
        assert_eq!(collect(&[3], [&[0]]), vec![[0], [0], [0]]);
    }

    #[test]
    fn ranges_walk_the_elements_of_their_positions() {
        let cases: [(&[usize], [&[usize]; 2]); 5] = [
            (&[2, 3, 4], [&[12, 4, 1], &[1, 2, 6]]),
            (&[5, 1, 7], [&[1, 9, 5], &[7, 7, 1]]),
            (&[3, 4], [&[0, 1], &[4, 1]]),
            (&[6], [&[2], &[3]]),
            (&[], [&[], &[]]),
        ];
        for (shape, strides) in cases {
            let plan = Plan::new(shape, strides);
            let all = collect(shape, strides);
            assert_eq!(plan.len(), all.len());
            for start in 0..=all.len() {
                for end in start..=all.len() {
                    let mut got = vec![];
                    plan.for_range([0; 2], start..end, |o| got.push(o));
                    assert_eq!(got, all[start..end], "{shape:?} {start}..{end}");
                }
            }
        }
        assert_eq!(Plan::new(&[2, 0], [&[1, 1]]).len(), 0);
    }

    #[test]
    fn extreme_strides_do_not_overflow() {
        assert!(collect::<1>(&[0, 2], [&[0, usize::MAX]]).is_empty());
        // `stride * size` doesn't fit in `usize`, so the dimensions can't be merged.
        let half = usize::MAX / 2 + 1;
        assert_eq!(Plan::new(&[2, 2], [&[0, half]]).dims.len(), 2);
    }
}
