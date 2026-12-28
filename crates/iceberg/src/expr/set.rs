// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

// Added for the R package icebergr. It is not in apache/iceberg-rust at 8fde49e2 (2026-12-24).
// The history of the branch icebergr-0.4 says where it is from:
// https://github.com/PursuitOfDataScience/iceberg-rust

//! The values of an `IN`, and what makes it quick to look one up among many.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::hash::Hash;
use std::sync::OnceLock;

use ahash::RandomState;
use fnv::FnvHashSet;
use serde::{Deserialize, Serialize};

use crate::expr::visitors::all_literals_outside_bounds;
use crate::spec::{Datum, PrimitiveLiteral, PrimitiveType};

/// Up to this many values, comparing each with a bound takes no longer than searching.
const FEW: usize = 16;

/// The values of a set predicate. Each file's task clones the predicate, so the lookups are
/// kept here, behind the one `Arc` that all the clones share, and made when first needed.
#[derive(Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct SetLiterals {
    pub(super) values: FnvHashSet<Datum>,
    #[serde(skip)]
    index: OnceLock<Option<SetIndex>>,
    #[serde(skip)]
    sorted: OnceLock<Option<Vec<Datum>>>,
}

impl SetLiterals {
    pub(super) fn new(values: FnvHashSet<Datum>) -> Self {
        Self {
            values,
            index: OnceLock::new(),
            sorted: OnceLock::new(),
        }
    }

    pub(super) fn index(&self) -> Option<&SetIndex> {
        self.index
            .get_or_init(|| SetIndex::new(&self.values))
            .as_ref()
    }

    /// The values in order, or `None` if two of them do not compare.
    fn sorted(&self) -> Option<&[Datum]> {
        let sort = || {
            // What compares with one of them is of the same type, and so in one order.
            let one = self.values.iter().next()?;
            if self
                .values
                .iter()
                .any(|value| value.partial_cmp(one).is_none())
            {
                return None;
            }
            let mut sorted: Vec<Datum> = self.values.iter().cloned().collect();
            sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            Some(sorted)
        };
        self.sorted.get_or_init(sort).as_deref()
    }

    /// See [`all_literals_outside_bounds`], which this answers without a look at every value.
    pub(super) fn are_outside_bounds(&self, lower: Option<&Datum>, upper: Option<&Datum>) -> bool {
        if self.values.len() > FEW
            && (lower.is_some() || upper.is_some())
            && let Some(sorted) = self.sorted()
        {
            let first = lower.map_or(0, |lower| sorted.partition_point(|value| value < lower));
            return match sorted.get(first) {
                Some(value) => upper.is_some_and(|upper| value > upper),
                None => true,
            };
        }
        all_literals_outside_bounds(lower, upper, &self.values)
    }
}

impl PartialEq for SetLiterals {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

type Keys<T> = HashSet<T, RandomState>;

/// The values as a column of their type has them, so that a row can be looked up without
/// making a literal of it first.
pub(crate) enum SetIndex {
    /// `int` and `date`
    Int(Keys<i32>),
    /// `long`, `time` and the timestamps
    Long(Keys<i64>),
    /// `float`, by its bits, which is how arrow compares it
    Float(Keys<u32>),
    /// `double`, likewise
    Double(Keys<u64>),
    /// `decimal`, all of one scale
    Decimal(Keys<i128>),
    String(Keys<String>),
    /// `uuid`, `fixed` and `binary`
    Binary(Keys<Vec<u8>>),
}

impl SetIndex {
    /// `None` for a type without an index, and for values that are not all of one type.
    fn new(values: &FnvHashSet<Datum>) -> Option<Self> {
        fn keys<T: Hash + Eq>(
            values: &FnvHashSet<Datum>,
            key: impl Fn(&PrimitiveLiteral) -> Option<T>,
        ) -> Option<Keys<T>> {
            values.iter().map(|value| key(value.literal())).collect()
        }
        macro_rules! keys {
            ($index:ident, $literal:ident, $value:ident => $key:expr) => {
                keys(values, |literal| match literal {
                    PrimitiveLiteral::$literal($value) => Some($key),
                    _ => None,
                })
                .map(Self::$index)
            };
        }

        let data_type = values.iter().next()?.data_type();
        if values.iter().any(|value| value.data_type() != data_type) {
            return None;
        }
        match data_type {
            PrimitiveType::Int | PrimitiveType::Date => keys!(Int, Int, v => *v),
            PrimitiveType::Long
            | PrimitiveType::Time
            | PrimitiveType::Timestamp
            | PrimitiveType::Timestamptz
            | PrimitiveType::TimestampNs
            | PrimitiveType::TimestamptzNs => keys!(Long, Long, v => *v),
            PrimitiveType::Float => keys!(Float, Float, v => v.0.to_bits()),
            PrimitiveType::Double => keys!(Double, Double, v => v.0.to_bits()),
            PrimitiveType::Decimal { .. } => keys!(Decimal, Int128, v => *v),
            PrimitiveType::String => keys!(String, String, v => v.clone()),
            PrimitiveType::Uuid => keys!(Binary, UInt128, v => v.to_be_bytes().to_vec()),
            PrimitiveType::Fixed(_) | PrimitiveType::Binary => {
                keys!(Binary, Binary, v => v.clone())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn longs(values: impl IntoIterator<Item = i64>) -> SetLiterals {
        SetLiterals::new(values.into_iter().map(Datum::long).collect())
    }

    #[test]
    fn bounds_are_answered_like_by_looking_at_every_value() {
        let set = longs((0..100).map(|i| i * 10));
        assert!(set.sorted().unwrap().is_sorted());
        for lower in [
            None,
            Some(-5),
            Some(0),
            Some(1),
            Some(990),
            Some(991),
            Some(2000),
        ] {
            for upper in [
                None,
                Some(-5),
                Some(0),
                Some(9),
                Some(10),
                Some(990),
                Some(2000),
            ] {
                let (lower, upper) = (lower.map(Datum::long), upper.map(Datum::long));
                assert_eq!(
                    set.are_outside_bounds(lower.as_ref(), upper.as_ref()),
                    all_literals_outside_bounds(lower.as_ref(), upper.as_ref(), &set.values),
                    "{lower:?} to {upper:?}"
                );
            }
        }
    }

    #[test]
    fn what_does_not_compare_is_not_outside() {
        let set = longs(0..100);
        assert!(!set.are_outside_bounds(Some(&Datum::string("a")), Some(&Datum::string("b"))));
        assert!(!set.are_outside_bounds(None, Some(&Datum::string("b"))));

        // Values of several types have no order, and so are looked at one by one.
        let mixed = SetLiterals::new(
            (0..100)
                .map(Datum::long)
                .chain([Datum::string("a")])
                .collect(),
        );
        assert!(mixed.sorted().is_none());
        assert!(mixed.index().is_none());
        assert!(!mixed.are_outside_bounds(Some(&Datum::long(200)), None));
    }
}
