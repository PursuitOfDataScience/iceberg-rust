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

// Changed for the R package icebergr, from apache/iceberg-rust at 8fde49e2 (2026-12-24).
// The history of the branch icebergr-0.4 says what was changed, and why:
// https://github.com/PursuitOfDataScience/iceberg-rust

//! Visitors that translate Iceberg bound predicates into the pieces needed for
//! Arrow-level evaluation: collecting referenced field IDs and producing
//! per-record-batch predicate closures.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_arith::boolean::{and, and_kleene, is_not_null, is_null, not, or, or_kleene};
use arrow_array::cast::AsArray;
use arrow_array::types::{Decimal128Type, Float32Type, Float64Type, Int32Type, Int64Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Datum as ArrowDatum, RecordBatch, Scalar, StructArray,
};
use arrow_buffer::BooleanBuffer;
use arrow_cast::cast::{CastOptions, cast, cast_with_options};
use arrow_ord::cmp::{eq, gt, gt_eq, lt, lt_eq, neq};
use arrow_schema::{ArrowError, DataType};
use arrow_select::nullif::nullif;
use arrow_string::like::starts_with;
use fnv::FnvHashSet;
use once_cell::unsync::OnceCell;

use super::row_filter::missing_field_values;
use crate::arrow::get_arrow_datum;
use crate::error::{Result, invalid_data};
use crate::expr::set::SetIndex;
use crate::expr::visitors::bound_predicate_visitor::{BoundPredicateVisitor, visit};
use crate::expr::visitors::expression_evaluator::ExpressionEvaluatorVisitor;
use crate::expr::{BoundPredicate, BoundReference, SetExpression};
use crate::spec::{
    Datum, Literal, NestedFieldRef, PartitionSpec, PrimitiveType, Schema, Struct, Type,
};

/// A visitor to collect field ids from bound predicates.
pub(super) struct CollectFieldIdVisitor {
    pub(super) field_ids: HashSet<i32>,
}

impl CollectFieldIdVisitor {
    pub(super) fn field_ids(self) -> HashSet<i32> {
        self.field_ids
    }
}

impl BoundPredicateVisitor for CollectFieldIdVisitor {
    type T = ();

    fn always_true(&mut self) -> Result<()> {
        Ok(())
    }

    fn always_false(&mut self) -> Result<()> {
        Ok(())
    }

    fn and(&mut self, _lhs: (), _rhs: ()) -> Result<()> {
        Ok(())
    }

    fn or(&mut self, _lhs: (), _rhs: ()) -> Result<()> {
        Ok(())
    }

    fn not(&mut self, _inner: ()) -> Result<()> {
        Ok(())
    }

    fn is_null(&mut self, reference: &BoundReference, _predicate: &BoundPredicate) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn not_null(&mut self, reference: &BoundReference, _predicate: &BoundPredicate) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn is_nan(&mut self, reference: &BoundReference, _predicate: &BoundPredicate) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn not_nan(&mut self, reference: &BoundReference, _predicate: &BoundPredicate) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn less_than(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn less_than_or_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn greater_than(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn greater_than_or_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn not_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn starts_with(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn not_starts_with(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn r#in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }

    fn not_in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        _predicate: &BoundPredicate,
    ) -> Result<()> {
        self.field_ids.insert(reference.field().id);
        Ok(())
    }
}

/// Returns the residual of `predicate` for one data file: each leaf on a top-level field that is
/// missing from the file becomes `AlwaysTrue` or `AlwaysFalse`, based on the value projection
/// returns for that field. That value is the identity partition value, otherwise the field's
/// `initial-default`, and every row of the file holds it. Leaves on missing fields with neither
/// keep the null handling of the row filter and the page index evaluator. The resulting constants
/// are folded out of `AND` and `OR`.
///
/// Leaves on nested fields are kept, because a nested field also reads as null in any row where
/// an ancestor struct is null.
pub(super) fn residual_for_missing_fields(
    predicate: BoundPredicate,
    predicate_field_ids: &HashSet<i32>,
    field_id_map: &HashMap<i32, usize>,
    schema: &Schema,
    partition_spec: Option<&PartitionSpec>,
    partition: Option<&Struct>,
) -> Result<BoundPredicate> {
    let missing_field_ids: HashSet<i32> = predicate_field_ids
        .iter()
        .filter(|id| !field_id_map.contains_key(id))
        .copied()
        .collect();
    let values = missing_field_values(&missing_field_ids, schema, partition_spec, partition)?;
    if values.is_empty() {
        return Ok(predicate);
    }

    let constant_field_ids: HashSet<i32> = values.keys().copied().collect();
    let row: Struct = schema
        .as_struct()
        .fields()
        .iter()
        .map(|field| {
            values
                .get(&field.id)
                .map(|datum| Literal::Primitive(datum.literal().clone()))
        })
        .collect();
    visit(
        &mut MissingFieldResidualVisitor {
            row: &row,
            constant_field_ids: &constant_field_ids,
        },
        &predicate,
    )
}

/// Replaces leaves on the fields in `constant_field_ids` with their result on `row`, which holds each
/// top-level field's value at its position in the schema.
struct MissingFieldResidualVisitor<'a> {
    row: &'a Struct,
    constant_field_ids: &'a HashSet<i32>,
}

impl MissingFieldResidualVisitor<'_> {
    fn residual(
        &self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        if !self.constant_field_ids.contains(&reference.field().id) {
            return Ok(predicate.clone());
        }
        if visit(&mut ExpressionEvaluatorVisitor::new(self.row), predicate)? {
            Ok(BoundPredicate::AlwaysTrue)
        } else {
            Ok(BoundPredicate::AlwaysFalse)
        }
    }
}

impl BoundPredicateVisitor for MissingFieldResidualVisitor<'_> {
    type T = BoundPredicate;

    fn always_true(&mut self) -> Result<BoundPredicate> {
        Ok(BoundPredicate::AlwaysTrue)
    }

    fn always_false(&mut self) -> Result<BoundPredicate> {
        Ok(BoundPredicate::AlwaysFalse)
    }

    // Fold constants so the row filter doesn't evaluate them per batch. The keep predicate of an
    // equality delete file has one `OR` per deleted row, and each can fold to a constant.
    fn and(&mut self, lhs: BoundPredicate, rhs: BoundPredicate) -> Result<BoundPredicate> {
        Ok(match (lhs, rhs) {
            (BoundPredicate::AlwaysFalse, _) | (_, BoundPredicate::AlwaysFalse) => {
                BoundPredicate::AlwaysFalse
            }
            (BoundPredicate::AlwaysTrue, other) | (other, BoundPredicate::AlwaysTrue) => other,
            (lhs, rhs) => lhs.and(rhs),
        })
    }

    fn or(&mut self, lhs: BoundPredicate, rhs: BoundPredicate) -> Result<BoundPredicate> {
        Ok(match (lhs, rhs) {
            (BoundPredicate::AlwaysTrue, _) | (_, BoundPredicate::AlwaysTrue) => {
                BoundPredicate::AlwaysTrue
            }
            (BoundPredicate::AlwaysFalse, other) | (other, BoundPredicate::AlwaysFalse) => other,
            (lhs, rhs) => lhs.or(rhs),
        })
    }

    fn not(&mut self, inner: BoundPredicate) -> Result<BoundPredicate> {
        Ok(inner.negate())
    }

    fn is_null(
        &mut self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn not_null(
        &mut self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn is_nan(
        &mut self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn not_nan(
        &mut self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn less_than(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn less_than_or_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn greater_than(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn greater_than_or_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn not_eq(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn starts_with(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn not_starts_with(
        &mut self,
        reference: &BoundReference,
        _literal: &Datum,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn r#in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }

    fn not_in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        predicate: &BoundPredicate,
    ) -> Result<BoundPredicate> {
        self.residual(reference, predicate)
    }
}

/// A visitor to convert Iceberg bound predicates to Arrow predicates.
pub(super) struct PredicateConverter<'a> {
    /// The Iceberg schema the filter batch is converted to. Predicate leaves are read from the
    /// batch by their names in this schema.
    pub(super) schema: &'a Schema,
    /// The map between field id and leaf column index in Parquet schema.
    pub(super) column_map: &'a HashMap<i32, usize>,
    /// The required column indices in Parquet schema for the predicates.
    pub(super) column_indices: &'a Vec<usize>,
}

impl PredicateConverter<'_> {
    /// When visiting a bound reference, we return the field names (top-level field to leaf)
    /// that `project_column` follows to read the leaf from the filter batch, e.g.
    /// `["nested", "value"]` for `nested.value`. Return None if the field id is not found in
    /// the column map, which is possible due to schema evolution.
    fn bound_reference(&mut self, reference: &BoundReference) -> Result<Option<Arc<[String]>>> {
        // The leaf column's index in Parquet schema.
        if let Some(column_idx) = self.column_map.get(&reference.field().id) {
            // Confirm the leaf is among the projected columns.
            if !self.column_indices.contains(column_idx) {
                return Err(invalid_data!(
                    "Leaf column `{}` in predicates cannot be found in the required column indices.",
                    reference.field().name
                ));
            }

            let path = field_path(self.schema.as_struct().fields(), reference.field().id)
                .ok_or_else(|| {
                    invalid_data!(
                        "Leaf column `{}` in predicates cannot be found in the filter schema.",
                        reference.field().name
                    )
                })?;

            Ok(Some(path.into()))
        } else {
            Ok(None)
        }
    }

    /// `IN`, and `NOT IN` where `negated`.
    fn set_predicate(
        &mut self,
        reference: &BoundReference,
        predicate: &BoundPredicate,
        negated: bool,
    ) -> Result<Box<PredicateResult>> {
        let Some(path) = self.bound_reference(reference)? else {
            // A missing column, treating it as null.
            return if negated {
                self.build_always_true()
            } else {
                self.build_always_false()
            };
        };
        let BoundPredicate::Set(set) = predicate else {
            unreachable!("set visitor receives a set predicate")
        };
        // From this many values on, looking a row up takes less time than comparing it with
        // every value, as measured for `string`, `int` and `long`.
        let many = match reference.field().field_type.as_primitive_type() {
            Some(
                PrimitiveType::String
                | PrimitiveType::Uuid
                | PrimitiveType::Fixed(_)
                | PrimitiveType::Binary,
            ) => 4,
            Some(PrimitiveType::Int | PrimitiveType::Date | PrimitiveType::Float) => 8,
            _ => 16,
        };
        let look_up = set.literals().len() >= many && set.index().is_some();
        let set = set.clone();
        let arrow_literals = move |set: &SetExpression<BoundReference>| {
            set.literals()
                .iter()
                .map(get_arrow_datum)
                .collect::<Result<Vec<_>>>()
        };
        let scalars = if look_up {
            OnceCell::new()
        } else {
            OnceCell::with_value(arrow_literals(&set)?)
        };
        Ok(Box::new(move |batch| {
            let column = project_column(&batch, &path)?;
            if look_up
                && let Some(index) = set.index()
                && let Some(result) = probe_set(index, &set, &column, negated)?
            {
                return Ok(result);
            }
            let scalars = scalars
                .get_or_try_init(|| arrow_literals(&set))
                .map_err(|err| ArrowError::ExternalError(Box::new(err)))?;
            let mut acc = constant_bool_array(negated, batch.num_rows());
            for scalar in scalars {
                let scalar = try_cast_literal(scalar, column.data_type())?;
                acc = if negated {
                    and(&acc, &neq(&column, scalar.as_ref())?)?
                } else {
                    or(&acc, &eq(&column, scalar.as_ref())?)?
                };
            }
            Ok(acc)
        }))
    }

    /// Build an Arrow predicate that always returns true.
    fn build_always_true(&self) -> Result<Box<PredicateResult>> {
        Ok(Box::new(|batch| {
            Ok(constant_bool_array(true, batch.num_rows()))
        }))
    }

    /// Build an Arrow predicate that always returns false.
    fn build_always_false(&self) -> Result<Box<PredicateResult>> {
        Ok(Box::new(|batch| {
            Ok(constant_bool_array(false, batch.num_rows()))
        }))
    }
}

/// Builds a non-null `BooleanArray` of `len` elements all set to `value`.
fn constant_bool_array(value: bool, len: usize) -> BooleanArray {
    let buffer = if value {
        BooleanBuffer::new_set(len)
    } else {
        BooleanBuffer::new_unset(len)
    };

    BooleanArray::new(buffer, None)
}

/// The names of the fields from a field in `fields` down to the field `field_id`, descending
/// only through structs.
pub(super) fn field_path(fields: &[NestedFieldRef], field_id: i32) -> Option<Vec<String>> {
    fields.iter().find_map(|field| {
        if field.id == field_id {
            return Some(vec![field.name.clone()]);
        }
        let Type::Struct(struct_type) = field.field_type.as_ref() else {
            return None;
        };
        let mut path = field_path(struct_type.fields(), field_id)?;
        path.insert(0, field.name.clone());
        Some(path)
    })
}

/// Walks `path` (top-level field to leaf) through the filter batch to reach a primitive
/// leaf. A single-element path returns the matching top-level column; a longer path
/// descends through `StructArray` children by name. `Schema::build_accessors`
/// builds accessors only for primitives and primitives nested in structs — never for a list
/// or map, nor for anything inside one — so `Reference::bind` rejects those predicates and
/// every path segment before the leaf here is a struct.
pub(super) fn project_column(
    batch: &RecordBatch,
    path: &[String],
) -> std::result::Result<ArrayRef, ArrowError> {
    let (root_name, rest) = path
        .split_first()
        .ok_or_else(|| ArrowError::SchemaError("Predicate column path is empty.".to_string()))?;

    let mut current = batch
        .column_by_name(root_name)
        .ok_or_else(|| {
            ArrowError::SchemaError(format!(
                "Predicate column root `{root_name}` not found in projected record batch."
            ))
        })?
        .clone();
    let mut current_name = root_name;

    for part in rest {
        let struct_array = current
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| {
                ArrowError::SchemaError(format!(
                    "Predicate column path expected a struct at `{current_name}` but found {:?}.",
                    current.data_type()
                ))
            })?;
        let (idx, _) = struct_array.fields().find(part).ok_or_else(|| {
            ArrowError::SchemaError(format!(
                "Predicate column nested field `{part}` not found in struct `{current_name}`."
            ))
        })?;
        let child = struct_array.column(idx);
        // A null parent struct implies a null leaf (spec), so carry its nulls into the child.
        // `nullif` returns a `Null`-typed child (an `unknown` field) unchanged.
        current = match struct_array.nulls() {
            Some(nulls) => nullif(child, &BooleanArray::new(!nulls.inner(), None))?,
            None => Arc::clone(child),
        };
        current_name = part;
    }

    if matches!(current.data_type(), DataType::Struct(_)) {
        return Err(ArrowError::SchemaError(
            "Predicate column path resolved to a struct, expected a primitive leaf.".to_string(),
        ));
    }

    Ok(current)
}

/// Looks up which values of a column are in the set. A null stays null, as when it is compared.
/// Returns `None` for a column that has its values in another form than the set's.
fn probe_set(
    index: &SetIndex,
    set: &SetExpression<BoundReference>,
    column: &ArrayRef,
    negated: bool,
) -> std::result::Result<Option<BooleanArray>, ArrowError> {
    macro_rules! probe {
        ($keys:ident, $column:expr) => {
            BooleanArray::from_unary($column, |value| $keys.contains(value) ^ negated)
        };
        ($keys:ident, $column:expr, $value:ident => $key:expr) => {
            BooleanArray::from_unary($column, |$value| $keys.contains(&$key) ^ negated)
        };
    }

    let data_type = column.data_type();
    let found = match (index, data_type) {
        (SetIndex::String(keys), DataType::Utf8) => probe!(keys, column.as_string::<i32>()),
        (SetIndex::String(keys), DataType::LargeUtf8) => probe!(keys, column.as_string::<i64>()),
        (SetIndex::String(keys), DataType::Utf8View) => probe!(keys, column.as_string_view()),
        (SetIndex::Binary(keys), DataType::FixedSizeBinary(_)) => {
            probe!(keys, column.as_fixed_size_binary())
        }
        (SetIndex::Binary(keys), DataType::Binary) => probe!(keys, column.as_binary::<i32>()),
        (SetIndex::Binary(keys), DataType::LargeBinary) => probe!(keys, column.as_binary::<i64>()),
        (SetIndex::Binary(keys), DataType::BinaryView) => probe!(keys, column.as_binary_view()),
        (SetIndex::String(_) | SetIndex::Binary(_), _) => return Ok(None),
        _ => {
            // Numbers mean the same only in the same type: the unit of a timestamp and the
            // scale of a decimal are part of it.
            let Some(literal) = set.literals().iter().next() else {
                return Ok(None);
            };
            let literal =
                get_arrow_datum(literal).map_err(|err| ArrowError::ExternalError(Box::new(err)))?;
            if literal.get().0.data_type() != data_type {
                return Ok(None);
            }
            match index {
                SetIndex::Int(keys) => {
                    let column = cast(column, &DataType::Int32)?;
                    probe!(keys, column.as_primitive::<Int32Type>(), value => value)
                }
                SetIndex::Long(keys) => {
                    let column = cast(column, &DataType::Int64)?;
                    probe!(keys, column.as_primitive::<Int64Type>(), value => value)
                }
                SetIndex::Float(keys) => {
                    probe!(keys, column.as_primitive::<Float32Type>(), value => value.to_bits())
                }
                SetIndex::Double(keys) => {
                    probe!(keys, column.as_primitive::<Float64Type>(), value => value.to_bits())
                }
                SetIndex::Decimal(keys) => {
                    probe!(keys, column.as_primitive::<Decimal128Type>(), value => value)
                }
                SetIndex::String(_) | SetIndex::Binary(_) => unreachable!("matched above"),
            }
        }
    };
    Ok(Some(found))
}

fn compute_is_nan(array: &ArrayRef) -> std::result::Result<BooleanArray, ArrowError> {
    // Compute NaN over the contiguous values slice, then fold the null bitmap
    // in with a single bitwise AND so that null slots become false.
    let (is_nan, nulls) = match array.data_type() {
        DataType::Float32 => {
            let arr = array.as_primitive::<Float32Type>();
            (
                BooleanBuffer::from_iter(arr.values().iter().map(|v| v.is_nan())),
                arr.nulls(),
            )
        }
        DataType::Float64 => {
            let arr = array.as_primitive::<Float64Type>();
            (
                BooleanBuffer::from_iter(arr.values().iter().map(|v| v.is_nan())),
                arr.nulls(),
            )
        }
        _ => unreachable!("is_nan is only valid for float types"),
    };

    let values = match nulls {
        Some(nulls) => &is_nan & nulls.inner(),
        None => is_nan,
    };

    Ok(BooleanArray::new(values, None))
}

pub(super) type PredicateResult =
    dyn FnMut(RecordBatch) -> std::result::Result<BooleanArray, ArrowError> + Send + 'static;

impl BoundPredicateVisitor for PredicateConverter<'_> {
    type T = Box<PredicateResult>;

    fn always_true(&mut self) -> Result<Box<PredicateResult>> {
        self.build_always_true()
    }

    fn always_false(&mut self) -> Result<Box<PredicateResult>> {
        self.build_always_false()
    }

    fn and(
        &mut self,
        mut lhs: Box<PredicateResult>,
        mut rhs: Box<PredicateResult>,
    ) -> Result<Box<PredicateResult>> {
        Ok(Box::new(move |batch| {
            let left = lhs(batch.clone())?;
            let right = rhs(batch)?;
            and_kleene(&left, &right)
        }))
    }

    fn or(
        &mut self,
        mut lhs: Box<PredicateResult>,
        mut rhs: Box<PredicateResult>,
    ) -> Result<Box<PredicateResult>> {
        Ok(Box::new(move |batch| {
            let left = lhs(batch.clone())?;
            let right = rhs(batch)?;
            or_kleene(&left, &right)
        }))
    }

    fn not(&mut self, mut inner: Box<PredicateResult>) -> Result<Box<PredicateResult>> {
        Ok(Box::new(move |batch| {
            let pred_ret = inner(batch)?;
            not(&pred_ret)
        }))
    }

    fn is_null(
        &mut self,
        reference: &BoundReference,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            Ok(Box::new(move |batch| {
                let column = project_column(&batch, &path)?;
                is_null(&column)
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_true()
        }
    }

    fn not_null(
        &mut self,
        reference: &BoundReference,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            Ok(Box::new(move |batch| {
                let column = project_column(&batch, &path)?;
                is_not_null(&column)
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn is_nan(
        &mut self,
        reference: &BoundReference,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            Ok(Box::new(move |batch| {
                let column = project_column(&batch, &path)?;
                compute_is_nan(&column)
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn not_nan(
        &mut self,
        reference: &BoundReference,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            Ok(Box::new(move |batch| {
                let column = project_column(&batch, &path)?;
                let is_nan = compute_is_nan(&column)?;
                not(&is_nan)
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_true()
        }
    }

    fn less_than(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                lt(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_true()
        }
    }

    fn less_than_or_eq(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                lt_eq(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_true()
        }
    }

    fn greater_than(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                gt(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn greater_than_or_eq(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                gt_eq(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn eq(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                eq(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn not_eq(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                neq(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn starts_with(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                starts_with(&left, literal.as_ref())
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_false()
        }
    }

    fn not_starts_with(
        &mut self,
        reference: &BoundReference,
        literal: &Datum,
        _predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        if let Some(path) = self.bound_reference(reference)? {
            let literal = get_arrow_datum(literal)?;

            Ok(Box::new(move |batch| {
                let left = project_column(&batch, &path)?;
                let literal = try_cast_literal(&literal, left.data_type())?;
                // update here if arrow ever adds a native not_starts_with
                not(&starts_with(&left, literal.as_ref())?)
            }))
        } else {
            // A missing column, treating it as null.
            self.build_always_true()
        }
    }

    fn r#in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        self.set_predicate(reference, predicate, false)
    }

    fn not_in(
        &mut self,
        reference: &BoundReference,
        _literals: &FnvHashSet<Datum>,
        predicate: &BoundPredicate,
    ) -> Result<Box<PredicateResult>> {
        self.set_predicate(reference, predicate, true)
    }
}

/// The row filter converts its batches to the table schema, so a literal already has the
/// column's Arrow type unless the two differ in representation only. Cast it in that case,
/// failing rather than letting a lossy cast turn it into null.
fn try_cast_literal(
    literal: &Arc<dyn ArrowDatum + Send + Sync>,
    column_type: &DataType,
) -> std::result::Result<Arc<dyn ArrowDatum + Send + Sync>, ArrowError> {
    let literal_array = literal.get().0;

    // No cast required
    if literal_array.data_type() == column_type {
        return Ok(Arc::clone(literal));
    }

    // `safe: false` makes arrow return an error where the default would produce null.
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    let literal_array = cast_with_options(literal_array, column_type, &options)?;
    Ok(Arc::new(Scalar::new(literal_array)))
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    use arrow_array::{Array, ArrayRef, BooleanArray, Int32Array, RecordBatch};
    use arrow_schema::{ArrowError, DataType, Field, Schema as ArrowSchema};
    use parquet::schema::parser::parse_message_type;
    use parquet::schema::types::SchemaDescriptor;

    use super::{
        CollectFieldIdVisitor, PredicateConverter, constant_bool_array, probe_set,
        residual_for_missing_fields,
    };
    use crate::ErrorKind;
    use crate::arrow::get_arrow_datum;
    use crate::arrow::reader::projection::build_field_id_map;
    use crate::expr::visitors::bound_predicate_visitor::visit;
    use crate::expr::{
        Bind, BoundPredicate, BoundReference, Predicate, PredicateOperator, Reference,
        SetExpression,
    };
    use crate::spec::{
        Datum, Literal, NestedField, PartitionSpec, PrimitiveLiteral, PrimitiveType, Schema,
        SchemaRef, Struct, StructType, Transform, Type,
    };

    fn table_schema_simple() -> SchemaRef {
        Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_identifier_field_ids(vec![2])
                .with_fields(vec![
                    NestedField::optional(1, "foo", Type::Primitive(PrimitiveType::String)).into(),
                    NestedField::required(2, "bar", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(3, "baz", Type::Primitive(PrimitiveType::Boolean)).into(),
                    NestedField::optional(4, "qux", Type::Primitive(PrimitiveType::Float)).into(),
                ])
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn test_collect_field_id() {
        let schema = table_schema_simple();
        let expr = Reference::new("qux").is_null();
        let bound_expr = expr.bind(schema, true).unwrap();

        let mut visitor = CollectFieldIdVisitor {
            field_ids: HashSet::default(),
        };
        visit(&mut visitor, &bound_expr).unwrap();

        let mut expected = HashSet::default();
        expected.insert(4_i32);

        assert_eq!(visitor.field_ids, expected);
    }

    #[test]
    fn test_collect_field_id_with_and() {
        let schema = table_schema_simple();
        let expr = Reference::new("qux")
            .is_null()
            .and(Reference::new("baz").is_null());
        let bound_expr = expr.bind(schema, true).unwrap();

        let mut visitor = CollectFieldIdVisitor {
            field_ids: HashSet::default(),
        };
        visit(&mut visitor, &bound_expr).unwrap();

        let mut expected = HashSet::default();
        expected.insert(4_i32);
        expected.insert(3);

        assert_eq!(visitor.field_ids, expected);
    }

    #[test]
    fn test_collect_field_id_with_or() {
        let schema = table_schema_simple();
        let expr = Reference::new("qux")
            .is_null()
            .or(Reference::new("baz").is_null());
        let bound_expr = expr.bind(schema, true).unwrap();

        let mut visitor = CollectFieldIdVisitor {
            field_ids: HashSet::default(),
        };
        visit(&mut visitor, &bound_expr).unwrap();

        let mut expected = HashSet::default();
        expected.insert(4_i32);
        expected.insert(3);

        assert_eq!(visitor.field_ids, expected);
    }

    #[test]
    fn test_set_predicate_propagates_literal_conversion_error() {
        let schema = table_schema_simple();
        let reference = Reference::new("bar").bind(schema.clone(), true).unwrap();
        let column_map = HashMap::from([(2, 0)]);
        let column_indices = vec![0];
        let mut converter = PredicateConverter {
            schema: &schema,
            column_map: &column_map,
            column_indices: &column_indices,
        };
        let literals: fnv::FnvHashSet<_> =
            [Datum::new(PrimitiveType::Int, PrimitiveLiteral::Long(1))]
                .into_iter()
                .collect();

        for op in [PredicateOperator::In, PredicateOperator::NotIn] {
            let predicate =
                BoundPredicate::Set(SetExpression::new(op, reference.clone(), literals.clone()));
            let error = visit(&mut converter, &predicate).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::FeatureUnsupported);
        }
    }

    #[test]
    fn test_constant_bool_array() {
        for len in [0, 8192] {
            let all_true = constant_bool_array(true, len);
            assert_eq!(all_true.len(), len);
            assert_eq!(all_true.null_count(), 0);
            assert!(all_true.iter().all(|v| v == Some(true)));

            let all_false = constant_bool_array(false, len);
            assert_eq!(all_false.len(), len);
            assert_eq!(all_false.null_count(), 0);
            assert!(all_false.iter().all(|v| v == Some(false)));
        }
    }

    /// Evaluates `predicate`, bound to `schema`, on `batch` read from a Parquet file of
    /// `message_type`.
    fn apply_predicate_to_batch(
        predicate: Predicate,
        schema: SchemaRef,
        message_type: &str,
        batch: RecordBatch,
    ) -> Result<BooleanArray, ArrowError> {
        let bound = predicate.bind(schema.clone(), true).unwrap();
        let parquet_type = parse_message_type(message_type).expect("parse schema");
        let parquet_schema = SchemaDescriptor::new(Arc::new(parquet_type));
        let column_map = build_field_id_map(&parquet_schema).unwrap().unwrap();
        let column_indices: Vec<usize> = (0..parquet_schema.num_columns()).collect();

        let mut converter = PredicateConverter {
            schema: &schema,
            column_map: &column_map,
            column_indices: &column_indices,
        };

        let mut predicate_fn = visit(&mut converter, &bound).unwrap();
        predicate_fn(batch)
    }

    fn key_schema(ty: PrimitiveType) -> SchemaRef {
        Arc::new(
            Schema::builder()
                .with_fields([NestedField::optional(1, "key", Type::Primitive(ty)).into()])
                .build()
                .unwrap(),
        )
    }

    fn check_set_filter(
        column: ArrayRef,
        ty: PrimitiveType,
        literals: Vec<Datum>,
        message_type: &str,
    ) {
        let schema = key_schema(ty);
        let batch = RecordBatch::try_from_iter([("key", column)])
            .unwrap()
            .slice(1, 4);
        let key = Reference::new("key");
        let matches = [Some(true), None, Some(false), Some(true)];
        assert_eq!(
            apply_predicate_to_batch(
                key.clone().is_in(literals.clone()),
                schema.clone(),
                message_type,
                batch.clone()
            )
            .unwrap(),
            BooleanArray::from_iter(matches)
        );
        assert_eq!(
            apply_predicate_to_batch(key.is_not_in(literals), schema, message_type, batch).unwrap(),
            BooleanArray::from_iter(matches.map(|v| v.map(|matched| !matched)))
        );
    }

    #[test]
    fn integer_set_filters_preserve_nulls_and_physical_casts() {
        use arrow_array::{Int32Array, Int64Array};

        let int_file = "message file { optional int32 key = 1; }";
        let long_file = "message file { optional int64 key = 1; }";
        let values = [Some(-1), Some(0), None, Some(-1), Some(63)];
        let ints: ArrayRef = Arc::new(Int32Array::from_iter(values));
        check_set_filter(
            ints.clone(),
            PrimitiveType::Int,
            (0..64).map(Datum::int).collect(),
            int_file,
        );
        let longs: ArrayRef = Arc::new(Int64Array::from_iter(values.map(|v| v.map(i64::from))));
        check_set_filter(
            longs,
            PrimitiveType::Long,
            (0..64).map(Datum::long).collect(),
            long_file,
        );
        // An older file can still contain Int32 after the table column is promoted.
        check_set_filter(
            ints,
            PrimitiveType::Long,
            (0..64).map(Datum::long).collect(),
            int_file,
        );
    }

    #[test]
    fn string_set_filters_match_across_arrow_encodings() {
        use arrow_array::StringArray;
        use arrow_cast::cast::cast;

        let strings: ArrayRef = Arc::new(StringArray::from(vec![
            None,
            Some(""),
            None,
            Some("another long string"),
            Some("a long string outside the view"),
        ]));
        let literals = (0..64)
            .map(|i| Datum::string(i.to_string()))
            .chain([
                Datum::string(""),
                Datum::string("a long string outside the view"),
            ])
            .collect::<Vec<_>>();
        for ty in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            check_set_filter(
                cast(&strings, &ty).unwrap(),
                PrimitiveType::String,
                literals.clone(),
                "message file { optional binary key (STRING) = 1; }",
            );
        }
    }

    /// For every type that has an index: a value is found, another is not, and a null stays
    /// null, whether the values are few and compared or many and looked up.
    #[test]
    fn set_filters_work_on_every_type() {
        use arrow_array::new_null_array;
        use arrow_select::concat::concat;
        use uuid::Uuid;

        type MakeDatum = fn(i64) -> Datum;
        let cases: Vec<(PrimitiveType, MakeDatum)> = vec![
            (PrimitiveType::Int, |v| Datum::int(v as i32)),
            (PrimitiveType::Long, Datum::long),
            (PrimitiveType::Float, |v| Datum::float(v as f32 / 4.0)),
            (PrimitiveType::Double, |v| Datum::double(v as f64 / 4.0)),
            (PrimitiveType::Date, |v| Datum::date(v as i32)),
            (PrimitiveType::Time, |v| Datum::time_micros(v).unwrap()),
            (PrimitiveType::Timestamp, Datum::timestamp_micros),
            (PrimitiveType::Timestamptz, Datum::timestamptz_micros),
            (PrimitiveType::TimestampNs, Datum::timestamp_nanos),
            (PrimitiveType::TimestamptzNs, Datum::timestamptz_nanos),
            (
                PrimitiveType::Decimal {
                    precision: 20,
                    scale: 2,
                },
                |v| Datum::decimal_from_mantissa(v.into(), 20, 2).unwrap(),
            ),
            (PrimitiveType::String, |v| Datum::string(v.to_string())),
            (PrimitiveType::Uuid, |v| {
                Datum::uuid(Uuid::from_u128(v as u128))
            }),
            (PrimitiveType::Fixed(8), |v| Datum::fixed(v.to_be_bytes())),
            (PrimitiveType::Binary, |v| Datum::binary(v.to_be_bytes())),
        ];
        let array = |datum: Datum| get_arrow_datum(&datum).unwrap().get().0.slice(0, 1);
        for (ty, datum) in cases {
            let one = array(datum(1));
            let null = new_null_array(one.data_type(), 1);
            let column = concat(&[&array(datum(9)), &one, &null, &array(datum(77)), &one]).unwrap();
            for n in [3, 50] {
                let literals: Vec<Datum> = (0..n).map(datum).collect();
                check_set_filter(
                    column.clone(),
                    ty.clone(),
                    literals.clone(),
                    "message file { optional int64 key = 1; }",
                );
                let set = bound_set(ty.clone(), literals);
                let found = probe_set(set.index().unwrap(), &set, &column, false).unwrap();
                assert!(found.is_some(), "a column of {ty} is not looked up");
            }
        }
    }

    fn bound_set(ty: PrimitiveType, literals: Vec<Datum>) -> SetExpression<BoundReference> {
        let predicate = Reference::new("key").is_in(literals);
        match predicate.bind(key_schema(ty), true).unwrap() {
            BoundPredicate::Set(set) => set,
            other => panic!("expected a bound set predicate, not {other}"),
        }
    }

    /// The same number of another unit, scale or width is another value, so such a column is
    /// left to the comparison, which converts the values first.
    #[test]
    fn set_index_leaves_columns_of_other_types_alone() {
        use arrow_array::{
            Decimal128Array, Int32Array, TimestampMicrosecondArray, TimestampNanosecondArray,
        };

        let found = |ty, datum: fn(i64) -> Datum, column: ArrayRef| {
            let set = bound_set(ty, (0..50).map(datum).collect());
            probe_set(set.index().unwrap(), &set, &column, false).unwrap()
        };
        let decimals = Decimal128Array::from(vec![1]);
        let of_scale = |scale| -> ArrayRef {
            Arc::new(
                decimals
                    .clone()
                    .with_precision_and_scale(20, scale)
                    .unwrap(),
            )
        };
        let decimal = PrimitiveType::Decimal {
            precision: 20,
            scale: 2,
        };
        let make_decimal = |v: i64| Datum::decimal_from_mantissa(v.into(), 20, 2).unwrap();
        let yes = Some(BooleanArray::from(vec![true]));
        assert_eq!(found(decimal.clone(), make_decimal, of_scale(2)), yes);
        assert_eq!(found(decimal, make_decimal, of_scale(3)), None);

        let micros: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![1]));
        let nanos: ArrayRef = Arc::new(TimestampNanosecondArray::from(vec![1]));
        let (micro, nano) = (PrimitiveType::Timestamp, PrimitiveType::TimestampNs);
        assert_eq!(
            found(micro.clone(), Datum::timestamp_micros, micros.clone()),
            yes
        );
        assert_eq!(found(micro, Datum::timestamp_micros, nanos), None);
        assert_eq!(found(nano, Datum::timestamp_nanos, micros), None);

        let ints: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        assert_eq!(found(PrimitiveType::Long, Datum::long, ints), None);
    }

    /// Bits decide, as they do in arrow's comparison: the two zeros differ, and NaN is one.
    #[test]
    fn set_index_compares_floats_by_their_bits() {
        use arrow_array::Float64Array;

        let column: ArrayRef = Arc::new(Float64Array::from(vec![0.0, -0.0, f64::NAN, 1.0]));
        let mut literals: Vec<Datum> = (1..50).map(|v| Datum::double(v as f64)).collect();
        literals.push(Datum::double(-0.0));
        let compared = |literals: &[Datum]| {
            let set = bound_set(PrimitiveType::Double, literals.to_vec());
            probe_set(set.index().unwrap(), &set, &column, false)
                .unwrap()
                .unwrap()
        };
        let expected = |values: [bool; 4]| BooleanArray::from(values.to_vec());
        assert_eq!(compared(&literals), expected([false, true, false, true]));
        literals.push(Datum::double(f64::NAN));
        assert_eq!(compared(&literals), expected([false, true, true, true]));
    }

    #[test]
    fn test_predicate_converter_nan() {
        use arrow_array::Float32Array;

        const QUX: &str = "message schema { optional float qux = 4; }";
        let schema = table_schema_simple();
        let arrow_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "qux",
            DataType::Float32,
            true,
        )]));
        let values = vec![Some(1.0f32), Some(f32::NAN), None, Some(0.0f32)];

        // is_nan: non-null-propagating per Java's implementation - NULL → false
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Float32Array::from(
            values.clone(),
        ))])
        .unwrap();
        let result =
            apply_predicate_to_batch(Reference::new("qux").is_nan(), schema.clone(), QUX, batch)
                .unwrap();
        assert_eq!(
            [
                result.value(0),
                result.value(1),
                result.value(2),
                result.value(3)
            ],
            [false, true, false, false]
        );
        assert!(!result.is_null(2));

        // not_nan: non-null-propagating per Java's implementation - NULL → true
        let batch =
            RecordBatch::try_new(arrow_schema, vec![Arc::new(Float32Array::from(values))]).unwrap();
        let result =
            apply_predicate_to_batch(Reference::new("qux").is_not_nan(), schema, QUX, batch)
                .unwrap();
        assert_eq!(
            [
                result.value(0),
                result.value(1),
                result.value(2),
                result.value(3)
            ],
            [true, false, true, true]
        );
        assert!(!result.is_null(2));
    }

    /// Returns the residual of `predicate` for a data file that stores only field 1.
    fn residual_for_file_with_field_1(
        schema: &SchemaRef,
        predicate: Predicate,
        partition: Option<(&PartitionSpec, &Struct)>,
    ) -> BoundPredicate {
        let predicate = predicate.bind(schema.clone(), true).unwrap();
        let mut collector = CollectFieldIdVisitor {
            field_ids: HashSet::default(),
        };
        visit(&mut collector, &predicate).unwrap();
        residual_for_missing_fields(
            predicate,
            &collector.field_ids(),
            &HashMap::from([(1, 0)]),
            schema,
            partition.map(|(spec, _)| spec),
            partition.map(|(_, data)| data),
        )
        .unwrap()
    }

    /// Asserts that each predicate in `always_true` has the residual `AlwaysTrue` and each in
    /// `always_false` has `AlwaysFalse`, for a file that doesn't store the field `field`.
    fn assert_residuals_for_missing_field_with_initial_default(
        field: NestedField,
        always_true: Vec<Predicate>,
        always_false: Vec<Predicate>,
    ) {
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    field.into(),
                ])
                .build()
                .unwrap(),
        );

        let cases = always_true
            .into_iter()
            .map(|predicate| (predicate, BoundPredicate::AlwaysTrue))
            .chain(
                always_false
                    .into_iter()
                    .map(|predicate| (predicate, BoundPredicate::AlwaysFalse)),
            );
        for (predicate, expected) in cases {
            let message = predicate.to_string();
            let residual = residual_for_file_with_field_1(&schema, predicate, None);
            assert_eq!(residual, expected, "{message}");
        }
    }

    /// Mirrors Java's `TestMetricsRowGroupFilter.testColumnNotInFileWithInitialDefault`.
    #[test]
    fn test_residual_for_missing_string_field_with_initial_default() {
        let country = || Reference::new("country");
        let string = Datum::string;
        assert_residuals_for_missing_field_with_initial_default(
            NestedField::optional(99, "country", Type::Primitive(PrimitiveType::String))
                .with_initial_default(Literal::string("US")),
            vec![
                country().equal_to(string("US")),
                country().is_not_null(),
                country().not_equal_to(string("CA")),
                country().is_in([string("US"), string("MX")]),
                country().is_not_in([string("CA"), string("MX")]),
                country().greater_than_or_equal_to(string("US")),
                country().less_than(string("ZW")),
                country().starts_with(string("U")),
                country().not_starts_with(string("X")),
            ],
            vec![
                country().equal_to(string("CA")),
                country().is_null(),
                country().not_equal_to(string("US")),
                country().is_in([string("CA"), string("MX")]),
                country().is_not_in([string("US"), string("MX")]),
                country().less_than(string("AD")),
                country().greater_than(string("US")),
                country().starts_with(string("X")),
                country().not_starts_with(string("U")),
            ],
        );
    }

    /// Mirrors Java's `TestMetricsRowGroupFilter.testDoubleColumnNotInFileWithInitialDefault`.
    #[test]
    fn test_residual_for_missing_double_field_with_initial_default() {
        assert_residuals_for_missing_field_with_initial_default(
            NestedField::optional(101, "measurement", Type::Primitive(PrimitiveType::Double))
                .with_initial_default(Literal::double(12.5)),
            vec![Reference::new("measurement").is_not_nan()],
            vec![Reference::new("measurement").is_nan()],
        );
    }

    /// Covers which value a leaf is evaluated against, and which leaves are kept.
    #[test]
    fn test_residual_for_missing_fields() {
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "a", Type::Primitive(PrimitiveType::Long))
                        .with_initial_default(Literal::long(5))
                        .into(),
                    NestedField::optional(2, "b", Type::Primitive(PrimitiveType::Long))
                        .with_initial_default(Literal::long(7))
                        .into(),
                    NestedField::optional(4, "d", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::optional(5, "p", Type::Primitive(PrimitiveType::Long))
                        .with_initial_default(Literal::long(7))
                        .into(),
                    NestedField::optional(6, "q", Type::Primitive(PrimitiveType::Long))
                        .with_initial_default(Literal::long(7))
                        .into(),
                    NestedField::optional(
                        7,
                        "s",
                        Type::Struct(StructType::new(vec![
                            NestedField::optional(8, "x", Type::Primitive(PrimitiveType::Long))
                                .with_initial_default(Literal::long(7))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let partition_spec = PartitionSpec::builder(schema.clone())
            .add_partition_field("a", "a", Transform::Identity)
            .unwrap()
            .add_partition_field("p", "p", Transform::Identity)
            .unwrap()
            .add_partition_field("q", "q_bucket", Transform::Bucket(4))
            .unwrap()
            .build()
            .unwrap();
        let partition = Struct::from_iter([
            Some(Literal::long(100)),
            Some(Literal::long(9)),
            Some(Literal::int(2)),
        ]);

        let bind = |predicate: Predicate| predicate.bind(schema.clone(), true).unwrap();
        let cases = [
            (
                "p = 9 uses the identity partition value over the initial-default",
                Reference::new("p").equal_to(Datum::long(9)),
                BoundPredicate::AlwaysTrue,
            ),
            (
                "p = 7",
                Reference::new("p").equal_to(Datum::long(7)),
                BoundPredicate::AlwaysFalse,
            ),
            (
                "q = 7 ignores the bucket partition value",
                Reference::new("q").equal_to(Datum::long(7)),
                BoundPredicate::AlwaysTrue,
            ),
            (
                "a = 3 reads the file despite a partition value and initial-default",
                Reference::new("a").equal_to(Datum::long(3)),
                bind(Reference::new("a").equal_to(Datum::long(3))),
            ),
            (
                "d IS NULL has no value to apply",
                Reference::new("d").is_null(),
                bind(Reference::new("d").is_null()),
            ),
            (
                "s.x = 7 is nested",
                Reference::new("s.x").equal_to(Datum::long(7)),
                bind(Reference::new("s.x").equal_to(Datum::long(7))),
            ),
            (
                "NOT (b = 7)",
                !Reference::new("b").equal_to(Datum::long(7)),
                BoundPredicate::AlwaysFalse,
            ),
            (
                "a > 0 AND b = 8",
                Reference::new("a")
                    .greater_than(Datum::long(0))
                    .and(Reference::new("b").equal_to(Datum::long(8))),
                BoundPredicate::AlwaysFalse,
            ),
            (
                "b = 7 AND a > 0",
                Reference::new("b")
                    .equal_to(Datum::long(7))
                    .and(Reference::new("a").greater_than(Datum::long(0))),
                bind(Reference::new("a").greater_than(Datum::long(0))),
            ),
            (
                "b = 7 OR d = 1",
                Reference::new("b")
                    .equal_to(Datum::long(7))
                    .or(Reference::new("d").equal_to(Datum::long(1))),
                BoundPredicate::AlwaysTrue,
            ),
            (
                "d = 1 OR b = 8",
                Reference::new("d")
                    .equal_to(Datum::long(1))
                    .or(Reference::new("b").equal_to(Datum::long(8))),
                bind(Reference::new("d").equal_to(Datum::long(1))),
            ),
            (
                "(a > 0 AND d IS NULL) OR b = 8 keeps the AND",
                Reference::new("a")
                    .greater_than(Datum::long(0))
                    .and(Reference::new("d").is_null())
                    .or(Reference::new("b").equal_to(Datum::long(8))),
                bind(
                    Reference::new("a")
                        .greater_than(Datum::long(0))
                        .and(Reference::new("d").is_null()),
                ),
            ),
            (
                "the keep predicate of an equality delete on b = 7 drops every row",
                Reference::new("b")
                    .is_null()
                    .or(Reference::new("b").not_equal_to(Datum::long(7))),
                BoundPredicate::AlwaysFalse,
            ),
            (
                "the keep predicate of an equality delete on b = 5 keeps every row",
                Reference::new("b")
                    .is_null()
                    .or(Reference::new("b").not_equal_to(Datum::long(5))),
                BoundPredicate::AlwaysTrue,
            ),
        ];

        for (name, predicate, expected) in cases {
            let residual = residual_for_file_with_field_1(
                &schema,
                predicate,
                Some((&partition_spec, &partition)),
            );
            assert_eq!(residual, expected, "{name}");
        }
    }

    /// A literal that does not fit the column type fails the predicate instead of becoming null.
    #[test]
    fn test_predicate_converter_rejects_lossy_literal_cast() {
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "x", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );
        // An `int` batch that was not converted to the table's `long`.
        let column = Arc::new(Int32Array::from(vec![1])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("x", column)]).unwrap();
        let result = apply_predicate_to_batch(
            Reference::new("x").less_than(Datum::long(i64::from(i32::MAX) + 1)),
            schema,
            "message schema { required int32 x = 1; }",
            batch,
        );
        assert!(matches!(result, Err(ArrowError::CastError(_))));
    }
}
