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

//! Predicate-driven row filtering for `ArrowReader`: constructing Arrow `RowFilter`s
//! from Iceberg predicates, row-group selection based on column statistics, and
//! row-selection via the Parquet page index. Also includes byte-range row-group
//! filtering used for file splitting.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_array::{BooleanArray, RecordBatch};
use arrow_schema::{ArrowError, SchemaRef as ArrowSchemaRef};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowPredicate, ArrowPredicateFn, RowSelection};
use parquet::basic::{ConvertedType, LogicalType, TimeUnit};
use parquet::file::metadata::ParquetMetaData;
use parquet::schema::types::SchemaDescriptor;

use super::predicate_visitor::{field_path, project_column};
use super::{ArrowReader, CollectFieldIdVisitor, PredicateConverter};
use crate::arrow::arrow_primitive_to_literal;
use crate::arrow::caching_delete_file_loader::{EqDeleteKey, EqDeleteSet};
use crate::arrow::record_batch_transformer::{RecordBatchTransformerBuilder, constants_map};
use crate::error::{Result, invalid_data};
use crate::expr::BoundPredicate;
use crate::expr::visitors::bound_predicate_visitor::visit;
use crate::expr::visitors::page_index_evaluator::PageIndexEvaluator;
use crate::expr::visitors::row_group_metrics_evaluator::RowGroupMetricsEvaluator;
use crate::spec::{
    Datum, Literal, NestedFieldRef, PartitionSpec, PrimitiveType, Schema, Struct, Type,
    prune_columns,
};
use crate::{Error, ErrorKind};

impl ArrowReader {
    /// Builds the Arrow row-filter predicate for a bound scan predicate.
    pub(super) fn build_scan_predicate(
        predicates: &BoundPredicate,
        parquet_schema: &SchemaDescriptor,
        field_id_map: &HashMap<i32, usize>,
        snapshot_schema: &Schema,
    ) -> Result<Box<dyn ArrowPredicate>> {
        let mut collector = CollectFieldIdVisitor {
            field_ids: HashSet::default(),
        };
        visit(&mut collector, predicates)?;
        let iceberg_field_ids = collector.field_ids();

        // Collect Parquet column indices from field ids, keeping each column's field id.
        // If the field id is not found in Parquet schema, it will be ignored due to schema evolution.
        let mut columns = Vec::with_capacity(iceberg_field_ids.len());
        columns.extend(
            iceberg_field_ids
                .iter()
                .filter_map(|field_id| field_id_map.get(field_id).map(|&idx| (idx, *field_id))),
        );
        // Leaf order is the filter batch's column order, so the transformer below passes the
        // batch through unchanged when no column needs converting.
        columns.sort_unstable();
        let (column_indices, field_ids): (Vec<_>, Vec<_>) = columns.into_iter().unzip();

        // Predicates are bound to the table schema, so convert the filter columns to it, as the
        // reader does for its output (e.g. `int` read as `long`).
        let filter_schema = filter_schema(snapshot_schema, &field_ids)?;

        // The converter that converts `BoundPredicates` to `ArrowPredicates`
        let mut converter = PredicateConverter {
            schema: &filter_schema,
            column_map: field_id_map,
            column_indices: &column_indices,
        };

        // After collecting required leaf column indices used in the predicate,
        // creates the projection mask for the Arrow predicates.
        let projection_mask = ProjectionMask::leaves(parquet_schema, column_indices.clone());
        let mut predicate_func = visit(&mut converter, predicates)?;
        let root_ids: Vec<i32> = filter_schema
            .as_struct()
            .fields()
            .iter()
            .map(|f| f.id)
            .collect();
        let mut transformer =
            RecordBatchTransformerBuilder::new(Arc::new(filter_schema), &root_ids).build();
        let arrow_predicate = ArrowPredicateFn::new(projection_mask, move |batch| {
            let batch = transformer
                .process_record_batch(batch)
                .map_err(|err| ArrowError::ExternalError(Box::new(err)))?;
            predicate_func(batch)
        });
        Ok(Box::new(arrow_predicate))
    }

    /// Builds one Arrow row-filter predicate per equality-delete set. The predicate is based
    /// on a hash-set lookup (see `EqDeleteSet`). It keeps a row unless its key tuple is present
    /// in that set. A row is deleted when it matches any set (the predicates are AND-ed by the `RowFilter`).
    ///
    /// A key column the data file does not store reads as the value projection gives it (see
    /// [`missing_field_values`]), the same for every row of the file.
    pub(super) fn build_equality_delete_predicates(
        sets: &[Arc<EqDeleteSet>],
        parquet_schema: &SchemaDescriptor,
        arrow_schema: &ArrowSchemaRef,
        use_position_fallback: bool,
        schema: &Schema,
        partition_spec: Option<&PartitionSpec>,
        partition: Option<&Struct>,
    ) -> Result<Vec<Box<dyn ArrowPredicate>>> {
        let field_id_map =
            Self::resolve_field_id_map(parquet_schema, arrow_schema, use_position_fallback)?;

        let missing_field_ids: HashSet<i32> = sets
            .iter()
            .flat_map(|set| set.fields.iter().map(|(_, id, _)| *id))
            .filter(|id| !field_id_map.contains_key(id))
            .collect();
        let missing_values =
            missing_field_values(&missing_field_ids, schema, partition_spec, partition)?;

        let mut predicates: Vec<Box<dyn ArrowPredicate>> = Vec::new();
        for set in sets {
            if set.is_empty() {
                continue;
            }

            // Parquet leaf index for each key column, in `fields` order; a column dropped
            // from this file by schema evolution has no entry.
            let leaf_indices: Vec<Option<usize>> = set
                .fields
                .iter()
                .map(|(_, id, _)| field_id_map.get(id).copied())
                .collect();

            // The probe key with the value of every column this file does not store filled in.
            // Columns the file stores stay `None` here and are set per row.
            let constant_key = EqDeleteKey(
                set.fields
                    .iter()
                    .zip(&leaf_indices)
                    .map(|((_, id, _), leaf)| match leaf {
                        Some(_) => None,
                        None => missing_values.get(id).cloned(),
                    })
                    .collect(),
            );

            // The key columns this file stores, in leaf order (the filter batch's column order).
            let mut stored: Vec<(usize, i32)> = set
                .fields
                .iter()
                .zip(&leaf_indices)
                .filter_map(|((_, id, _), leaf)| leaf.map(|leaf| (leaf, *id)))
                .collect();
            stored.sort_unstable();
            let (column_indices, stored_ids): (Vec<usize>, Vec<i32>) = stored.into_iter().unzip();
            let projection_mask = ProjectionMask::leaves(parquet_schema, column_indices.clone());

            // Every key column is missing, so every row has the same key and one lookup
            // decides the whole file: drop all rows on a match, otherwise skip the predicate.
            // `ProjectionMask::leaves(schema, [])` still yields a zero-column batch with the
            // correct row count.
            if column_indices.is_empty() {
                if set.keys.contains(&constant_key) {
                    predicates.push(Box::new(ArrowPredicateFn::new(
                        projection_mask,
                        |batch: RecordBatch| Ok(BooleanArray::from(vec![false; batch.num_rows()])),
                    )));
                }
                continue;
            }

            // The delete keys were read in the table schema's types, so the probe converts the
            // key columns to it the same way.
            let filter_schema = filter_schema(schema, &stored_ids)?;

            // Where each key column is in the filter batch: its names from the top-level field
            // down. A field inside a struct reads as null where the struct is null, in the data
            // and in the delete file.
            let batch_paths: Vec<Option<Vec<String>>> = set
                .fields
                .iter()
                .zip(&leaf_indices)
                .map(|((name, id, _), leaf)| {
                    leaf.map(|_| {
                        field_path(filter_schema.as_struct().fields(), *id).ok_or_else(|| {
                            invalid_data!(
                                "Equality delete key column `{name}` is not in the filter schema."
                            )
                        })
                    })
                    .transpose()
                })
                .collect::<Result<_>>()?;

            let key_types: Vec<PrimitiveType> = set
                .fields
                .iter()
                .map(|(name, _, ty)| {
                    ty.as_primitive_type().cloned().ok_or_else(|| {
                        invalid_data!(
                            "Equality delete key column `{name}` is not a primitive type."
                        )
                    })
                })
                .collect::<Result<_>>()?;
            let set = set.clone();

            let root_ids: Vec<i32> = filter_schema
                .as_struct()
                .fields()
                .iter()
                .map(|f| f.id)
                .collect();
            let mut transformer =
                RecordBatchTransformerBuilder::new(Arc::new(filter_schema), &root_ids).build();

            let predicate_func =
                move |batch: RecordBatch| -> std::result::Result<BooleanArray, ArrowError> {
                    let batch = transformer
                        .process_record_batch(batch)
                        .map_err(|err| ArrowError::ExternalError(Box::new(err)))?;
                    let num_rows = batch.num_rows();

                    let mut columns: Vec<Option<Vec<Option<Literal>>>> =
                        Vec::with_capacity(key_types.len());
                    for (i, key_type) in key_types.iter().enumerate() {
                        // A column missing from this file; its value is in `constant_key`.
                        let Some(path) = &batch_paths[i] else {
                            columns.push(None);
                            continue;
                        };
                        columns.push(Some(
                            arrow_primitive_to_literal(
                                &project_column(&batch, path)?,
                                &Type::Primitive(key_type.clone()),
                            )
                            .map_err(|e| ArrowError::ComputeError(e.to_string()))?,
                        ));
                    }

                    // One hash lookup per row.
                    let mut keep = Vec::with_capacity(num_rows);
                    let mut probe = constant_key.clone();
                    for row in 0..num_rows {
                        for (i, column) in columns.iter_mut().enumerate() {
                            let Some(column) = column else {
                                continue;
                            };
                            // we can `take` because each cell is probed once.
                            probe.0[i] = match column[row].take() {
                                Some(Literal::Primitive(primitive)) => {
                                    Some(Datum::new(key_types[i].clone(), primitive))
                                }
                                Some(other) => {
                                    return Err(ArrowError::ComputeError(format!(
                                        "equality delete key column {i} is not a primitive \
                                         literal: {other:?}"
                                    )));
                                }
                                None => None,
                            };
                        }
                        keep.push(!set.keys.contains(&probe));
                    }
                    Ok(BooleanArray::from(keep))
                };

            predicates.push(Box::new(ArrowPredicateFn::new(
                projection_mask,
                predicate_func,
            )));
        }

        Ok(predicates)
    }

    /// Whether one of these columns holds a timestamp in another unit than the table's, as a
    /// file that a migration registered may. Its statistics, page index and bloom filters are
    /// numbers in the file's unit, which a predicate in the table's cannot be compared with.
    pub(super) fn filters_timestamp_in_other_unit(
        field_ids: &HashSet<i32>,
        field_id_map: &HashMap<i32, usize>,
        parquet_schema: &SchemaDescriptor,
        schema: &Schema,
    ) -> bool {
        field_ids.iter().any(|id| {
            let Some(column) = field_id_map.get(id).map(|&idx| parquet_schema.column(idx)) else {
                return false;
            };
            let stored = match (column.logical_type_ref(), column.converted_type()) {
                (Some(LogicalType::Timestamp(timestamp)), _) => timestamp.unit,
                (None, ConvertedType::TIMESTAMP_MILLIS) => TimeUnit::MILLIS,
                (None, ConvertedType::TIMESTAMP_MICROS) => TimeUnit::MICROS,
                _ => return false,
            };
            let table = match schema
                .field_by_id(*id)
                .map(|field| field.field_type.as_ref())
            {
                Some(Type::Primitive(
                    PrimitiveType::TimestampNs | PrimitiveType::TimestamptzNs,
                )) => TimeUnit::NANOS,
                _ => TimeUnit::MICROS,
            };
            stored != table
        })
    }

    pub(super) fn get_selected_row_group_indices(
        predicate: &BoundPredicate,
        parquet_metadata: &Arc<ParquetMetaData>,
        field_id_map: &HashMap<i32, usize>,
        snapshot_schema: &Schema,
        candidate_row_groups: &[usize],
    ) -> Result<Vec<usize>> {
        let row_groups_metadata = parquet_metadata.row_groups();
        let mut results = Vec::with_capacity(candidate_row_groups.len());

        for &idx in candidate_row_groups {
            let row_group_metadata = row_groups_metadata.get(idx).ok_or_else(|| {
                Error::new(
                    ErrorKind::DataInvalid,
                    format!(
                        "row group index {idx} out of range ({} row groups)",
                        row_groups_metadata.len()
                    ),
                )
            })?;
            if RowGroupMetricsEvaluator::eval(
                predicate,
                row_group_metadata,
                field_id_map,
                snapshot_schema,
            )? {
                results.push(idx);
            }
        }

        Ok(results)
    }

    /// Computes a [`RowSelection`] by evaluating the filter predicate against
    /// the Parquet page index (column index + offset index).
    ///
    /// Returns `Ok(None)` when the Parquet file lacks column or offset index
    /// metadata (common with older files written before page indexes became
    /// standard). In that case page-level pruning is simply skipped; row-group
    /// filtering and the Arrow row filter still apply the predicate.
    ///
    /// `Ok(Some(empty))` case means that all rows were filtered by the predicate - returning zero rows
    pub(super) fn get_row_selection_for_filter_predicate(
        predicate: &BoundPredicate,
        parquet_metadata: &Arc<ParquetMetaData>,
        selected_row_groups: &Option<Vec<usize>>,
        field_id_map: &HashMap<i32, usize>,
        snapshot_schema: &Schema,
    ) -> Result<Option<RowSelection>> {
        let Some(page_index) = parquet_metadata.page_index() else {
            tracing::debug!("PageIndex was absent while reading this file");
            return Ok(None);
        };

        if !page_index.has_column_indexes() {
            tracing::debug!("ColumnIndex was absent while reading this file");
            return Ok(None);
        }

        if !page_index.has_offset_indexes() {
            tracing::debug!("OffsetIndex was absent while reading this file");
            return Ok(None);
        }

        // If all row groups were filtered out, return an empty RowSelection (select no rows)
        //
        if let Some(selected_row_groups) = selected_row_groups
            && selected_row_groups.is_empty()
        {
            return Ok(Some(RowSelection::from(Vec::new())));
        }

        let mut selected_row_groups_idx = 0;

        let mut results = Vec::new();
        for (idx, row_group_metadata) in parquet_metadata.row_groups().iter().enumerate() {
            if let Some(selected_row_groups) = selected_row_groups {
                // skip row groups that aren't present in selected_row_groups
                if idx == selected_row_groups[selected_row_groups_idx] {
                    selected_row_groups_idx += 1;
                } else {
                    continue;
                }
            }

            let selections_for_page = PageIndexEvaluator::eval(
                predicate,
                &parquet_metadata.page_index_for_row_group(idx),
                row_group_metadata,
                field_id_map,
                snapshot_schema,
            )?;

            results.push(selections_for_page);

            if let Some(selected_row_groups) = selected_row_groups
                && selected_row_groups_idx == selected_row_groups.len()
            {
                break;
            }
        }

        Ok(Some(
            results.into_iter().flatten().collect::<Vec<_>>().into(),
        ))
    }

    /// Filters row groups by byte range to support Iceberg's file splitting.
    ///
    /// Engines split a data file into multiple scan tasks, each covering a byte range
    /// `[start, start+length)`. Normally Iceberg planning aligns these splits to row group
    /// boundaries using the data file's `split_offsets` metadata, so a task's range never
    /// bisects a row group. But when `split_offsets` is missing (e.g. a manually written or
    /// non-conforming file), planning falls back to tiling the file at the requested split
    /// size, and a task's range can land in the middle of a row group.
    ///
    /// A row group must be read by exactly one task, otherwise its rows are duplicated. We
    /// assign ownership by the row group's midpoint: a task owns a row group only if its range
    /// contains that midpoint. Because the tasks tile the file contiguously and disjointly,
    /// each midpoint falls in exactly one task. This matches parquet-mr's `BlockMetaData`
    /// midpoint semantics. For a whole-file task (`start=0, length=fileSize`, as iceberg-rust's
    /// own planner emits) every midpoint lies in range, so all row groups are selected.
    pub(super) fn filter_row_groups_by_byte_range(
        parquet_metadata: &Arc<ParquetMetaData>,
        start: u64,
        length: u64,
    ) -> Result<Vec<usize>> {
        let row_groups = parquet_metadata.row_groups();
        let mut selected = Vec::new();
        let end = start + length;

        // Row groups are stored sequentially after the 4-byte magic header.
        let mut current_byte_offset = 4u64;

        for (idx, row_group) in row_groups.iter().enumerate() {
            let row_group_size = row_group.compressed_size() as u64;
            let row_group_midpoint = current_byte_offset + row_group_size / 2;

            // Half-open ownership: a midpoint on a task boundary belongs to the upper task,
            // so exactly one task ever claims a given row group.
            if start <= row_group_midpoint && row_group_midpoint < end {
                selected.push(idx);
            }

            current_byte_offset += row_group_size;
        }

        Ok(selected)
    }
}

/// Returns the value each top-level field in `field_ids` reads as in a data file that does not
/// store it, per the spec's column projection rules: the identity partition value, otherwise the
/// field's `initial-default`. Fields with neither read as null and are left out. Nested fields are
/// left out too, because a nested field also reads as null in any row where an ancestor struct is
/// null.
pub(super) fn missing_field_values(
    field_ids: &HashSet<i32>,
    schema: &Schema,
    partition_spec: Option<&PartitionSpec>,
    partition: Option<&Struct>,
) -> Result<HashMap<i32, Datum>> {
    if field_ids.is_empty() {
        return Ok(HashMap::new());
    }

    let partition_constants = match (partition_spec, partition) {
        (Some(spec), Some(data)) => constants_map(spec, data, schema)?,
        _ => HashMap::new(),
    };

    let mut values = HashMap::new();
    for field in schema.as_struct().fields() {
        if !field_ids.contains(&field.id) {
            continue;
        }
        if let Some(datum) = partition_constants.get(&field.id) {
            values.insert(field.id, datum.clone());
            continue;
        }
        let Some(default) = &field.initial_default else {
            continue;
        };
        let (Type::Primitive(ty), Literal::Primitive(value)) = (&*field.field_type, default) else {
            return Err(Error::new(
                ErrorKind::DataInvalid,
                format!(
                    "Field {} has a non-primitive initial-default: {default:?}",
                    field.id
                ),
            ));
        };
        values.insert(field.id, Datum::new(ty.clone(), value.clone()));
    }
    Ok(values)
}

/// The top-level fields holding `leaf_ids`, pruned to those leaves, in leaf order (the filter
/// batch's column order). Only these fields are converted, so the transformer's per-file setup
/// does not grow with the table's width. Fails for a leaf that is not in `snapshot_schema`,
/// because skipping it would shift the columns the predicate reads.
fn filter_schema(snapshot_schema: &Schema, leaf_ids: &[i32]) -> Result<Schema> {
    let mut roots: Vec<NestedFieldRef> = Vec::with_capacity(leaf_ids.len());
    for &id in leaf_ids {
        let accessor = snapshot_schema
            .accessor_by_field_id(id)
            .ok_or_else(|| invalid_data!("Predicate field id {id} is not in the scan schema"))?;
        let root = &snapshot_schema.as_struct().fields()[accessor.position()];
        if !roots.iter().any(|r| r.id == root.id) {
            roots.push(Arc::clone(root));
        }
    }
    let roots = Schema::builder().with_fields(roots).build()?;
    let Type::Struct(pruned) = prune_columns(&roots, leaf_ids.iter().copied(), false)? else {
        unreachable!("prune_columns returns a struct");
    };
    Schema::builder()
        .with_fields(pruned.fields().to_vec())
        .build()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::Int64Type;
    use arrow_array::{
        ArrayRef, Date32Array, Decimal128Array, FixedSizeBinaryArray, Float32Array, Float64Array,
        Int16Array, Int32Array, Int64Array, RecordBatch, StringArray, Time64MicrosecondArray,
        TimestampMicrosecondArray,
    };
    use arrow_schema::extension::Uuid as UuidExtensionType;
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use futures::TryStreamExt;
    use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
    use parquet::basic::Compression;
    use parquet::file::metadata::page_index::PageIndexProvider;
    use parquet::file::metadata::{FileMetaData, ParquetMetaData, ParquetMetaDataBuilder};
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use parquet::schema::parser::parse_message_type;
    use parquet::schema::types::SchemaDescriptor;
    use tempfile::TempDir;

    use super::filter_schema;
    use crate::Runtime;
    use crate::arrow::{
        ArrowReader, ArrowReaderBuilder, ArrowReaderOptions as ReaderOptions, ParquetReadOptions,
    };
    use crate::expr::{Bind, BoundPredicate, Predicate, Reference};
    use crate::io::FileIO;
    use crate::scan::{FileScanTask, FileScanTaskDeleteFile, FileScanTaskStream};
    use crate::spec::{
        DataContentType, DataFileFormat, Datum, Literal, NestedField, NestedFieldRef,
        PartitionSpec, PrimitiveType, Schema, SchemaRef, Struct, StructType, Transform, Type,
    };

    async fn test_perform_read(
        predicate: Predicate,
        schema: SchemaRef,
        table_location: String,
        reader: ArrowReader,
    ) -> Vec<Option<String>> {
        let tasks = {
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(
                    std::fs::metadata(format!("{table_location}/1.parquet"))
                        .unwrap()
                        .len(),
                )
                .with_start(0)
                .with_length(0)
                .with_data_file_path(format!("{table_location}/1.parquet"))
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1])
                .with_predicate(Some(predicate.bind(schema, true).unwrap()))
                .with_case_sensitive(false)
                .build()
                .unwrap();
            Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream
        };

        let result = reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        result[0].columns()[0]
            .as_string_opt::<i32>()
            .unwrap()
            .iter()
            .map(|v| v.map(ToOwned::to_owned))
            .collect::<Vec<_>>()
    }

    fn setup_kleene_logic(
        data_for_col_a: Vec<Option<String>>,
        col_a_type: DataType,
    ) -> (FileIO, SchemaRef, String, TempDir) {
        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::optional(1, "a", Type::Primitive(PrimitiveType::String)).into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("a", col_a_type.clone(), true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();

        let file_io = FileIO::new_with_fs();

        let col = arrow_cast::cast(&StringArray::from(data_for_col_a), &col_a_type).unwrap();

        let to_write = RecordBatch::try_new(arrow_schema.clone(), vec![col]).unwrap();

        // Write the Parquet files
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        let file = File::create(format!("{table_location}/1.parquet")).unwrap();
        let mut writer =
            ArrowWriter::try_new(file, to_write.schema(), Some(props.clone())).unwrap();

        writer.write(&to_write).expect("Writing batch");

        // writer must be closed to write footer
        writer.close().unwrap();

        (file_io, schema, table_location, tmp_dir)
    }

    #[tokio::test]
    async fn test_kleene_logic_or_behaviour() {
        // a IS NULL OR a = 'foo'
        let predicate = Reference::new("a")
            .is_null()
            .or(Reference::new("a").equal_to(Datum::string("foo")));

        // Table data: [NULL, "foo", "bar"]
        let data_for_col_a = vec![None, Some("foo".to_string()), Some("bar".to_string())];

        // Expected: [NULL, "foo"].
        let expected = vec![None, Some("foo".to_string())];

        let (file_io, schema, table_location, _temp_dir) =
            setup_kleene_logic(data_for_col_a, DataType::Utf8);
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        let result_data = test_perform_read(predicate, schema, table_location, reader).await;

        assert_eq!(result_data, expected);
    }

    #[tokio::test]
    async fn test_kleene_logic_and_behaviour() {
        // a IS NOT NULL AND a != 'foo'
        let predicate = Reference::new("a")
            .is_not_null()
            .and(Reference::new("a").not_equal_to(Datum::string("foo")));

        // Table data: [NULL, "foo", "bar"]
        let data_for_col_a = vec![None, Some("foo".to_string()), Some("bar".to_string())];

        // Expected: ["bar"].
        let expected = vec![Some("bar".to_string())];

        let (file_io, schema, table_location, _temp_dir) =
            setup_kleene_logic(data_for_col_a, DataType::Utf8);
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        let result_data = test_perform_read(predicate, schema, table_location, reader).await;

        assert_eq!(result_data, expected);
    }

    #[tokio::test]
    async fn test_time_column_row_filter() {
        let tmp = TempDir::new().unwrap();
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(2, "v", Type::Primitive(PrimitiveType::Time)).into(),
                ])
                .build()
                .unwrap(),
        );
        let file_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            field_with_id(
                "v",
                DataType::Time64(arrow_schema::TimeUnit::Microsecond),
                2,
            )
            .with_nullable(true),
        ]));
        let batch = RecordBatch::try_new(file_schema.clone(), vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Time64MicrosecondArray::from(vec![
                None,
                Some(0),
                Some(3_600_000_000),
                Some(3_600_000_001),
                Some(86_399_999_999),
            ])),
        ])
        .unwrap();
        let path = format!("{}/time.parquet", tmp.path().display());
        write_row_groups(&path, file_schema, vec![batch], false);
        let result_schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let reference = Reference::new("v");
        let time = Datum::time_micros(3_600_000_001).unwrap();
        let times = [Datum::time_micros(0).unwrap(), time.clone()];
        for (predicate, ids) in [
            (reference.clone().less_than(time), vec![2, 3]),
            (reference.clone().is_in(times.clone()), vec![2, 4]),
            (reference.is_not_in(times), vec![3, 5]),
        ] {
            let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
            let (batches, _) = read_once(
                reader,
                &path,
                schema.clone(),
                vec![1],
                predicate.clone(),
                None,
                vec![],
            )
            .await;
            let actual = arrow_select::concat::concat_batches(&result_schema, &batches).unwrap();
            let expected =
                RecordBatch::try_new(result_schema.clone(), vec![Arc::new(Int32Array::from(ids))])
                    .unwrap();
            assert_eq!(actual, expected, "{predicate}");
        }
    }

    #[tokio::test]
    async fn test_predicate_cast_literal() {
        let predicates = vec![
            // a == 'foo'
            (Reference::new("a").equal_to(Datum::string("foo")), vec![
                Some("foo".to_string()),
            ]),
            // a != 'foo'
            (
                Reference::new("a").not_equal_to(Datum::string("foo")),
                vec![Some("bar".to_string())],
            ),
            // STARTS_WITH(a, 'foo')
            (Reference::new("a").starts_with(Datum::string("f")), vec![
                Some("foo".to_string()),
            ]),
            // NOT STARTS_WITH(a, 'foo')
            (
                Reference::new("a").not_starts_with(Datum::string("f")),
                vec![Some("bar".to_string())],
            ),
            // a < 'foo'
            (Reference::new("a").less_than(Datum::string("foo")), vec![
                Some("bar".to_string()),
            ]),
            // a <= 'foo'
            (
                Reference::new("a").less_than_or_equal_to(Datum::string("foo")),
                vec![Some("foo".to_string()), Some("bar".to_string())],
            ),
            // a > 'foo'
            (
                Reference::new("a").greater_than(Datum::string("bar")),
                vec![Some("foo".to_string())],
            ),
            // a >= 'foo'
            (
                Reference::new("a").greater_than_or_equal_to(Datum::string("foo")),
                vec![Some("foo".to_string())],
            ),
            // a IN ('foo', 'bar')
            (
                Reference::new("a").is_in([Datum::string("foo"), Datum::string("baz")]),
                vec![Some("foo".to_string())],
            ),
            // a NOT IN ('foo', 'bar')
            (
                Reference::new("a").is_not_in([Datum::string("foo"), Datum::string("baz")]),
                vec![Some("bar".to_string())],
            ),
        ];

        // Table data: ["foo", "bar"]
        let data_for_col_a = vec![Some("foo".to_string()), Some("bar".to_string())];

        let (file_io, schema, table_location, _temp_dir) =
            setup_kleene_logic(data_for_col_a, DataType::LargeUtf8);
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        for (predicate, expected) in predicates {
            println!("testing predicate {predicate}");
            let result_data = test_perform_read(
                predicate.clone(),
                schema.clone(),
                table_location.clone(),
                reader.clone(),
            )
            .await;

            assert_eq!(result_data, expected, "predicate={predicate}");
        }
    }

    #[tokio::test]
    async fn set_filters_on_dictionary_strings() {
        let values = vec![
            Some("hit".into()),
            None,
            Some("miss".into()),
            Some("hit".into()),
        ];
        let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let (io, schema, location, _dir) = setup_kleene_logic(values, dictionary);
        let reader = ArrowReaderBuilder::new(io, Runtime::current()).build();
        let literals = ["hit", "one", "two", "three"].map(Datum::string);
        let column = Reference::new("a");
        for (predicate, expected) in [
            (column.clone().is_in(literals.clone()), vec![
                Some(
                    "hit".to_owned()
                );
                2
            ]),
            (column.is_not_in(literals), vec![Some("miss".to_owned())]),
        ] {
            let actual =
                test_perform_read(predicate, schema.clone(), location.clone(), reader.clone())
                    .await;
            assert_eq!(actual, expected);
        }
    }

    /// Writes `column` as field 1, with and without a field id, reads it back as `iceberg_type`
    /// under `predicate`, and checks the values that survive (`None` when no row does).
    async fn assert_promoted_reads(
        column: ArrayRef,
        iceberg_type: PrimitiveType,
        predicate: Predicate,
        expected: Option<ArrayRef>,
    ) {
        let tmp = TempDir::new().unwrap();
        let schema = value_schema(Type::Primitive(iceberg_type));
        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
        for with_field_id in [true, false] {
            // Without a field id, the reader assigns one by position.
            let path = format!("{}/{with_field_id}.parquet", tmp.path().to_str().unwrap());
            let field = if with_field_id {
                field_with_id("v", column.data_type().clone(), 1)
            } else {
                Field::new("v", column.data_type().clone(), false)
            };
            let arrow_schema = Arc::new(ArrowSchema::new(vec![field]));
            let batch = RecordBatch::try_new(arrow_schema.clone(), vec![column.clone()]).unwrap();
            write_row_groups(&path, arrow_schema, vec![batch], false);

            let (batches, _) = read_once(
                reader.clone(),
                &path,
                schema.clone(),
                vec![1],
                predicate.clone(),
                None,
                vec![],
            )
            .await;
            let actual = collapse(&batches).map(|batch| Arc::clone(batch.column(0)));
            assert_eq!(
                actual, expected,
                "{predicate}, with_field_id = {with_field_id}"
            );
        }
    }

    /// The filter schema holds each filter leaf's top-level field, pruned to the filter leaves,
    /// in leaf order. A leaf missing from the schema fails.
    #[test]
    fn test_filter_schema_prunes_nested_roots() {
        let person = |fields: Vec<NestedFieldRef>| {
            NestedField::required(2, "person", Type::Struct(StructType::new(fields))).into()
        };
        let n = || NestedField::required(3, "n", Type::Primitive(PrimitiveType::Long)).into();
        let m = || NestedField::optional(4, "m", Type::Primitive(PrimitiveType::Int)).into();
        let id = || NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into();
        let schema = Schema::builder()
            .with_fields(vec![id(), person(vec![n(), m()])])
            .build()
            .unwrap();

        for (leaf_ids, expected_fields) in [
            (vec![3], vec![person(vec![n()])]),
            (vec![4, 1, 3], vec![person(vec![n(), m()]), id()]),
            (vec![], vec![]),
        ] {
            let filter_schema = filter_schema(&schema, &leaf_ids).unwrap();
            assert_eq!(
                filter_schema.as_struct().fields(),
                expected_fields,
                "{leaf_ids:?}"
            );
        }
        assert!(filter_schema(&schema, &[3, 9]).is_err());
    }

    /// A file written before a type promotion keeps the old physical type, so the row
    /// filter must compare its values promoted to the table type.
    #[tokio::test]
    async fn test_predicate_on_promoted_column() {
        let v = || Reference::new("v");
        // The literal is out of `int` range.
        assert_promoted_reads(
            Arc::new(Int32Array::from(vec![1, 2])),
            PrimitiveType::Long,
            v().less_than(Datum::long(i64::from(i32::MAX) + 1)),
            Some(Arc::new(Int64Array::from(vec![1, 2]))),
        )
        .await;
        // 0.1f32 promotes to a double slightly above 0.1, so it no longer equals 0.1.
        assert_promoted_reads(
            Arc::new(Float32Array::from(vec![0.1])),
            PrimitiveType::Double,
            v().equal_to(Datum::double(0.1)),
            None,
        )
        .await;
        // 2024-01-01 promotes to midnight, which is before noon on that day.
        assert_promoted_reads(
            Arc::new(Date32Array::from(vec![19723])),
            PrimitiveType::Timestamp,
            v().less_than(Datum::timestamp_from_str("2024-01-01T12:00:00").unwrap()),
            Some(Arc::new(TimestampMicrosecondArray::from(vec![
                1_704_067_200_000_000,
            ]))),
        )
        .await;
    }

    /// Verifies that file splits respect byte ranges and only read specific row groups.
    #[tokio::test]
    async fn test_file_splits_respect_byte_ranges() {
        use arrow_array::Int32Array;
        use parquet::file::reader::{FileReader, SerializedFileReader};

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/multi_row_group.parquet");

        // Force each batch into its own row group for testing byte range filtering.
        let batch1 = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(
            (0..100).collect::<Vec<i32>>(),
        ))])
        .unwrap();
        let batch2 = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(
            (100..200).collect::<Vec<i32>>(),
        ))])
        .unwrap();
        let batch3 = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(
            (200..300).collect::<Vec<i32>>(),
        ))])
        .unwrap();

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(100))
            .build();

        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), Some(props)).unwrap();
        writer.write(&batch1).expect("Writing batch 1");
        writer.write(&batch2).expect("Writing batch 2");
        writer.write(&batch3).expect("Writing batch 3");
        writer.close().unwrap();

        // Read the file metadata to get row group byte positions
        let file = File::open(&file_path).unwrap();
        let reader = SerializedFileReader::new(file).unwrap();
        let metadata = reader.metadata();

        println!("File has {} row groups", metadata.num_row_groups());
        assert_eq!(metadata.num_row_groups(), 3, "Expected 3 row groups");

        // Get byte positions for each row group
        let row_group_0 = metadata.row_group(0);
        let row_group_1 = metadata.row_group(1);
        let row_group_2 = metadata.row_group(2);

        let rg0_start = 4u64; // Parquet files start with 4-byte magic "PAR1"
        let rg1_start = rg0_start + row_group_0.compressed_size() as u64;
        let rg2_start = rg1_start + row_group_1.compressed_size() as u64;
        let file_end = rg2_start + row_group_2.compressed_size() as u64;

        println!(
            "Row group 0: {} rows, starts at byte {}, {} bytes compressed",
            row_group_0.num_rows(),
            rg0_start,
            row_group_0.compressed_size()
        );
        println!(
            "Row group 1: {} rows, starts at byte {}, {} bytes compressed",
            row_group_1.num_rows(),
            rg1_start,
            row_group_1.compressed_size()
        );
        println!(
            "Row group 2: {} rows, starts at byte {}, {} bytes compressed",
            row_group_2.num_rows(),
            rg2_start,
            row_group_2.compressed_size()
        );

        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        // Task 1: read only the first row group
        let task1 = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&file_path).unwrap().len())
            .with_start(rg0_start)
            .with_length(row_group_0.compressed_size() as u64)
            .with_data_file_path(file_path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_record_count(Some(100))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        // Task 2: read the second and third row groups
        let task2 = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&file_path).unwrap().len())
            .with_start(rg1_start)
            .with_length(file_end - rg1_start)
            .with_data_file_path(file_path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_record_count(Some(200))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let tasks1 = Box::pin(futures::stream::iter(vec![Ok(task1)])) as FileScanTaskStream;
        let result1 = reader
            .clone()
            .read(tasks1)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        let total_rows_task1: usize = result1.iter().map(|b| b.num_rows()).sum();
        println!(
            "Task 1 (bytes {}-{}) returned {} rows",
            rg0_start,
            rg0_start + row_group_0.compressed_size() as u64,
            total_rows_task1
        );

        let tasks2 = Box::pin(futures::stream::iter(vec![Ok(task2)])) as FileScanTaskStream;
        let result2 = reader
            .read(tasks2)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        let total_rows_task2: usize = result2.iter().map(|b| b.num_rows()).sum();
        println!("Task 2 (bytes {rg1_start}-{file_end}) returned {total_rows_task2} rows");

        assert_eq!(
            total_rows_task1, 100,
            "Task 1 should read only the first row group (100 rows), but got {total_rows_task1} rows"
        );

        assert_eq!(
            total_rows_task2, 200,
            "Task 2 should read only the second+third row groups (200 rows), but got {total_rows_task2} rows"
        );

        // Verify the actual data values are correct (not just the row count)
        if total_rows_task1 > 0 {
            let first_batch = &result1[0];
            let id_col = first_batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            let first_val = id_col.value(0);
            let last_val = id_col.value(id_col.len() - 1);
            println!("Task 1 data range: {first_val} to {last_val}");

            assert_eq!(first_val, 0, "Task 1 should start with id=0");
            assert_eq!(last_val, 99, "Task 1 should end with id=99");
        }

        if total_rows_task2 > 0 {
            let first_batch = &result2[0];
            let id_col = first_batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            let first_val = id_col.value(0);
            println!("Task 2 first value: {first_val}");

            assert_eq!(first_val, 100, "Task 2 should start with id=100, not id=0");
        }

        // Combining byte-range and predicate row-group filtering should narrow the
        // split's candidates instead of evaluating and intersecting independent lists.
        // This task owns row groups 1 and 2, while the predicate can match row groups
        // 0 and 2. Only row group 2 should be read.
        let predicate = Reference::new("id")
            .less_than(Datum::int(100))
            .or(Reference::new("id").greater_than_or_equal_to(Datum::int(200)))
            .bind(schema.clone(), true)
            .unwrap();

        // Test the pruning decision directly, not just the final filtered rows.
        let parquet_metadata = Arc::new((*metadata).clone());
        let field_id_map = HashMap::from([(1, 0)]);
        for (candidates, expected) in [(vec![1, 2], vec![2]), (vec![0, 1], vec![0])] {
            let selected = ArrowReader::get_selected_row_group_indices(
                &predicate,
                &parquet_metadata,
                &field_id_map,
                schema.as_ref(),
                &candidates,
            )
            .unwrap();
            assert_eq!(selected, expected);
        }

        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&file_path).unwrap().len())
            .with_start(rg1_start)
            .with_length(file_end - rg1_start)
            .with_data_file_path(file_path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_predicate(Some(predicate))
            .with_record_count(Some(200))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_options(
                ReaderOptions::builder()
                    .with_row_group_filtering_enabled(true)
                    .build(),
            )
            .build();
        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let result = reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        let mut ids = Vec::new();
        for batch in &result {
            let id_col = batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            ids.extend((0..id_col.len()).map(|index| id_col.value(index)));
        }

        assert_eq!(ids, (200..300).collect::<Vec<_>>());
    }

    /// A single data file split into multiple sub-row-group byte ranges (as Spark/Iceberg
    /// planning produces when split-size is smaller than a row group) must still yield each
    /// row exactly once. The previous overlap-based selection let every split whose byte range
    /// touched a row group read it, duplicating rows; ownership by midpoint reads each row group
    /// from exactly one split.
    #[tokio::test]
    async fn test_sub_row_group_splits_do_not_duplicate_rows() {
        use arrow_array::Int32Array;

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/sub_split.parquet");

        // Three row groups of 100 rows each (ids 0..300).
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(100))
            .build();
        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), Some(props)).unwrap();
        for chunk in [0..100, 100..200, 200..300] {
            let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(
                Int32Array::from(chunk.collect::<Vec<i32>>()),
            )])
            .unwrap();
            writer.write(&batch).expect("Writing batch");
        }
        writer.close().unwrap();

        let file_size = std::fs::metadata(&file_path).unwrap().len();
        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        // Tile the whole file into 64-byte splits, mirroring Spark's split-size planning, and
        // read every split. A 64-byte split is far smaller than a row group, so each row group
        // is touched by several splits but must be owned (read) by exactly one.
        let mut ids = Vec::new();
        let split_size = 64u64;
        let mut start = 0u64;
        while start < file_size {
            let length = split_size.min(file_size - start);
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(file_size)
                .with_start(start)
                .with_length(length)
                .with_data_file_path(file_path.clone())
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1])
                .with_case_sensitive(false)
                .build()
                .unwrap();

            let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
            let batches = reader
                .clone()
                .read(tasks)
                .unwrap()
                .stream()
                .try_collect::<Vec<RecordBatch>>()
                .await
                .unwrap();

            for batch in &batches {
                let col = batch
                    .column(0)
                    .as_primitive::<arrow_array::types::Int32Type>();
                ids.extend(col.values().iter().copied());
            }

            start += length;
        }

        ids.sort_unstable();
        assert_eq!(
            ids,
            (0..300).collect::<Vec<i32>>(),
            "each row must be read exactly once across all splits, got {} rows",
            ids.len()
        );
    }

    /// When a split boundary lands exactly on a row group's midpoint, half-open ownership
    /// (`start <= midpoint < end`) must hand that row group to the upper split only: the lower
    /// split ends at the midpoint and so excludes it, the upper split starts at the midpoint and
    /// so claims it. Two splits meeting exactly at the middle row group's midpoint must therefore
    /// read every row once, with the middle row group going to the upper split.
    #[tokio::test]
    async fn test_split_boundary_on_row_group_midpoint() {
        use arrow_array::Int32Array;
        use parquet::file::reader::{FileReader, SerializedFileReader};

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/midpoint.parquet");

        // Three row groups of 100 rows each (ids 0..300).
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(Some(100))
            .build();
        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), Some(props)).unwrap();
        for chunk in [0..100, 100..200, 200..300] {
            let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(
                Int32Array::from(chunk.collect::<Vec<i32>>()),
            )])
            .unwrap();
            writer.write(&batch).expect("Writing batch");
        }
        writer.close().unwrap();

        // Locate the middle row group's exact midpoint. Row groups are stored back to back after
        // the 4-byte magic header.
        let metadata = SerializedFileReader::new(File::open(&file_path).unwrap())
            .unwrap()
            .metadata()
            .clone();
        assert_eq!(metadata.num_row_groups(), 3);
        let rg1_start = 4 + metadata.row_group(0).compressed_size() as u64;
        let rg1_size = metadata.row_group(1).compressed_size() as u64;
        let rg1_midpoint = rg1_start + rg1_size / 2;
        let file_end = rg1_start + rg1_size + metadata.row_group(2).compressed_size() as u64;

        let file_size = std::fs::metadata(&file_path).unwrap().len();
        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current()).build();

        // Two splits meeting exactly at rg1's midpoint. The lower split ends there, the upper
        // starts there; the middle row group must fall to the upper split alone.
        let mut per_split = Vec::new();
        for (start, end) in [(0, rg1_midpoint), (rg1_midpoint, file_end)] {
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(file_size)
                .with_start(start)
                .with_length(end - start)
                .with_data_file_path(file_path.clone())
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1])
                .with_case_sensitive(false)
                .build()
                .unwrap();

            let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
            let batches = reader
                .clone()
                .read(tasks)
                .unwrap()
                .stream()
                .try_collect::<Vec<RecordBatch>>()
                .await
                .unwrap();

            let mut ids = Vec::new();
            for batch in &batches {
                let col = batch
                    .column(0)
                    .as_primitive::<arrow_array::types::Int32Type>();
                ids.extend(col.values().iter().copied());
            }
            per_split.push(ids);
        }

        assert_eq!(
            per_split[0],
            (0..100).collect::<Vec<i32>>(),
            "lower split, ending at rg1's midpoint, must read only rg0"
        );
        assert_eq!(
            per_split[1],
            (100..300).collect::<Vec<i32>>(),
            "upper split, starting at rg1's midpoint, must read rg1 and rg2"
        );
    }

    fn int_schema() -> SchemaRef {
        Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![Arc::new(NestedField::required(
                    1,
                    "x",
                    Type::Primitive(PrimitiveType::Int),
                ))])
                .build()
                .unwrap(),
        )
    }

    fn simple_predicate(schema: SchemaRef) -> BoundPredicate {
        Reference::new("x")
            .greater_than(Datum::int(0))
            .bind(schema.clone(), false)
            .unwrap()
    }

    fn field_id_map() -> HashMap<i32, usize> {
        let mut m = HashMap::new();
        m.insert(1_i32, 0_usize);
        m
    }

    fn metadata_no_page_indexes() -> Arc<ParquetMetaData> {
        let msg_type = parse_message_type("message schema { REQUIRED INT32 x; }").unwrap();
        let schema_desc = Arc::new(SchemaDescriptor::new(Arc::new(msg_type)));
        let file_meta = FileMetaData::new(2, 0, None, None, schema_desc.clone(), None);
        Arc::new(ParquetMetaDataBuilder::new(file_meta).build())
    }

    #[derive(Debug)]
    struct TestPageIndexProvider {
        has_column_indexes: bool,
        has_offset_indexes: bool,
    }

    impl PageIndexProvider for TestPageIndexProvider {
        fn has_offset_indexes(&self) -> bool {
            self.has_offset_indexes
        }

        fn has_column_indexes(&self) -> bool {
            self.has_column_indexes
        }

        fn column_index(
            &self,
            _: usize,
            _: usize,
        ) -> Option<&parquet::file::page_index::column_index::ColumnIndexMetaData> {
            None
        }

        fn offset_index(
            &self,
            _: usize,
            _: usize,
        ) -> Option<&parquet::file::page_index::offset_index::OffsetIndexMetaData> {
            None
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn metadata_column_index_only() -> Arc<ParquetMetaData> {
        let msg_type = parse_message_type("message schema { REQUIRED INT32 x; }").unwrap();
        let schema_desc = Arc::new(SchemaDescriptor::new(Arc::new(msg_type)));
        let file_meta = FileMetaData::new(2, 0, None, None, schema_desc, None);
        Arc::new(
            ParquetMetaDataBuilder::new(file_meta)
                .set_page_index(Some(Arc::new(TestPageIndexProvider {
                    has_column_indexes: true,
                    has_offset_indexes: false,
                })))
                .build(),
        )
    }

    fn metadata_with_both_indexes() -> Arc<ParquetMetaData> {
        let msg_type = parse_message_type("message schema { REQUIRED INT32 x; }").unwrap();
        let schema_desc = Arc::new(SchemaDescriptor::new(Arc::new(msg_type)));
        let file_meta = FileMetaData::new(2, 0, None, None, schema_desc, None);
        Arc::new(
            ParquetMetaDataBuilder::new(file_meta)
                .set_page_index(Some(Arc::new(TestPageIndexProvider {
                    has_column_indexes: true,
                    has_offset_indexes: true,
                })))
                .build(),
        )
    }

    /// A `FileScanTask` built or deserialized outside `TableScan` carries an
    /// un-normalized predicate, so a raw `Not(...)` can reach the reader.
    #[tokio::test]
    async fn test_not_predicate_read_returns_matching_rows() {
        use arrow_array::Int32Array;

        let schema = int_schema();
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("x", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/not_pred.parquet");

        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), None).unwrap();
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(
            (0..=10).collect::<Vec<i32>>(),
        ))])
        .unwrap();
        writer.write(&batch).expect("Writing batch");
        writer.close().unwrap();

        // NOT(x > 5) == x <= 5, bound without rewriting, as a non-TableScan caller
        // would supply it.
        let predicate = (!Reference::new("x").greater_than(Datum::int(5)))
            .bind(schema.clone(), false)
            .unwrap();
        assert!(
            matches!(predicate, BoundPredicate::Not(_)),
            "test must drive a raw Not(...) node"
        );

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_options(
                ReaderOptions::builder()
                    .with_row_group_filtering_enabled(true)
                    .build(),
            )
            .build();

        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&file_path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(file_path)
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_predicate(Some(predicate))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let batches = reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        let mut values = Vec::new();
        for batch in &batches {
            let col = batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            values.extend(col.values().iter().copied());
        }

        assert_eq!(values, (0..=5).collect::<Vec<i32>>());
    }

    #[tokio::test]
    async fn test_not_predicate_read_through_page_index() {
        use arrow_array::Int32Array;
        use parquet::file::reader::{FileReader, SerializedFileReader};
        use parquet::file::serialized_reader::ReadOptionsBuilder;

        let schema = int_schema();
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("x", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let table_location = tmp_dir.path().to_str().unwrap().to_string();
        let file_path = format!("{table_location}/not_pred_pages.parquet");

        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), None).unwrap();
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int32Array::from(
            (0..100).collect::<Vec<i32>>(),
        ))])
        .unwrap();
        writer.write(&batch).expect("Writing batch");
        writer.close().unwrap();

        {
            let f = File::open(&file_path).unwrap();
            let opts = ReadOptionsBuilder::new().with_page_index().build();
            let rdr = SerializedFileReader::new_with_options(f, opts).unwrap();
            assert!(
                rdr.metadata()
                    .page_index()
                    .is_some_and(|page_index| page_index.has_column_indexes()),
                "fixture must carry a column index so the page-index path runs"
            );
        }

        // NOT(x >= 50) == x < 50, as a non-TableScan caller would supply it.
        let predicate = (!Reference::new("x").greater_than_or_equal_to(Datum::int(50)))
            .bind(schema.clone(), false)
            .unwrap();
        assert!(matches!(predicate, BoundPredicate::Not(_)));

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .with_options(
                ReaderOptions::builder()
                    .with_row_group_filtering_enabled(false)
                    .with_row_selection_enabled(true)
                    .build(),
            )
            .build();

        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(&file_path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(file_path)
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(vec![1])
            .with_predicate(Some(predicate))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let batches = reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap();

        let mut values = Vec::new();
        for batch in &batches {
            let col = batch
                .column(0)
                .as_primitive::<arrow_array::types::Int32Type>();
            values.extend(col.values().iter().copied());
        }

        assert_eq!(values, (0..50).collect::<Vec<i32>>());
    }

    #[test]
    fn test_row_group_pruning_rejects_invalid_candidate() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_no_page_indexes();

        let err = ArrowReader::get_selected_row_group_indices(
            &predicate,
            &metadata,
            &field_id_map(),
            schema.as_ref(),
            &[0],
        )
        .unwrap_err();

        assert_eq!(err.kind(), crate::ErrorKind::DataInvalid);
    }

    /// Testing suite regarding: https://github.com/apache/iceberg-rust/issues/2452
    /// Testing when: both indices are absent, some present, both present
    #[test]
    fn test_absent_column_index_returns_ok_none() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_no_page_indexes();
        let field_id_map = field_id_map();

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &None,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(
            result.is_ok(),
            "expected Ok(_), got Err: {:?}",
            result.unwrap_err()
        );
        assert!(
            result.unwrap().is_none(),
            "expected Ok(None) when column index is absent"
        );
    }

    #[test]
    fn test_absent_offset_index_returns_ok_none() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_column_index_only();
        let field_id_map = field_id_map();

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &None,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(
            result.is_ok(),
            "expected Ok(_), got Err: {:?}",
            result.unwrap_err()
        );
        assert!(
            result.unwrap().is_none(),
            "expected Ok(None) when offset index is absent"
        );
    }

    #[test]
    fn test_absent_column_index_with_selected_row_groups_returns_ok_none() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_no_page_indexes();
        let field_id_map = field_id_map();
        let selected = Some(vec![0usize, 1]);

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &selected,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(result.is_ok());
        assert!(
            result.unwrap().is_none(),
            "absent column index must short-circuit before selected_row_groups is inspected"
        );
    }

    #[test]
    fn test_absent_offset_index_with_selected_row_groups_returns_ok_none() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_column_index_only();
        let field_id_map = field_id_map();
        let selected = Some(vec![0usize]);

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &selected,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(result.is_ok());
        assert!(
            result.unwrap().is_none(),
            "absent offset index must short-circuit before selected_row_groups is inspected"
        );
    }

    #[test]
    fn test_absent_column_index_with_empty_selected_row_groups_returns_ok_none() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_no_page_indexes();
        let field_id_map = field_id_map();
        let selected: Option<Vec<usize>> = Some(vec![]);

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &selected,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(result.is_ok());
        assert!(
            result.unwrap().is_none(),
            "column index check must fire before the empty-selected-row-groups branch"
        );
    }

    #[test]
    fn test_both_indexes_present_empty_selected_row_groups_returns_ok_some_empty() {
        let schema = int_schema();
        let predicate = simple_predicate(schema.clone());
        let metadata = metadata_with_both_indexes();
        let field_id_map = field_id_map();
        let selected: Option<Vec<usize>> = Some(vec![]);

        let result = ArrowReader::get_row_selection_for_filter_predicate(
            &predicate,
            &metadata,
            &selected,
            &field_id_map,
            schema.as_ref(),
        );

        assert!(
            result.is_ok(),
            "expected Ok(_), got Err: {:?}",
            result.unwrap_err()
        );

        let row_selection = result.unwrap().expect(
            "expected Ok(Some(_)) when both indexes are present and all row groups are filtered",
        );

        assert_eq!(
            row_selection.row_count(),
            0,
            "RowSelection must be empty (zero rows selected) when selected_row_groups is empty"
        );
    }

    /// Full-suite regression test for issue: https://github.com/apache/iceberg-rust/issues/2452
    #[tokio::test]
    async fn test_scan_without_page_indexes_does_not_error() {
        // Building schema (both iceberg and arrow for RecordBatch)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
                ])
                .build()
                .unwrap(),
        );

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "1".to_string(),
            )])),
            Field::new("name", DataType::Utf8, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "2".to_string(),
            )])),
        ]));

        let tmp_dir = TempDir::new().unwrap();
        let file_path = format!("{}/data.parquet", tmp_dir.path().to_str().unwrap());

        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            // Disabling page statistics
            .set_statistics_enabled(EnabledStatistics::None)
            .build();

        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                Some("alice"),
                Some("bob"),
                None,
                Some("dana"),
                Some("eve"),
            ])) as ArrayRef,
        ])
        .unwrap();

        let file = File::create(&file_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema.clone(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        // Truly exercising a file without column/offset index
        {
            use parquet::file::reader::{FileReader, SerializedFileReader};
            let f = File::open(&file_path).unwrap();
            let rdr = SerializedFileReader::new(f).unwrap();
            assert!(
                rdr.metadata().page_index().is_none(),
                "test fixture must produce a file without a column index"
            );
        }

        // Predicate: id > 2
        let predicate = Reference::new("id")
            .greater_than(Datum::int(2))
            .bind(iceberg_schema.clone(), false)
            .unwrap();

        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io.clone(), Runtime::current())
            // Enabling row selection ()
            .with_options(
                ReaderOptions::builder()
                    .with_row_selection_enabled(true)
                    .build(),
            )
            .build();

        let file_size = std::fs::metadata(&file_path).unwrap().len();
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(file_size)
            .with_start(0)
            .with_length(0)
            .with_data_file_path(file_path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(iceberg_schema.clone())
            .with_project_field_ids(vec![1, 2])
            .with_predicate(Some(predicate))
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let stream = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let batches: Vec<RecordBatch> = reader
            .read(stream)
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap();

        let ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();

        assert_eq!(
            ids,
            vec![3, 4, 5],
            "predicate must still be enforced via Arrow row filter even without page indexes"
        );

        // Absent index + position delete field present
        let pos_del_path = format!("{}/pos-del.parquet", tmp_dir.path().to_str().unwrap());

        // Build the position delete Arrow schema (standard Iceberg layout).
        let pos_del_arrow_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("file_path", DataType::Utf8, false),
            Field::new("pos", DataType::Int64, false),
        ]));

        let pos_del_batch = RecordBatch::try_new(pos_del_arrow_schema.clone(), vec![
            // Both deletions reference the same data file
            Arc::new(StringArray::from(vec![
                file_path.as_str(),
                file_path.as_str(),
            ])) as ArrayRef,
            // Delete by index - index-0 (`1` in test case) and index-2 (`3` in test case)
            Arc::new(Int64Array::from(vec![0i64, 2i64])) as ArrayRef,
        ])
        .unwrap();

        // Write position delete file also without indices
        let pos_del_props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_statistics_enabled(EnabledStatistics::None)
            .build();

        let pos_del_file = File::create(&pos_del_path).unwrap();
        let mut pos_del_writer = ArrowWriter::try_new(
            pos_del_file,
            pos_del_arrow_schema.clone(),
            Some(pos_del_props),
        )
        .unwrap();
        pos_del_writer.write(&pos_del_batch).unwrap();
        pos_del_writer.close().unwrap();

        // Predicate: id > 1 (note that `3` was also removed by position delete)
        let predicate_sub2 = Reference::new("id")
            .greater_than(Datum::int(1))
            .bind(iceberg_schema.clone(), false)
            .unwrap();

        let reader_sub2 = ArrowReaderBuilder::new(file_io.clone(), Runtime::current())
            .with_options(
                ReaderOptions::builder()
                    .with_row_selection_enabled(true)
                    .build(),
            )
            .build();

        let task_sub2 = FileScanTask::builder()
            .with_file_size_in_bytes(file_size)
            .with_start(0)
            .with_length(0)
            .with_data_file_path(file_path.clone())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(iceberg_schema.clone())
            .with_project_field_ids(vec![1, 2])
            .with_predicate(Some(predicate_sub2))
            .with_deletes(vec![
                FileScanTaskDeleteFile::builder()
                    .with_file_path(pos_del_path.clone())
                    .with_file_type(DataContentType::PositionDeletes)
                    .with_file_format(DataFileFormat::Parquet)
                    .with_partition_spec_id(0)
                    .with_file_size_in_bytes(std::fs::metadata(&pos_del_path).unwrap().len())
                    .build()
                    .unwrap(),
            ])
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let stream_sub2 =
            Box::pin(futures::stream::iter(vec![Ok(task_sub2)])) as FileScanTaskStream;
        let batches_sub2: Vec<RecordBatch> = reader_sub2
            .read(stream_sub2)
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap();

        let ids_sub2: Vec<i32> = batches_sub2
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();

        assert_eq!(
            ids_sub2,
            vec![2, 4, 5],
            "positional deletes must be applied correctly even when page indexes are absent"
        );
    }

    /// End-to-end regression for issue #2432: a predicate on a primitive leaf nested in a
    /// struct builds a row filter and prunes rows. Reads a real Parquet file so the projected
    /// `RecordBatch` shape (a `StructArray` holding the leaf) comes from arrow-rs, not a
    /// hand-built batch. The struct and the leaf are renamed in the Iceberg schema, so the
    /// predicate has to find the leaf by its table names after the filter batch is converted.
    #[tokio::test]
    async fn test_predicate_on_nested_struct_leaf_reads_real_parquet() {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        // Schema: id: int (1), who: struct<years: int (3)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::required(
                        2,
                        "who",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(3, "years", Type::Primitive(PrimitiveType::Int))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        // Written before the renames, as person: struct<age: int (3)> (2). The Arrow schema
        // carries field ids so the reader resolves by id, not position.
        let age_field = field_with_id("age", DataType::Int32, 3);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            field_with_id(
                "person",
                DataType::Struct(Fields::from(vec![age_field.clone()])),
                2,
            ),
        ]));

        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let person = Arc::new(StructArray::from(vec![(
            Arc::new(age_field),
            Arc::new(Int32Array::from(vec![30, 20, 40])) as ArrayRef,
        )])) as ArrayRef;

        // who.years > 25 keeps id=1 (30) and id=3 (40); id=2 (20) is pruned.
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("who.years").greater_than(Datum::int(25)),
        )
        .await;
        assert_eq!(ids, vec![1, 3]);
    }

    /// A predicate on a field nested two structs deep (`person.address.zip`) must resolve
    /// through both struct levels. This exercises `project_column`'s descent loop more than
    /// once, which the single-level `person.age` case does not. Regression for issue #2432.
    #[tokio::test]
    async fn test_predicate_on_doubly_nested_struct_leaf() {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        // Schema: id: int (1), person: struct<address: struct<zip: int (4)> (3)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::required(
                        2,
                        "person",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(
                                3,
                                "address",
                                Type::Struct(StructType::new(vec![
                                    NestedField::required(
                                        4,
                                        "zip",
                                        Type::Primitive(PrimitiveType::Int),
                                    )
                                    .into(),
                                ])),
                            )
                            .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        let zip_field = field_with_id("zip", DataType::Int32, 4);
        let address_field = field_with_id(
            "address",
            DataType::Struct(Fields::from(vec![zip_field.clone()])),
            3,
        );
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            field_with_id(
                "person",
                DataType::Struct(Fields::from(vec![address_field.clone()])),
                2,
            ),
        ]));

        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let address = Arc::new(StructArray::from(vec![(
            Arc::new(zip_field),
            Arc::new(Int32Array::from(vec![10001, 20002, 30003])) as ArrayRef,
        )])) as ArrayRef;
        let person =
            Arc::new(StructArray::from(vec![(Arc::new(address_field), address)])) as ArrayRef;

        // person.address.zip >= 20002 keeps id=2 (20002) and id=3 (30003).
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("person.address.zip").greater_than_or_equal_to(Datum::int(20002)),
        )
        .await;
        assert_eq!(ids, vec![2, 3]);
    }

    /// Writes `columns` as one Parquet file, pushes `predicate` down while reading it back,
    /// and returns the surviving rows' `id`s (the file's first column). `predicate` binds
    /// against `iceberg_schema`. Shared write-then-read scaffolding for the nested-leaf tests.
    async fn ids_kept_by_predicate(
        iceberg_schema: SchemaRef,
        arrow_schema: Arc<ArrowSchema>,
        columns: Vec<ArrayRef>,
        predicate: Predicate,
    ) -> Vec<i32> {
        let tmp_dir = TempDir::new().unwrap();
        let file_path = format!("{}/1.parquet", tmp_dir.path().to_str().unwrap());
        let batch = RecordBatch::try_new(arrow_schema.clone(), columns).unwrap();
        write_row_groups(&file_path, arrow_schema, vec![batch], false);

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
        let (batches, _) = read_once(
            reader,
            &file_path,
            iceberg_schema,
            vec![1],
            predicate,
            None,
            vec![],
        )
        .await;
        batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    /// A null parent struct implies null leaves (spec: "if a parent struct column is null it
    /// implies the leaf column is null"). With `person` optional and a null row, `project_column`
    /// must carry the parent's validity into the child, so a required leaf reads as null there.
    #[tokio::test]
    async fn test_predicate_on_leaf_under_null_parent_struct() {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        // id: int (1), person: optional struct<age: required int (3), score: int (4)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(
                        2,
                        "person",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(3, "age", Type::Primitive(PrimitiveType::Int))
                                .into(),
                            NestedField::optional(4, "score", Type::Primitive(PrimitiveType::Int))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let age_field = field_with_id("age", DataType::Int32, 3);
        let score_field = Field::new("score", DataType::Int32, true).with_metadata(HashMap::from(
            [(PARQUET_FIELD_ID_META_KEY.to_string(), "4".to_string())],
        ));
        let person_field = Field::new(
            "person",
            DataType::Struct(Fields::from(vec![age_field.clone(), score_field.clone()])),
            true,
        )
        .with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            "2".to_string(),
        )]));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            person_field,
        ]));

        // Row id=2 has a null `person`; its stored age/score are placeholders to be masked.
        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let person = Arc::new(StructArray::new(
            Fields::from(vec![age_field, score_field]),
            vec![
                Arc::new(Int32Array::from(vec![30, 0, 40])) as ArrayRef,
                Arc::new(Int32Array::from(vec![Some(100), Some(0), Some(300)])) as ArrayRef,
            ],
            Some(NullBuffer::from(vec![true, false, true])),
        )) as ArrayRef;
        // person.age < 1000 holds for the stored 30/40 but the null row's age reads as null.
        let ids = ids_kept_by_predicate(
            iceberg_schema.clone(),
            arrow_schema.clone(),
            vec![id.clone(), person.clone()],
            Reference::new("person.age").less_than(Datum::int(1000)),
        )
        .await;
        assert_eq!(
            ids,
            vec![1, 3],
            "required leaf under a null parent must read as null"
        );

        // person.age != 30 keeps only id=3 (40); the null row is null, not "!= 30".
        let ids = ids_kept_by_predicate(
            iceberg_schema.clone(),
            arrow_schema.clone(),
            vec![id.clone(), person.clone()],
            Reference::new("person.age").not_equal_to(Datum::int(30)),
        )
        .await;
        assert_eq!(ids, vec![3]);

        // An optional leaf under the null parent reads as null too: person.score < 1000
        // holds for the stored 100/300 but not the null row.
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("person.score").less_than(Datum::int(1000)),
        )
        .await;
        assert_eq!(
            ids,
            vec![1, 3],
            "optional leaf under a null parent must read as null"
        );
    }

    /// The parent-null rule holds through two struct levels: a null outer `person` makes
    /// `person.address.zip` null, since each level merges its own validity into its children.
    #[tokio::test]
    async fn test_predicate_on_leaf_under_null_outer_struct_doubly_nested() {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        // id: int (1), person: optional struct<address: struct<zip: int (4)> (3)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(
                        2,
                        "person",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(
                                3,
                                "address",
                                Type::Struct(StructType::new(vec![
                                    NestedField::required(
                                        4,
                                        "zip",
                                        Type::Primitive(PrimitiveType::Int),
                                    )
                                    .into(),
                                ])),
                            )
                            .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let zip_field = field_with_id("zip", DataType::Int32, 4);
        let address_field = field_with_id(
            "address",
            DataType::Struct(Fields::from(vec![zip_field.clone()])),
            3,
        );
        let person_field = Field::new(
            "person",
            DataType::Struct(Fields::from(vec![address_field.clone()])),
            true,
        )
        .with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            "2".to_string(),
        )]));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            person_field,
        ]));

        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let address = Arc::new(StructArray::from(vec![(
            Arc::new(zip_field),
            Arc::new(Int32Array::from(vec![10001, 0, 30003])) as ArrayRef,
        )])) as ArrayRef;
        // Row id=2's `person` is null, so `address` and its `zip` under it read as null.
        let person = Arc::new(StructArray::new(
            Fields::from(vec![address_field]),
            vec![address],
            Some(NullBuffer::from(vec![true, false, true])),
        )) as ArrayRef;

        // person.address.zip < 100000 holds for the stored 10001/30003 but not the null row.
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("person.address.zip").less_than(Datum::int(100000)),
        )
        .await;
        assert_eq!(ids, vec![1, 3]);
    }

    /// A predicate that references two leaves of the same struct
    /// (`person.age > 25 AND person.score < 250`) makes `ProjectionMask::leaves` project the
    /// struct with more than one child, so `project_column` must find each child by name and
    /// not by position. The other nested tests project a single child per struct, where the
    /// lookup always lands on index 0 and would still pass if the child were taken positionally.
    #[tokio::test]
    async fn test_predicate_on_two_leaves_of_same_struct() {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        // id: int (1), person: optional struct<age: required int (3), score: optional int (4)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(
                        2,
                        "person",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(3, "age", Type::Primitive(PrimitiveType::Int))
                                .into(),
                            NestedField::optional(4, "score", Type::Primitive(PrimitiveType::Int))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let age_field = field_with_id("age", DataType::Int32, 3);
        let score_field = Field::new("score", DataType::Int32, true).with_metadata(HashMap::from(
            [(PARQUET_FIELD_ID_META_KEY.to_string(), "4".to_string())],
        ));
        let person_field = Field::new(
            "person",
            DataType::Struct(Fields::from(vec![age_field.clone(), score_field.clone()])),
            true,
        )
        .with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            "2".to_string(),
        )]));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            person_field,
        ]));

        let id = Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef;
        let person = Arc::new(StructArray::from(vec![
            (
                Arc::new(age_field),
                Arc::new(Int32Array::from(vec![30, 10, 40, 50, 20, 35])) as ArrayRef,
            ),
            (
                Arc::new(score_field),
                Arc::new(Int32Array::from(vec![100, 300, 300, 200, 50, 240])) as ArrayRef,
            ),
        ])) as ArrayRef;

        // age > 25 AND score < 250. If project_column took the child positionally instead of by
        // name, the score comparison would read `age` and keep id=3 too (age 40, score 300).
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("person.age")
                .greater_than(Datum::int(25))
                .and(Reference::new("person.score").less_than(Datum::int(250))),
        )
        .await;
        assert_eq!(ids, vec![1, 4, 6]);
    }

    /// A nested leaf written as `int` and read as `long` is compared after promotion, so a
    /// literal outside the `int` range filters rows instead of failing the cast.
    #[tokio::test]
    async fn test_predicate_on_promoted_nested_leaf() {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        // id: int (1), person: struct<age: long (3)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::required(
                        2,
                        "person",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(3, "age", Type::Primitive(PrimitiveType::Long))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        // Written before the promotion, as person: struct<age: int (3)> (2).
        let age_field = field_with_id("age", DataType::Int32, 3);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            field_with_id(
                "person",
                DataType::Struct(Fields::from(vec![age_field.clone()])),
                2,
            ),
        ]));
        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let person = Arc::new(StructArray::from(vec![(
            Arc::new(age_field),
            Arc::new(Int32Array::from(vec![30, 20, 40])) as ArrayRef,
        )])) as ArrayRef;

        // The upper bound is out of `int` range.
        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, person],
            Reference::new("person.age")
                .greater_than(Datum::long(25))
                .and(Reference::new("person.age").less_than(Datum::long(3_000_000_000_i64))),
        )
        .await;
        assert_eq!(ids, vec![1, 3]);
    }

    /// An `unknown` leaf reads as an Arrow `Null` column, null in every row. A predicate on it
    /// still evaluates when its parent struct has null rows.
    #[tokio::test]
    async fn test_predicate_on_unknown_leaf_under_null_parent_struct() {
        use arrow_array::{NullArray, StructArray};
        use arrow_buffer::NullBuffer;
        use arrow_schema::Fields;

        // id: int (1), s: optional struct<u: unknown (3)> (2)
        let iceberg_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(
                        2,
                        "s",
                        Type::Struct(StructType::new(vec![
                            NestedField::optional(3, "u", Type::Primitive(PrimitiveType::Unknown))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let u_field = field_with_id("u", DataType::Null, 3).with_nullable(true);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int32, 1),
            field_with_id(
                "s",
                DataType::Struct(Fields::from(vec![u_field.clone()])),
                2,
            )
            .with_nullable(true),
        ]));

        // Row id=2 has a null `s`.
        let id = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
        let s = Arc::new(StructArray::new(
            Fields::from(vec![u_field]),
            vec![Arc::new(NullArray::new(3)) as ArrayRef],
            Some(NullBuffer::from(vec![true, false, true])),
        )) as ArrayRef;

        let ids = ids_kept_by_predicate(
            iceberg_schema,
            arrow_schema,
            vec![id, s],
            Reference::new("s.u").is_null(),
        )
        .await;
        assert_eq!(ids, vec![1, 2, 3]);
    }

    /// Fields inside a list or map have no accessor (see `Schema::build_accessors`), so a
    /// predicate referencing one fails at bind time and never reaches the row-filter
    /// conversion. This pins the assumption `project_column` relies on: every predicate
    /// path segment before the leaf is a struct, never a list/map interior.
    #[test]
    fn test_predicate_on_list_and_map_interior_fails_to_bind() {
        use crate::spec::{ListType, MapType, StructType};

        let schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    // tags: list<struct<name: string (4)>> (2, element 3)
                    NestedField::required(
                        2,
                        "tags",
                        Type::List(ListType::new(
                            NestedField::required(
                                3,
                                "element",
                                Type::Struct(StructType::new(vec![
                                    NestedField::required(
                                        4,
                                        "name",
                                        Type::Primitive(PrimitiveType::String),
                                    )
                                    .into(),
                                ])),
                            )
                            .into(),
                        )),
                    )
                    .into(),
                    // props: map<string (6), int (7)> (5)
                    NestedField::required(
                        5,
                        "props",
                        Type::Map(MapType::new(
                            NestedField::required(6, "key", Type::Primitive(PrimitiveType::String))
                                .into(),
                            NestedField::required(7, "value", Type::Primitive(PrimitiveType::Int))
                                .into(),
                        )),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        // A field inside the list element and a map value: both names resolve, and binding
        // fails on the missing accessor.
        for (predicate, name) in [
            (
                Reference::new("tags.element.name").is_null(),
                "tags.element.name",
            ),
            (
                Reference::new("props.value").greater_than(Datum::int(0)),
                "props.value",
            ),
        ] {
            let err = predicate.bind(schema.clone(), false).unwrap_err();
            assert_eq!(
                err.message(),
                format!("Accessor for Field {name} not found")
            );
        }
    }

    fn eqd_field(name: &str, dt: DataType, id: i32, nullable: bool) -> Field {
        Field::new(name, dt, nullable).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            id.to_string(),
        )]))
    }

    fn eqd_write(path: &str, schema: Arc<ArrowSchema>, columns: Vec<ArrayRef>) {
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let file = File::create(path).unwrap();
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn eqd_delete_file(path: &str, equality_ids: Vec<i32>) -> FileScanTaskDeleteFile {
        FileScanTaskDeleteFile::builder()
            .with_file_path(path.to_string())
            .with_file_size_in_bytes(std::fs::metadata(path).unwrap().len())
            .with_file_type(DataContentType::EqualityDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_equality_ids(Some(equality_ids))
            .with_partition_spec_id(0)
            .build()
            .unwrap()
    }

    async fn eqd_read(
        data_path: &str,
        table_schema: SchemaRef,
        project_field_ids: Vec<i32>,
        deletes: Vec<FileScanTaskDeleteFile>,
    ) -> Vec<RecordBatch> {
        eqd_read_with(
            data_path,
            table_schema,
            project_field_ids,
            deletes,
            None,
            false,
            None,
        )
        .await
    }

    /// `eqd_read` plus the things that interact with equality-delete predicates: a scan
    /// predicate (pushed as a second `ArrowPredicate`), the row-selection path, and the
    /// task's partition, which supplies identity partition values for missing columns.
    async fn eqd_read_with(
        data_path: &str,
        table_schema: SchemaRef,
        project_field_ids: Vec<i32>,
        deletes: Vec<FileScanTaskDeleteFile>,
        predicate: Option<BoundPredicate>,
        row_selection_enabled: bool,
        partition: Option<(Arc<PartitionSpec>, Struct)>,
    ) -> Vec<RecordBatch> {
        let file_io = FileIO::new_with_fs();
        let reader = ArrowReaderBuilder::new(file_io, Runtime::current())
            .with_options(
                ReaderOptions::builder()
                    .with_row_selection_enabled(row_selection_enabled)
                    .build(),
            )
            .build();
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(data_path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(data_path.to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(table_schema)
            .with_project_field_ids(project_field_ids)
            .with_deletes(deletes)
            .with_case_sensitive(false)
            .with_predicate(predicate)
            .with_partition_spec(partition.as_ref().map(|(spec, _)| spec.clone()))
            .with_partition(partition.map(|(_, data)| data))
            .build()
            .unwrap();
        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        reader
            .read(tasks)
            .unwrap()
            .stream()
            .try_collect::<Vec<RecordBatch>>()
            .await
            .unwrap()
    }

    fn eqd_collect_i64(batches: &[RecordBatch], col: usize) -> Vec<i64> {
        batches
            .iter()
            .flat_map(|b| {
                b.column(col)
                    .as_primitive::<Int64Type>()
                    .iter()
                    .flatten()
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    // A single-column equality delete removes exactly the matching rows.
    #[tokio::test]
    async fn test_eq_delete_single_column_filters_matching_rows() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::optional(2, "val", Type::Primitive(PrimitiveType::String)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("val", DataType::Utf8, 2, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b", "c", "d", "e"])) as ArrayRef,
            ],
        );

        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![3])) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1, 2], vec![eqd_delete_file(
            &del_path,
            vec![1],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 2, 4, 5]);
    }

    // A multi-column key deletes only exact tuple matches and a row with a null in a key column
    // (and a row differing in any column) is kept.
    #[tokio::test]
    async fn test_eq_delete_multi_column_keeps_null_and_partial_matches() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::optional(2, "status", Type::Primitive(PrimitiveType::String))
                        .into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("status", DataType::Utf8, 2, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![2, 2, 2, 3])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("X"),
                    Some("Y"),
                    None,
                    Some("X"),
                ])) as ArrayRef,
            ],
        );

        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("status", DataType::Utf8, 2, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("X")])) as ArrayRef,
            ],
        );

        let result = eqd_read(&data_path, table_schema, vec![1, 2], vec![eqd_delete_file(
            &del_path,
            vec![1, 2],
        )])
        .await;

        let mut pairs = Vec::new();
        for b in &result {
            let ids: Vec<i64> = b
                .column(0)
                .as_primitive::<Int64Type>()
                .iter()
                .flatten()
                .collect();
            let statuses: Vec<Option<String>> = b
                .column(1)
                .as_string::<i32>()
                .iter()
                .map(|o| o.map(|s| s.to_string()))
                .collect();
            for (id, status) in ids.into_iter().zip(statuses) {
                pairs.push((id, status));
            }
        }

        assert_eq!(pairs, vec![
            (2, Some("Y".to_string())),
            (2, None),
            (3, Some("X".to_string())),
        ]);
    }

    // After a column move, the table schema lists the key columns in another order than the
    // data file stores them.
    #[tokio::test]
    async fn test_eq_delete_multi_column_key_in_other_order_than_data_file() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(3, "b", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "a", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );
        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("a", DataType::Int64, 2, false),
                eqd_field("b", DataType::Int64, 3, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
                Arc::new(Int64Array::from(vec![100, 200, 300])) as ArrayRef,
            ],
        );

        // (20, 200) is row 2; (10, 300) matches row 1 on `a` and row 3 on `b` only.
        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("a", DataType::Int64, 2, false),
                eqd_field("b", DataType::Int64, 3, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![20, 10])) as ArrayRef,
                Arc::new(Int64Array::from(vec![200, 300])) as ArrayRef,
            ],
        );

        let result = eqd_read(&data_path, table_schema, vec![1], vec![eqd_delete_file(
            &del_path,
            vec![2, 3],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 3]);
    }

    // The data file stored `id` as int32 but the table type is long, so it must be promoted
    // to the table type.
    #[tokio::test]
    async fn test_eq_delete_promotes_data_type_before_probe() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int32,
                1,
                false,
            )])),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef],
        );

        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![3])) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1], vec![eqd_delete_file(
            &del_path,
            vec![1],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 2]);
    }

    // A reader keeps the equality deletes it loaded across tasks, so a set loaded while the key
    // columns were `int` must still apply once a later task's schema promoted them to `long`.
    #[tokio::test]
    async fn test_eq_delete_set_follows_key_promotion_across_tasks() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        // `k` is stored in the data file; `added` is not and reads as its `initial-default`.
        let table_schema = |schema_id: i32, key_type: PrimitiveType, default: Literal| {
            Arc::new(
                Schema::builder()
                    .with_schema_id(schema_id)
                    .with_fields(vec![
                        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                        NestedField::required(2, "k", Type::Primitive(key_type.clone())).into(),
                        NestedField::required(3, "added", Type::Primitive(key_type))
                            .with_initial_default(default)
                            .into(),
                    ])
                    .build()
                    .unwrap(),
            )
        };
        let int_keys = table_schema(1, PrimitiveType::Int, Literal::int(7));
        let long_keys = table_schema(2, PrimitiveType::Long, Literal::long(7));

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("k", DataType::Int32, 2, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
            ],
        );
        let int_delete = |name: &str, field_id: i32, value: i32| {
            let path = format!("{loc}/{name}.parquet");
            eqd_write(
                &path,
                Arc::new(ArrowSchema::new(vec![eqd_field(
                    name,
                    DataType::Int32,
                    field_id,
                    false,
                )])),
                vec![Arc::new(Int32Array::from(vec![value])) as ArrayRef],
            );
            eqd_delete_file(&path, vec![field_id])
        };
        let delete_k_20 = int_delete("k", 2, 20);
        let delete_added_7 = int_delete("added", 3, 7);

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
        let read_ids = |schema: &SchemaRef, delete: &FileScanTaskDeleteFile| {
            let task = FileScanTask::builder()
                .with_file_size_in_bytes(std::fs::metadata(&data_path).unwrap().len())
                .with_start(0)
                .with_length(0)
                .with_data_file_path(data_path.clone())
                .with_data_file_format(DataFileFormat::Parquet)
                .with_schema(schema.clone())
                .with_project_field_ids(vec![1])
                .with_deletes(vec![delete.clone()])
                .with_case_sensitive(false)
                .build()
                .unwrap();
            let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
            let batches = reader.clone().read(tasks).unwrap().stream();
            async move { eqd_collect_i64(&batches.try_collect::<Vec<_>>().await.unwrap(), 0) }
        };

        for schema in [&int_keys, &long_keys] {
            assert_eq!(read_ids(schema, &delete_k_20).await, vec![1, 3]);
        }
        for schema in [&int_keys, &long_keys] {
            assert_eq!(read_ids(schema, &delete_added_7).await, Vec::<i64>::new());
        }
    }

    // Arrow reads a `uuid` column as `FixedSizeBinary(16)`, with the `arrow.uuid` extension only
    // when the Parquet column carries the `UUID` annotation.
    #[tokio::test]
    async fn test_eq_delete_uuid_key_with_and_without_uuid_annotation() {
        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "u", Type::Primitive(PrimitiveType::Uuid)).into(),
                ])
                .build()
                .unwrap(),
        );
        let uuid_field = |annotated: bool| {
            let field = eqd_field("u", DataType::FixedSizeBinary(16), 2, false);
            if annotated {
                field.with_extension_type(UuidExtensionType)
            } else {
                field
            }
        };
        let uuids = |values: &[u128]| -> ArrayRef {
            Arc::new(
                FixedSizeBinaryArray::try_from_iter(values.iter().map(|v| v.to_be_bytes()))
                    .unwrap(),
            )
        };

        // Delete file `i` deletes uuid `2 + i`. Two delete files, one per writer, share a set.
        for (data_annotated, delete_annotations, expected) in [
            (true, vec![true], vec![1, 3]),
            (true, vec![false], vec![1, 3]),
            (false, vec![true], vec![1, 3]),
            (false, vec![false], vec![1, 3]),
            (true, vec![true, false], vec![1]),
            (false, vec![true, false], vec![1]),
        ] {
            let tmp = TempDir::new().unwrap();
            let loc = tmp.path().to_str().unwrap();

            let data_path = format!("{loc}/data.parquet");
            eqd_write(
                &data_path,
                Arc::new(ArrowSchema::new(vec![
                    eqd_field("id", DataType::Int64, 1, false),
                    uuid_field(data_annotated),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                    uuids(&[1, 2, 3]),
                ],
            );

            let mut deletes = Vec::new();
            for (i, annotated) in delete_annotations.iter().enumerate() {
                let del_path = format!("{loc}/eq-del-{i}.parquet");
                eqd_write(
                    &del_path,
                    Arc::new(ArrowSchema::new(vec![uuid_field(*annotated)])),
                    vec![uuids(&[2 + i as u128])],
                );
                deletes.push(eqd_delete_file(&del_path, vec![2]));
            }

            let result = eqd_read(&data_path, table_schema.clone(), vec![1], deletes).await;

            assert_eq!(
                eqd_collect_i64(&result, 0),
                expected,
                "data file annotated: {data_annotated}, delete files annotated: \
                 {delete_annotations:?}"
            );
        }
    }

    // Spark writes `ShortType` as `INT32` with the `INT(16)` annotation, which Arrow reads as
    // `Int16`. A migrated file often has no field ids; the reader then assigns them by position,
    // and the probe needs them to convert the `Int16` column.
    #[tokio::test]
    async fn test_eq_delete_int16_data_column_with_int_key() {
        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "s", Type::Primitive(PrimitiveType::Int)).into(),
                ])
                .build()
                .unwrap(),
        );

        for with_field_ids in [true, false] {
            let tmp = TempDir::new().unwrap();
            let loc = tmp.path().to_str().unwrap();
            let data_field = |name: &str, data_type: DataType, id: i32| {
                if with_field_ids {
                    eqd_field(name, data_type, id, false)
                } else {
                    Field::new(name, data_type, false)
                }
            };

            let data_path = format!("{loc}/data.parquet");
            eqd_write(
                &data_path,
                Arc::new(ArrowSchema::new(vec![
                    data_field("id", DataType::Int64, 1),
                    data_field("s", DataType::Int16, 2),
                ])),
                vec![
                    Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                    Arc::new(Int16Array::from(vec![10, 20, 30])) as ArrayRef,
                ],
            );

            let del_path = format!("{loc}/eq-del.parquet");
            eqd_write(
                &del_path,
                Arc::new(ArrowSchema::new(vec![eqd_field(
                    "s",
                    DataType::Int32,
                    2,
                    false,
                )])),
                vec![Arc::new(Int32Array::from(vec![20])) as ArrayRef],
            );

            let result = eqd_read(&data_path, table_schema.clone(), vec![1], vec![
                eqd_delete_file(&del_path, vec![2]),
            ])
            .await;

            assert_eq!(
                eqd_collect_i64(&result, 0),
                vec![1, 3],
                "data file with field ids: {with_field_ids}"
            );
        }
    }

    // Two delete files that key on different columns each apply independently: a row is deleted
    // if it matches either.
    #[tokio::test]
    async fn test_eq_delete_distinct_layouts_apply_independently() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "id2", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::optional(3, "val", Type::Primitive(PrimitiveType::String)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("id2", DataType::Int64, 2, false),
                eqd_field("val", DataType::Utf8, 3, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![10, 20, 30])) as ArrayRef,
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
            ],
        );

        let del_a = format!("{loc}/eq-del-a.parquet");
        eqd_write(
            &del_a,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        );
        let del_b = format!("{loc}/eq-del-b.parquet");
        eqd_write(
            &del_b,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id2",
                DataType::Int64,
                2,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![20])) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1, 2, 3], vec![
            eqd_delete_file(&del_a, vec![1]),
            eqd_delete_file(&del_b, vec![2]),
        ])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![3]);
    }

    // A scan predicate and an equality delete are pushed as two separate `ArrowPredicate`s
    // (they used to be "AND-ed" into one bound `Predicate`), so the result must be the
    // intersection of both.
    #[tokio::test]
    async fn test_eq_delete_with_scan_predicate_intersects() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef],
        );

        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![2, 5])) as ArrayRef],
        );

        for row_selection_enabled in [false, true] {
            let predicate = Reference::new("id")
                .greater_than_or_equal_to(Datum::long(3))
                .bind(table_schema.clone(), false)
                .unwrap();

            let result = eqd_read_with(
                &data_path,
                table_schema.clone(),
                vec![1],
                vec![eqd_delete_file(&del_path, vec![1])],
                Some(predicate),
                row_selection_enabled,
                None,
            )
            .await;

            assert_eq!(
                eqd_collect_i64(&result, 0),
                vec![3, 4, 6],
                "row_selection_enabled={row_selection_enabled}"
            );
        }
    }

    #[tokio::test]
    async fn test_pos_and_eq_delete_with_scan_predicate() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef],
        );

        // Positional delete removes row 2 (id 3), equality delete removes id 5, and the
        // predicate keeps id >= 2. Each removes something the others do not.
        let pos_del_path = format!("{loc}/pos-del.parquet");
        {
            let pos_schema = crate::arrow::delete_filter::tests::create_pos_del_schema();
            let batch = RecordBatch::try_new(pos_schema.clone(), vec![
                Arc::new(StringArray::from(vec![data_path.as_str()])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2i64])) as ArrayRef,
            ])
            .unwrap();
            let file = File::create(&pos_del_path).unwrap();
            let props = WriterProperties::builder()
                .set_compression(Compression::SNAPPY)
                .build();
            let mut writer = ArrowWriter::try_new(file, pos_schema, Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
        }

        let eq_del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &eq_del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![5])) as ArrayRef],
        );

        let pos_del = FileScanTaskDeleteFile::builder()
            .with_file_path(pos_del_path.clone())
            .with_file_size_in_bytes(std::fs::metadata(&pos_del_path).unwrap().len())
            .with_file_type(DataContentType::PositionDeletes)
            .with_file_format(DataFileFormat::Parquet)
            .with_partition_spec_id(0)
            .build()
            .unwrap();

        for row_selection_enabled in [false, true] {
            let predicate = Reference::new("id")
                .greater_than_or_equal_to(Datum::long(2))
                .bind(table_schema.clone(), false)
                .unwrap();

            let result = eqd_read_with(
                &data_path,
                table_schema.clone(),
                vec![1],
                vec![pos_del.clone(), eqd_delete_file(&eq_del_path, vec![1])],
                Some(predicate),
                row_selection_enabled,
                None,
            )
            .await;

            assert_eq!(
                eqd_collect_i64(&result, 0),
                vec![2, 4, 6],
                "row_selection_enabled={row_selection_enabled}"
            );
        }
    }

    // An equality-delete key column absent from the data file (added by later schema
    // evolution) reads as its projected value for every row: the identity partition value,
    // otherwise `initial_default`, otherwise null.
    #[tokio::test]
    async fn test_eq_delete_on_column_absent_from_data_file() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        // `added` exists in the table schema but not in the data file below.
        let schema_with = |added: NestedField| {
            Arc::new(
                Schema::builder()
                    .with_schema_id(1)
                    .with_fields(vec![
                        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                        added.into(),
                    ])
                    .build()
                    .unwrap(),
            )
        };
        let required_default_7 = schema_with(
            NestedField::required(2, "added", Type::Primitive(PrimitiveType::Long))
                .with_initial_default(Literal::long(7)),
        );
        let optional_no_default = schema_with(NestedField::optional(
            2,
            "added",
            Type::Primitive(PrimitiveType::Long),
        ));
        let identity_on_added = |schema: &SchemaRef, value: i64| {
            let spec = PartitionSpec::builder(schema.clone())
                .with_spec_id(1)
                .add_partition_field("added", "added", Transform::Identity)
                .unwrap()
                .build()
                .unwrap();
            Some((
                Arc::new(spec),
                Struct::from_iter([Some(Literal::long(value))]),
            ))
        };

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef],
        );

        // Keyed on `added` alone, so one lookup decides the whole file.
        let added_7 = format!("{loc}/eq-del-added-7.parquet");
        eqd_write(
            &added_7,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "added",
                DataType::Int64,
                2,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![7])) as ArrayRef],
        );
        let added_null = format!("{loc}/eq-del-added-null.parquet");
        eqd_write(
            &added_null,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "added",
                DataType::Int64,
                2,
                true,
            )])),
            vec![Arc::new(Int64Array::from(vec![None::<i64>])) as ArrayRef],
        );
        // Keyed on (`id`, `added`): `id` is read per row, `added` is the file's constant.
        let id_and_added = format!("{loc}/eq-del-id-added.parquet");
        eqd_write(
            &id_and_added,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("added", DataType::Int64, 2, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![2, 3])) as ArrayRef,
                Arc::new(Int64Array::from(vec![7, 8])) as ArrayRef,
            ],
        );

        let cases = [
            (
                "initial_default matches",
                required_default_7.clone(),
                None,
                &added_7,
                vec![2],
                vec![],
            ),
            (
                "no default reads as null",
                optional_no_default.clone(),
                None,
                &added_7,
                vec![2],
                vec![1, 2, 3],
            ),
            (
                "null key matches null",
                optional_no_default.clone(),
                None,
                &added_null,
                vec![2],
                vec![],
            ),
            (
                "identity partition value matches",
                optional_no_default.clone(),
                identity_on_added(&optional_no_default, 7),
                &added_7,
                vec![2],
                vec![],
            ),
            (
                "identity partition value wins over initial_default",
                required_default_7.clone(),
                identity_on_added(&required_default_7, 8),
                &added_7,
                vec![2],
                vec![1, 2, 3],
            ),
            (
                "constant column combined with a stored column",
                required_default_7.clone(),
                None,
                &id_and_added,
                vec![1, 2],
                vec![1, 3],
            ),
        ];

        for (label, schema, partition, del_path, equality_ids, expected) in cases {
            for row_selection_enabled in [false, true] {
                let result = eqd_read_with(
                    &data_path,
                    schema.clone(),
                    vec![1],
                    vec![eqd_delete_file(del_path, equality_ids.clone())],
                    None,
                    row_selection_enabled,
                    partition.clone(),
                )
                .await;

                assert_eq!(
                    eqd_collect_i64(&result, 0),
                    expected,
                    "{label}, row_selection_enabled={row_selection_enabled}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_eq_delete_files_with_different_physical_types_merge() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef],
        );

        let del_i64 = format!("{loc}/eq-del-i64.parquet");
        eqd_write(
            &del_i64,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![2])) as ArrayRef],
        );

        // Written as int32: an older file from before the column was widened to long.
        let del_i32 = format!("{loc}/eq-del-i32.parquet");
        eqd_write(
            &del_i32,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int32,
                1,
                false,
            )])),
            vec![Arc::new(Int32Array::from(vec![3])) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1], vec![
            eqd_delete_file(&del_i64, vec![1]),
            eqd_delete_file(&del_i32, vec![1]),
        ])
        .await;

        // Both keys apply, so the two files really did end up in one group.
        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 4]);
    }

    // A decimal equality-delete key whose precision differs from the table's. Precision
    // widening is legal Iceberg schema evolution and goes through a different `Datum::to`
    // arm than the integer promotion already covered.
    #[tokio::test]
    async fn test_eq_delete_decimal_precision_widening() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(
                        2,
                        "amount",
                        Type::Primitive(PrimitiveType::Decimal {
                            precision: 18,
                            scale: 2,
                        }),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );

        // Data file written at the narrower precision it had when it was created.
        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("amount", DataType::Decimal128(9, 2), 2, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
                Arc::new(
                    Decimal128Array::from(vec![100i128, 250, 375])
                        .with_precision_and_scale(9, 2)
                        .unwrap(),
                ) as ArrayRef,
            ],
        );

        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "amount",
                DataType::Decimal128(18, 2),
                2,
                false,
            )])),
            vec![Arc::new(
                Decimal128Array::from(vec![250i128])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
            ) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1, 2], vec![eqd_delete_file(
            &del_path,
            vec![2],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 3]);
    }

    // Double delete columns are out of spec. Nothing rejects them today, so this
    // pins what actually happens: `PrimitiveLiteral` compares doubles like Java's
    // `Double.compare`, so every NaN is equal and -0.0 differs from 0.0.
    // A NaN key therefore matches NaN data, and a -0.0 key removes only -0.0.
    #[tokio::test]
    async fn test_eq_delete_double_column_matches_nan_and_keeps_signed_zero_distinct() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::required(2, "d", Type::Primitive(PrimitiveType::Double)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![
                eqd_field("id", DataType::Int64, 1, false),
                eqd_field("d", DataType::Float64, 2, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])) as ArrayRef,
                Arc::new(Float64Array::from(vec![1.5, f64::NAN, 0.0, -0.0, 2.5])) as ArrayRef,
            ],
        );

        // A NaN key matches the NaN row (IEEE-754 says NaN != NaN; `Double.compare`
        // says otherwise), and a -0.0 key leaves the 0.0 row in place.
        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "d",
                DataType::Float64,
                2,
                false,
            )])),
            vec![Arc::new(Float64Array::from(vec![f64::NAN, -0.0])) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1, 2], vec![eqd_delete_file(
            &del_path,
            vec![2],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 3, 5]);
    }

    #[tokio::test]
    async fn test_empty_eq_delete_file_deletes_nothing() {
        let tmp = TempDir::new().unwrap();
        let loc = tmp.path().to_str().unwrap();

        let table_schema = Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                ])
                .build()
                .unwrap(),
        );

        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef],
        );

        let del_path = format!("{loc}/eq-del-empty.parquet");
        eqd_write(
            &del_path,
            Arc::new(ArrowSchema::new(vec![eqd_field(
                "id",
                DataType::Int64,
                1,
                false,
            )])),
            vec![Arc::new(Int64Array::from(Vec::<i64>::new())) as ArrayRef],
        );

        let result = eqd_read(&data_path, table_schema, vec![1], vec![eqd_delete_file(
            &del_path,
            vec![1],
        )])
        .await;

        assert_eq!(eqd_collect_i64(&result, 0), vec![1, 2, 3]);
    }

    /// Two keys inside one struct and one beside it, given in another order than the file has
    /// them in. A row whose struct is null has a null key, and so has the delete for it.
    #[tokio::test]
    async fn test_eq_delete_on_several_nested_key_columns() {
        use arrow_array::StructArray;
        use arrow_buffer::NullBuffer;
        use arrow_schema::Fields;

        use crate::spec::StructType;

        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
                    NestedField::optional(
                        2,
                        "s",
                        Type::Struct(StructType::new(vec![
                            NestedField::optional(3, "a", Type::Primitive(PrimitiveType::Int))
                                .into(),
                            NestedField::required(4, "b", Type::Primitive(PrimitiveType::Int))
                                .into(),
                        ])),
                    )
                    .into(),
                ])
                .build()
                .unwrap(),
        );
        let dir = TempDir::new().unwrap();
        let loc = dir.path().to_str().unwrap();
        let inner = Fields::from(vec![
            eqd_field("a", DataType::Int32, 3, true),
            eqd_field("b", DataType::Int32, 4, false),
        ]);
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            eqd_field("id", DataType::Int32, 1, false),
            eqd_field("s", DataType::Struct(inner.clone()), 2, true),
        ]));
        let rows = |ids: Vec<i32>, a: Vec<Option<i32>>, b: Vec<i32>, there: Vec<bool>| {
            vec![
                Arc::new(Int32Array::from(ids)) as ArrayRef,
                Arc::new(StructArray::new(
                    inner.clone(),
                    vec![
                        Arc::new(Int32Array::from(a)) as ArrayRef,
                        Arc::new(Int32Array::from(b)) as ArrayRef,
                    ],
                    Some(NullBuffer::from(there)),
                )) as ArrayRef,
            ]
        };
        let data_path = format!("{loc}/data.parquet");
        eqd_write(
            &data_path,
            arrow_schema.clone(),
            rows(
                vec![1, 2, 3, 4, 5, 6],
                vec![Some(1), Some(2), None, Some(0), Some(2), None],
                vec![1, 1, 1, 0, 2, 0],
                vec![true, true, true, false, true, false],
            ),
        );
        let del_path = format!("{loc}/eq-del.parquet");
        eqd_write(
            &del_path,
            arrow_schema,
            rows(
                vec![1, 2, 4, 3],
                vec![Some(1), Some(2), Some(9), None],
                vec![1, 2, 9, 1],
                vec![true, true, false, true],
            ),
        );
        let left = |ids: Vec<i32>| {
            let (data_path, del_path, schema) = (&data_path, &del_path, schema.clone());
            async move {
                let deletes = vec![eqd_delete_file(del_path, ids)];
                let batches = eqd_read(data_path, schema, vec![1], deletes).await;
                batches
                    .iter()
                    .flat_map(|b| {
                        b.column(0)
                            .as_primitive::<arrow_array::types::Int32Type>()
                            .values()
                            .to_vec()
                    })
                    .collect::<Vec<i32>>()
            }
        };
        // (b, a) is one of (1, 1), (2, 2), (null, null) and (1, null).
        assert_eq!(left(vec![4, 3]).await, vec![2]);
        // (b, id) is one of (1, 1), (2, 2), (null, 4) and (1, 3).
        assert_eq!(left(vec![4, 1]).await, vec![2, 5, 6]);
    }

    // Bloom filter pushdown: on-vs-off equivalence
    // Pushdown must never change results. An encoding bug in the probe shows up as
    // rows the bloom filter drops and the row filter keeps, so every case below
    // reads the same file twice and compares. Fixtures spread each row group's
    // values across the whole domain, so min/max statistics cannot prune and any
    // reduction in bytes read is attributable to the bloom filter.

    const ROWS_PER_GROUP: i32 = 20_000;
    const GROUPS: i32 = 3;
    /// Gap between consecutive values in a row group, so a value can be absent from
    /// the file yet still sit inside every row group's min/max range.
    const STRIDE: i32 = 30;

    /// The `i`th value of row group `group`, spread across the whole domain.
    fn interleaved(group: i32, i: i32) -> i32 {
        i * STRIDE + group
    }

    fn field_with_id(name: &str, ty: DataType, id: i32) -> Field {
        Field::new(name, ty, false).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            id.to_string(),
        )]))
    }

    /// Writes one row group per batch, optionally with bloom filters.
    fn write_row_groups(
        path: &str,
        arrow_schema: Arc<ArrowSchema>,
        row_groups: Vec<RecordBatch>,
        with_bloom_filters: bool,
    ) {
        let mut props = WriterProperties::builder().set_compression(Compression::UNCOMPRESSED);
        if with_bloom_filters {
            props = props
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_max_ndv(ROWS_PER_GROUP as u64);
        }

        let file = File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, arrow_schema, Some(props.build())).unwrap();
        for batch in row_groups {
            writer.write(&batch).unwrap();
            // Force a row group boundary so each batch is independently prunable.
            writer.flush().unwrap();
        }
        writer.close().unwrap();
    }

    async fn read_once(
        reader: ArrowReader,
        file_path: &str,
        schema: Arc<Schema>,
        project_field_ids: Vec<i32>,
        predicate: Predicate,
        partition: Option<(Arc<PartitionSpec>, Struct)>,
        deletes: Vec<FileScanTaskDeleteFile>,
    ) -> (Vec<RecordBatch>, u64) {
        let (partition_spec, partition) = partition.unzip();
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(std::fs::metadata(file_path).unwrap().len())
            .with_start(0)
            .with_length(0)
            .with_data_file_path(file_path.to_string())
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(schema.clone())
            .with_project_field_ids(project_field_ids)
            .with_predicate(Some(predicate.bind(schema, true).unwrap()))
            .with_deletes(deletes)
            .with_partition(partition)
            .with_partition_spec(partition_spec)
            .with_case_sensitive(false)
            .build()
            .unwrap();

        let tasks = Box::pin(futures::stream::iter(vec![Ok(task)])) as FileScanTaskStream;
        let result = reader.read(tasks).unwrap();
        let metrics = result.metrics().clone();
        let batches: Vec<RecordBatch> = result.stream().try_collect().await.unwrap();

        (batches, metrics.bytes_read())
    }

    /// Batch boundaries differ when fewer row groups are read, so collapse to a
    /// single batch before comparing. `None` means no rows at all.
    fn collapse(batches: &[RecordBatch]) -> Option<RecordBatch> {
        let first = batches.first()?;
        Some(arrow_select::concat::concat_batches(&first.schema(), batches).unwrap())
    }

    /// Reads the file with pushdown on and off, asserts the rows are identical, and
    /// returns the rows plus (bytes_on, bytes_off).
    async fn assert_pushdown_agrees(
        case: &str,
        file_path: &str,
        schema: Arc<Schema>,
        project_field_ids: Vec<i32>,
        predicate: Predicate,
    ) -> (Option<RecordBatch>, u64, u64) {
        let read = |bloom_enabled| {
            let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
                .with_options(
                    ReaderOptions::builder()
                        .with_bloom_filter_enabled(bloom_enabled)
                        .build(),
                )
                // Keep the fixed footer prefetch small so the byte measurement reflects
                // row group I/O rather than a constant metadata read.
                .with_parquet_options(
                    ParquetReadOptions::builder()
                        .with_metadata_size_hint(8 * 1024)
                        .build(),
                )
                .build();
            read_once(
                reader,
                file_path,
                schema.clone(),
                project_field_ids.clone(),
                predicate.clone(),
                None,
                vec![],
            )
        };
        let (off, bytes_off) = read(false).await;
        let (on, bytes_on) = read(true).await;

        let off = collapse(&off);
        let on = collapse(&on);
        assert_eq!(
            on, off,
            "{case}: bloom filter pushdown changed the rows returned"
        );

        (on, bytes_on, bytes_off)
    }

    fn rows(batch: &Option<RecordBatch>) -> usize {
        batch.as_ref().map_or(0, |b| b.num_rows())
    }

    fn value_schema(iceberg_type: Type) -> Arc<Schema> {
        Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![NestedField::required(1, "v", iceberg_type).into()])
                .build()
                .unwrap(),
        )
    }

    /// Writes a single-column file, one row group per group index.
    fn write_value_fixture(
        path: &str,
        data_type: DataType,
        make_group: impl Fn(i32) -> ArrayRef,
        with_bloom_filters: bool,
    ) {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![field_with_id("v", data_type, 1)]));
        let row_groups = (0..GROUPS)
            .map(|g| RecordBatch::try_new(arrow_schema.clone(), vec![make_group(g)]).unwrap())
            .collect();
        write_row_groups(path, arrow_schema, row_groups, with_bloom_filters);
    }

    /// The core check for one physical encoding: a value that is present must
    /// survive pushdown, and one that is absent must prune every row group. The
    /// first catches a probe that encodes wrongly and drops real rows; the second
    /// catches a probe that silently never prunes.
    async fn assert_prunes_and_agrees(
        case: &str,
        file_path: &str,
        schema: Arc<Schema>,
        present: Datum,
        absent: Datum,
    ) {
        let (on, bytes_on, bytes_off) = assert_pushdown_agrees(
            &format!("{case}/present"),
            file_path,
            schema.clone(),
            vec![1],
            Reference::new("v").equal_to(present),
        )
        .await;
        assert_eq!(rows(&on), 1, "{case}/present: expected one matching row");
        assert!(
            bytes_on < bytes_off,
            "{case}/present: pushdown must skip row groups: {bytes_on} vs {bytes_off}"
        );

        let (on, bytes_on, bytes_off) = assert_pushdown_agrees(
            &format!("{case}/absent"),
            file_path,
            schema,
            vec![1],
            Reference::new("v").equal_to(absent),
        )
        .await;
        assert_eq!(rows(&on), 0, "{case}/absent: expected no matching rows");
        assert!(
            bytes_on * 2 < bytes_off,
            "{case}/absent: pruning every row group should cut reads sharply: \
             {bytes_on} vs {bytes_off}"
        );
    }

    /// Value present in exactly one row group: `interleaved(1, 51)`.
    const PRESENT_INT: i32 = 51 * STRIDE + 1;
    /// Not congruent to any group index mod STRIDE, so absent from the file while
    /// still inside every row group's min/max range.
    const ABSENT_INT: i32 = 7;

    fn int_group(g: i32) -> ArrayRef {
        Arc::new(Int32Array::from(
            (0..ROWS_PER_GROUP)
                .map(|i| interleaved(g, i))
                .collect::<Vec<_>>(),
        ))
    }

    #[tokio::test]
    async fn test_bloom_pushdown_int32_eq() {
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/int32.parquet", tmp.path().to_str().unwrap());
        write_value_fixture(&path, DataType::Int32, int_group, true);

        assert_prunes_and_agrees(
            "int32",
            &path,
            value_schema(Type::Primitive(PrimitiveType::Int)),
            Datum::int(PRESENT_INT),
            Datum::int(ABSENT_INT),
        )
        .await;
    }

    /// `IN` takes a different evaluator path from `eq`: it must keep the row group
    /// when any literal might be present, and prune only when all are absent.
    #[tokio::test]
    async fn test_bloom_pushdown_int32_in() {
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/int32_in.parquet", tmp.path().to_str().unwrap());
        write_value_fixture(&path, DataType::Int32, int_group, true);
        let schema = value_schema(Type::Primitive(PrimitiveType::Int));

        // One present literal keeps its row group; the absent one must not suppress it.
        let (on, bytes_on, bytes_off) = assert_pushdown_agrees(
            "int32_in/mixed",
            &path,
            schema.clone(),
            vec![1],
            Reference::new("v").is_in([Datum::int(PRESENT_INT), Datum::int(ABSENT_INT)]),
        )
        .await;
        assert_eq!(rows(&on), 1);
        assert!(bytes_on < bytes_off, "{bytes_on} vs {bytes_off}");

        // All literals absent: every row group prunes.
        let (on, bytes_on, bytes_off) = assert_pushdown_agrees(
            "int32_in/all_absent",
            &path,
            schema,
            vec![1],
            Reference::new("v").is_in([Datum::int(ABSENT_INT), Datum::int(ABSENT_INT + 1)]),
        )
        .await;
        assert_eq!(rows(&on), 0);
        assert!(bytes_on * 2 < bytes_off, "{bytes_on} vs {bytes_off}");
    }

    #[tokio::test]
    async fn test_bloom_pushdown_string_eq() {
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/string.parquet", tmp.path().to_str().unwrap());
        write_value_fixture(
            &path,
            DataType::Utf8,
            |g| {
                Arc::new(StringArray::from(
                    (0..ROWS_PER_GROUP)
                        .map(|i| format!("{:016}", interleaved(g, i)))
                        .collect::<Vec<_>>(),
                ))
            },
            true,
        );

        assert_prunes_and_agrees(
            "string",
            &path,
            value_schema(Type::Primitive(PrimitiveType::String)),
            Datum::string(format!("{PRESENT_INT:016}")),
            Datum::string(format!("{ABSENT_INT:016}")),
        )
        .await;
    }

    /// Decimal precision decides the Parquet physical type, and the probe has to be
    /// encoded to match: precision 9 -> INT32, 15 -> INT64, 25 -> FIXED_LEN_BYTE_ARRAY.
    /// Each width is a separate arm of `check_in_bloom_filter`.
    async fn check_decimal_width(name: &str, precision: u32) {
        const SCALE: u32 = 2;
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/{name}.parquet", tmp.path().to_str().unwrap());

        write_value_fixture(
            &path,
            DataType::Decimal128(precision as u8, SCALE as i8),
            |g| {
                let values: Vec<i128> = (0..ROWS_PER_GROUP)
                    .map(|i| i128::from(interleaved(g, i)))
                    .collect();
                Arc::new(
                    Decimal128Array::from(values)
                        .with_precision_and_scale(precision as u8, SCALE as i8)
                        .unwrap(),
                )
            },
            true,
        );

        let datum = |mantissa: i32| {
            Datum::decimal_with_precision(
                crate::spec::decimal_utils::decimal_from_i128_with_scale(
                    i128::from(mantissa),
                    SCALE,
                ),
                precision,
            )
            .unwrap()
        };

        assert_prunes_and_agrees(
            name,
            &path,
            value_schema(Type::Primitive(PrimitiveType::Decimal {
                precision,
                scale: SCALE,
            })),
            datum(PRESENT_INT),
            datum(ABSENT_INT),
        )
        .await;
    }

    #[tokio::test]
    async fn test_bloom_pushdown_decimal_int32() {
        check_decimal_width("decimal_int32", 9).await;
    }

    #[tokio::test]
    async fn test_bloom_pushdown_decimal_int64() {
        check_decimal_width("decimal_int64", 15).await;
    }

    #[tokio::test]
    async fn test_bloom_pushdown_decimal_fixed_len_byte_array() {
        check_decimal_width("decimal_flba", 25).await;
    }

    /// Widening a decimal's precision does not rewrite existing files, so the file
    /// keeps its original physical width while the bound literal arrives at the new
    /// precision. Deriving the probe encoding from the schema instead of the file
    /// would miss every entry the writer inserted and prune matching row groups.
    #[tokio::test]
    async fn test_bloom_pushdown_decimal_widened_precision() {
        const SCALE: u32 = 2;
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/decimal_widened.parquet", tmp.path().to_str().unwrap());

        // File written at precision 9 -> INT32.
        write_value_fixture(
            &path,
            DataType::Decimal128(9, SCALE as i8),
            |g| {
                let values: Vec<i128> = (0..ROWS_PER_GROUP)
                    .map(|i| i128::from(interleaved(g, i)))
                    .collect();
                Arc::new(
                    Decimal128Array::from(values)
                        .with_precision_and_scale(9, SCALE as i8)
                        .unwrap(),
                )
            },
            true,
        );

        // Table schema has since widened to precision 30.
        let schema = value_schema(Type::Primitive(PrimitiveType::Decimal {
            precision: 30,
            scale: SCALE,
        }));
        let datum = |mantissa: i32| {
            Datum::decimal_with_precision(
                crate::spec::decimal_utils::decimal_from_i128_with_scale(
                    i128::from(mantissa),
                    SCALE,
                ),
                30,
            )
            .unwrap()
        };

        assert_prunes_and_agrees(
            "decimal_widened",
            &path,
            schema,
            datum(PRESENT_INT),
            datum(ABSENT_INT),
        )
        .await;
    }

    /// `Sbbf` hashes raw IEEE bytes, so `-0.0` and `0.0` are distinct entries. Arrow's
    /// float equality is bitwise too, for an independent reason: `ArrowNativeTypeOp::is_eq`
    /// implements total-order (`total_cmp`) semantics as `to_bits() == to_bits()`, so
    /// `-0.0 != 0.0` and `NaN == NaN` there. That agreement is what makes it safe to prune
    /// a row group holding only the opposite zero: if `is_eq` ever became IEEE-lenient,
    /// those pruned rows would be rows the row filter should have returned. A probe that
    /// canonicalized the sign instead only over-keeps, costing pruning rather than
    /// correctness — but it would also hide such a change from this test.
    ///
    /// Each row group pairs its zero with a larger filler value so its min/max range spans
    /// the other zero. Neither statistics path can prune it, so the bloom-off read really
    /// does evaluate `is_eq` against `ROWS_PER_GROUP - 1` copies of the opposite zero: that
    /// arm is the control pinning arrow's semantics, and IEEE-lenient equality would double
    /// the row count it returns. Pairing with a filler also avoids relying on the writer
    /// widening a single-value group's bounds to `[-0.0, +0.0]`.
    #[tokio::test]
    async fn test_bloom_pushdown_float_signed_zero() {
        const FILLER: f32 = 5.0;
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/float_zero.parquet", tmp.path().to_str().unwrap());

        // Row group 0 holds -0.0 and never +0.0; row group 1 the reverse; row group 2
        // neither zero.
        write_value_fixture(
            &path,
            DataType::Float32,
            |g| {
                let zero = match g {
                    0 => -0.0f32,
                    1 => 0.0f32,
                    _ => 7.5f32,
                };
                let mut values = vec![zero; ROWS_PER_GROUP as usize - 1];
                values.push(FILLER);
                Arc::new(Float32Array::from(values))
            },
            true,
        );

        let schema = value_schema(Type::Primitive(PrimitiveType::Float));
        let zero_rows = ROWS_PER_GROUP as usize - 1;

        for (label, probe) in [("positive_zero", 0.0f32), ("negative_zero", -0.0f32)] {
            let (on, _, _) = assert_pushdown_agrees(
                label,
                &path,
                schema.clone(),
                vec![1],
                Reference::new("v").equal_to(Datum::float(probe)),
            )
            .await;
            // Only the group holding this exact zero matches, on both paths.
            assert_eq!(
                rows(&on),
                zero_rows,
                "{label}: expected only the row group holding this zero to match"
            );
        }
    }

    /// A file with no bloom filters at all must read identically with the option on,
    /// exercising the conservative might-match path end to end.
    #[tokio::test]
    async fn test_bloom_pushdown_file_without_bloom_filters() {
        let tmp = TempDir::new().unwrap();
        let path = format!("{}/no_filters.parquet", tmp.path().to_str().unwrap());
        write_value_fixture(&path, DataType::Int32, int_group, false);

        let (on, _, _) = assert_pushdown_agrees(
            "no_filters",
            &path,
            value_schema(Type::Primitive(PrimitiveType::Int)),
            vec![1],
            Reference::new("v").equal_to(Datum::int(PRESENT_INT)),
        )
        .await;
        assert_eq!(rows(&on), 1);
    }

    /// Writes a file that stores only field 1 (`a`), with values 1, 2, 3.
    fn write_file_without_b() -> (String, TempDir) {
        let tmp_dir = TempDir::new().unwrap();
        let file_path = format!("{}/1.parquet", tmp_dir.path().to_str().unwrap());
        let arrow_schema = Arc::new(ArrowSchema::new(vec![field_with_id(
            "a",
            DataType::Int64,
            1,
        )]));
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(Int64Array::from(
            vec![1, 2, 3],
        ))])
        .unwrap();
        write_row_groups(&file_path, arrow_schema, vec![batch], false);
        (file_path, tmp_dir)
    }

    fn schema_with_b(b: NestedField) -> SchemaRef {
        Arc::new(
            Schema::builder()
                .with_schema_id(1)
                .with_fields(vec![
                    NestedField::required(1, "a", Type::Primitive(PrimitiveType::Long)).into(),
                    b.into(),
                ])
                .build()
                .unwrap(),
        )
    }

    /// Reads the file from [`write_file_without_b`], in which `b` reads as 7 on every row through
    /// `schema` or `partition`, and asserts the rows each predicate keeps. Each predicate, and each
    /// equality delete on `b`, must keep or drop all three rows as if `b` were stored as 7.
    async fn assert_absent_b_reads_as_7(
        schema: SchemaRef,
        partition: Option<(Arc<PartitionSpec>, Struct)>,
        cases: Vec<(Predicate, usize)>,
    ) {
        let (file_path, tmp_dir) = write_file_without_b();
        let read = async |row_selection_enabled, predicate, deletes| {
            let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
                .with_options(
                    ReaderOptions::builder()
                        .with_row_selection_enabled(row_selection_enabled)
                        .build(),
                )
                .build();
            let (batches, _) = read_once(
                reader,
                &file_path,
                schema.clone(),
                vec![1, 2],
                predicate,
                partition.clone(),
                deletes,
            )
            .await;
            batches
        };

        let batches = read(false, Predicate::AlwaysTrue, vec![]).await;
        assert_eq!(
            batches[0].column(1).as_primitive::<Int64Type>().values(),
            &[7, 7, 7]
        );

        // The keep predicate for a deleted value `v` is `b IS NULL OR b != v`, and `b IS NOT NULL`
        // for a deleted null.
        let delete_field = Field::new("b", DataType::Int64, true).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID_META_KEY.to_string(),
            "2".to_string(),
        )]));
        let delete_schema = Arc::new(ArrowSchema::new(vec![delete_field]));
        let deletes: Vec<_> = [(Some(7), 0), (Some(5), 3), (None, 3)]
            .into_iter()
            .enumerate()
            .map(|(i, (deleted_b, rows))| {
                let delete_path =
                    format!("{}/eq-del-{i}.parquet", tmp_dir.path().to_str().unwrap());
                let batch = RecordBatch::try_new(delete_schema.clone(), vec![Arc::new(
                    Int64Array::from(vec![deleted_b]),
                )])
                .unwrap();
                write_row_groups(&delete_path, delete_schema.clone(), vec![batch], false);
                let delete = FileScanTaskDeleteFile::builder()
                    .with_file_size_in_bytes(std::fs::metadata(&delete_path).unwrap().len())
                    .with_file_path(delete_path)
                    .with_file_type(DataContentType::EqualityDeletes)
                    .with_file_format(DataFileFormat::Parquet)
                    .with_partition_spec_id(0)
                    .with_equality_ids(Some(vec![2]))
                    .build()
                    .unwrap();
                (deleted_b, delete, rows)
            })
            .collect();

        for row_selection_enabled in [false, true] {
            for (predicate, expected) in &cases {
                let batches = read(row_selection_enabled, predicate.clone(), vec![]).await;
                let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
                assert_eq!(
                    rows, *expected,
                    "{predicate}, row_selection_enabled = {row_selection_enabled}"
                );
            }
            for (deleted_b, delete, expected) in &deletes {
                let batches = read(row_selection_enabled, Predicate::AlwaysTrue, vec![
                    delete.clone(),
                ])
                .await;
                let rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
                assert_eq!(
                    rows, *expected,
                    "equality delete on b = {deleted_b:?}, row_selection_enabled = {row_selection_enabled}"
                );
            }
        }
    }

    /// A file written before column `b` was added with `initial-default` 7.
    #[tokio::test]
    async fn test_predicate_on_absent_column_uses_initial_default() {
        let schema = schema_with_b(
            NestedField::optional(2, "b", Type::Primitive(PrimitiveType::Long))
                .with_initial_default(Literal::long(7)),
        );
        let b = || Reference::new("b");
        assert_absent_b_reads_as_7(schema, None, vec![
            (b().equal_to(Datum::long(7)), 3),
            (b().is_not_null(), 3),
            (b().is_in([Datum::long(7), Datum::long(8)]), 3),
            (b().greater_than(Datum::long(5)), 3),
            (b().equal_to(Datum::long(8)), 0),
            (b().is_null(), 0),
        ])
        .await;
    }

    /// A file that doesn't store its identity partition column `b`, as after a Hive migration or
    /// `add_files`, with partition value 7.
    #[tokio::test]
    async fn test_predicate_on_absent_identity_partition_column_uses_partition_value() {
        let schema = schema_with_b(NestedField::optional(
            2,
            "b",
            Type::Primitive(PrimitiveType::Long),
        ));
        let partition_spec = PartitionSpec::builder(schema.clone())
            .add_partition_field("b", "b", Transform::Identity)
            .unwrap()
            .build()
            .unwrap();
        let partition = Struct::from_iter([Some(Literal::long(7))]);
        let b = || Reference::new("b");
        assert_absent_b_reads_as_7(schema, Some((Arc::new(partition_spec), partition)), vec![
            (b().equal_to(Datum::long(7)), 3),
            (b().is_not_null(), 3),
            (b().equal_to(Datum::long(8)), 0),
            (b().is_null(), 0),
        ])
        .await;
    }

    async fn assert_folded_nested_predicates(predicate: Predicate) {
        use arrow_array::StructArray;
        use arrow_schema::Fields;

        let long = || Type::Primitive(PrimitiveType::Long);
        let schema = Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(
                        1,
                        "s",
                        Type::Struct(StructType::new(vec![
                            NestedField::required(2, "x", long()).into(),
                            NestedField::required(3, "y", long()).into(),
                        ])),
                    )
                    .into(),
                    NestedField::required(4, "id", long()).into(),
                    NestedField::required(5, "other", long()).into(),
                    NestedField::optional(6, "b", long())
                        .with_initial_default(Literal::long(7))
                        .into(),
                ])
                .build()
                .unwrap(),
        );
        let fields = Fields::from(vec![
            field_with_id("x", DataType::Int64, 2),
            field_with_id("y", DataType::Int64, 3),
        ]);
        let file_schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("s", DataType::Struct(fields.clone()), 1),
            field_with_id("id", DataType::Int64, 4),
            field_with_id("other", DataType::Int64, 5),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StructArray::new(
                fields,
                vec![
                    Arc::new(Int64Array::from(vec![10, 20])),
                    Arc::new(Int64Array::from(vec![30, 40])),
                ],
                None,
            )),
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int64Array::from(vec![2, 1])),
        ];
        let batch = RecordBatch::try_new(file_schema.clone(), columns).unwrap();
        let dir = TempDir::new().unwrap();
        let path = format!("{}/1.parquet", dir.path().display());
        write_row_groups(&path, file_schema, vec![batch], false);

        let reader = ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current()).build();
        let (batches, _) = read_once(reader, &path, schema, vec![4], predicate, None, vec![]).await;
        let ids: Vec<_> = batches
            .iter()
            .flat_map(|batch| batch.column(0).as_primitive::<Int64Type>().iter())
            .collect();
        assert_eq!(ids, vec![Some(1)]);
    }

    #[tokio::test]
    async fn folded_nested_predicates_with_other_column() {
        // The stale index for `id` points to `other` when projected and is out of bounds otherwise.
        let predicate = Reference::new("b")
            .equal_to(Datum::long(7))
            .or(Reference::new("s.x").equal_to(Datum::long(0)))
            .or(Reference::new("s.y").equal_to(Datum::long(0)))
            .or(Reference::new("other").equal_to(Datum::long(0)))
            .and(Reference::new("id").equal_to(Datum::long(1)));
        assert_folded_nested_predicates(predicate).await;
    }

    #[tokio::test]
    async fn folded_nested_predicates_without_other_column() {
        let predicate = Reference::new("b")
            .equal_to(Datum::long(7))
            .or(Reference::new("s.x").equal_to(Datum::long(0)))
            .or(Reference::new("s.y").equal_to(Datum::long(0)))
            .and(Reference::new("id").equal_to(Datum::long(1)));
        assert_folded_nested_predicates(predicate).await;
    }

    #[tokio::test]
    async fn folded_nested_predicates_control() {
        assert_folded_nested_predicates(Reference::new("id").equal_to(Datum::long(1))).await;
    }
}
