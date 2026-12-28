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

use std::collections::HashMap;
use std::sync::Arc;

use typed_builder::TypedBuilder;

use super::{FormatVersion, ManifestContentType, PartitionSpec, Schema};
use crate::error::{Result, invalid_data};
use crate::spec::{PartitionField, SchemaId, SchemaRef};

/// Meta data of a manifest that is stored in the key-value metadata of the Avro file
#[derive(Debug, PartialEq, Clone, Eq, TypedBuilder)]
pub struct ManifestMetadata {
    /// The table schema at the time the manifest
    /// was written
    pub schema: SchemaRef,
    /// ID of the schema used to write the manifest as a string
    pub schema_id: SchemaId,
    /// The partition spec used to write the manifest
    pub partition_spec: PartitionSpec,
    /// Table format version number of the manifest as a string
    pub format_version: FormatVersion,
    /// Type of content files tracked by the manifest: “data” or “deletes”
    pub content: ManifestContentType,
}

impl ManifestMetadata {
    /// Parse from metadata in avro file.
    pub fn parse(meta: &HashMap<String, Vec<u8>>) -> Result<Self> {
        let schema = Arc::new({
            let bs = meta.get("schema").ok_or_else(|| {
                invalid_data!("schema is required in manifest metadata but not found")
            })?;
            serde_json::from_slice::<Schema>(bs).map_err(|err| {
                invalid_data!("Fail to parse schema in manifest metadata").with_source(err)
            })?
        });
        let schema_id: SchemaId = meta
            .get("schema-id")
            .map(|bs| {
                String::from_utf8_lossy(bs).parse().map_err(|err| {
                    invalid_data!("Fail to parse schema id in manifest metadata").with_source(err)
                })
            })
            .transpose()?
            .unwrap_or(schema.schema_id());
        let partition_spec = {
            let fields = {
                let bs = meta.get("partition-spec").ok_or_else(|| {
                    invalid_data!("partition-spec is required in manifest metadata but not found")
                })?;
                serde_json::from_slice::<Vec<PartitionField>>(bs).map_err(|err| {
                    invalid_data!("Fail to parse partition spec in manifest metadata")
                        .with_source(err)
                })?
            };
            let spec_id = meta
                .get("partition-spec-id")
                .map(|bs| {
                    String::from_utf8_lossy(bs).parse().map_err(|err| {
                        invalid_data!("Fail to parse partition spec id in manifest metadata")
                            .with_source(err)
                    })
                })
                .transpose()?
                .unwrap_or(0);
            PartitionSpec::from_written(spec_id, fields)?
        };
        let format_version = if let Some(bs) = meta.get("format-version") {
            serde_json::from_slice::<FormatVersion>(bs).map_err(|err| {
                invalid_data!("Fail to parse format version in manifest metadata").with_source(err)
            })?
        } else {
            FormatVersion::V1
        };
        let content = if let Some(v) = meta.get("content") {
            let v = String::from_utf8_lossy(v);
            v.parse()?
        } else {
            ManifestContentType::Data
        };
        Ok(ManifestMetadata {
            schema,
            schema_id,
            partition_spec,
            format_version,
            content,
        })
    }

    /// Get the schema of table at the time manifest was written
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Get the ID of schema used to write the manifest
    pub fn schema_id(&self) -> SchemaId {
        self.schema_id
    }

    /// Get the partition spec used to write manifest
    pub fn partition_spec(&self) -> &PartitionSpec {
        &self.partition_spec
    }

    /// Get the table format version
    pub fn format_version(&self) -> &FormatVersion {
        &self.format_version
    }

    /// Get the type of content files tracked by manifest
    pub fn content(&self) -> &ManifestContentType {
        &self.content
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn metadata_without_schema_id() -> HashMap<String, Vec<u8>> {
        HashMap::from([
            (
                "schema".to_string(),
                br#"{"type":"struct","schema-id":3,"fields":[]}"#.to_vec(),
            ),
            ("partition-spec".to_string(), b"[]".to_vec()),
            ("partition-spec-id".to_string(), b"0".to_vec()),
            ("format-version".to_string(), b"2".to_vec()),
            ("content".to_string(), b"data".to_vec()),
        ])
    }

    #[test]
    fn test_parse_takes_schema_id_from_schema_when_key_is_missing() {
        let metadata = ManifestMetadata::parse(&metadata_without_schema_id()).unwrap();

        assert_eq!(metadata.schema_id(), 3);
    }

    #[test]
    fn test_parse_prefers_schema_id_key_over_schema() {
        let mut meta = metadata_without_schema_id();
        meta.insert("schema-id".to_string(), b"5".to_vec());

        assert_eq!(ManifestMetadata::parse(&meta).unwrap().schema_id(), 5);
    }

    #[rstest]
    #[case::two_time_granularities_of_one_column(
        r#"[{"name":"ts_day","transform":"day","source-id":1,"field-id":1000},
            {"name":"ts_hour","transform":"hour","source-id":1,"field-id":1001}]"#
    )]
    #[case::field_named_after_its_source_column(
        r#"[{"name":"id","transform":"bucket[4]","source-id":2,"field-id":1000}]"#
    )]
    fn test_parse_binds_partition_spec_produced_by_spec_evolution(#[case] fields: &str) {
        let schema = r#"{"type":"struct","schema-id":0,"fields":[
            {"id":1,"name":"ts","required":true,"type":"timestamptz"},
            {"id":2,"name":"id","required":true,"type":"long"}]}"#;
        let meta = HashMap::from([
            ("schema".to_string(), schema.as_bytes().to_vec()),
            ("partition-spec".to_string(), fields.as_bytes().to_vec()),
            ("partition-spec-id".to_string(), b"1".to_vec()),
            ("format-version".to_string(), b"2".to_vec()),
            ("content".to_string(), b"data".to_vec()),
        ]);

        let metadata = ManifestMetadata::parse(&meta).unwrap();

        let expected = ManifestMetadata {
            schema: Arc::new(serde_json::from_str(schema).unwrap()),
            schema_id: 0,
            partition_spec: serde_json::from_str(&format!(r#"{{"spec-id":1,"fields":{fields}}}"#))
                .unwrap(),
            format_version: FormatVersion::V2,
            content: ManifestContentType::Data,
        };
        assert_eq!(metadata, expected);
    }

    /// The metadata of a manifest with `fields` as its partition spec, under a schema with the
    /// columns `id` (2) and `ts` (4) of a table that has dropped 1 and 3.
    fn metadata_after_dropping_columns(fields: &str) -> HashMap<String, Vec<u8>> {
        let schema = r#"{"type":"struct","schema-id":2,"fields":[
            {"id":2,"name":"id","required":true,"type":"long"},
            {"id":4,"name":"ts","required":false,"type":"string"}]}"#;
        HashMap::from([
            ("schema".to_string(), schema.as_bytes().to_vec()),
            ("partition-spec".to_string(), fields.as_bytes().to_vec()),
            ("partition-spec-id".to_string(), b"0".to_vec()),
            ("format-version".to_string(), b"2".to_vec()),
            ("content".to_string(), b"data".to_vec()),
        ])
    }

    #[rstest]
    #[case::identity(r#"[{"name":"g","transform":"identity","source-id":1,"field-id":1000}]"#)]
    #[case::day(r#"[{"name":"g_day","transform":"day","source-id":1,"field-id":1000}]"#)]
    #[case::beside_a_column_that_is_there(
        r#"[{"name":"g","transform":"truncate[3]","source-id":1,"field-id":1000},
            {"name":"id_bucket","transform":"bucket[4]","source-id":2,"field-id":1001}]"#
    )]
    #[case::name_given_to_another_column(
        r#"[{"name":"ts","transform":"identity","source-id":3,"field-id":1000}]"#
    )]
    fn test_parse_accepts_a_spec_whose_source_column_was_dropped(#[case] fields: &str) {
        let metadata = ManifestMetadata::parse(&metadata_after_dropping_columns(fields)).unwrap();

        let expected: PartitionSpec =
            serde_json::from_str(&format!(r#"{{"spec-id":0,"fields":{fields}}}"#)).unwrap();
        assert_eq!(metadata.partition_spec(), &expected);
    }

    #[rstest]
    #[case::name(
        r#"[{"name":"g","transform":"identity","source-id":1,"field-id":1000},
            {"name":"g","transform":"bucket[4]","source-id":2,"field-id":1001}]"#,
        "Cannot use partition name more than once: g"
    )]
    #[case::field_id(
        r#"[{"name":"g","transform":"identity","source-id":1,"field-id":1000},
            {"name":"h","transform":"bucket[4]","source-id":2,"field-id":1000}]"#,
        "Cannot use field id more than once in one PartitionSpec: 1000"
    )]
    fn test_parse_rejects_a_spec_that_repeats(#[case] fields: &str, #[case] message: &str) {
        let error = ManifestMetadata::parse(&metadata_after_dropping_columns(fields)).unwrap_err();

        assert_eq!(error.message(), message);
    }
}
