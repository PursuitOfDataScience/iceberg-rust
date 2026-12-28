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

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;

use crate::Result;
use crate::spec::TableMetadata;
use crate::table::Table;
use crate::transaction::action::{ActionCommit, StatelessAction};

type MakeUpdates = dyn Fn(Table) -> BoxFuture<'static, Result<ActionCommit>> + Send + Sync;

/// A transaction action for changes to the metadata that no other action makes.
///
/// The updates come from a function of the table's metadata. That is the metadata loaded for
/// the commit, with the transaction's earlier actions applied, and the function runs again when
/// the commit is retried on newer metadata. The requirements it returns have to cover what it
/// derived the updates from: a catalog applies them if the requirements hold.
#[derive(Clone)]
pub struct CustomAction {
    make: Arc<MakeUpdates>,
}

impl CustomAction {
    /// Creates an action that commits what `make` returns.
    pub fn new(
        make: impl Fn(&TableMetadata) -> Result<ActionCommit> + Send + Sync + 'static,
    ) -> Self {
        Self {
            make: Arc::new(move |table| {
                let commit = make(table.metadata());
                Box::pin(async { commit })
            }),
        }
    }

    /// Creates an action that commits what `make` returns, where that takes more than the
    /// metadata, such as the manifests of a snapshot.
    ///
    /// An action without updates or requirements checks something. Before an
    /// [`OverwriteAction`](crate::transaction::OverwriteAction) it can compare the files of the
    /// table being committed to with those that the overwrite was planned from, and fail with
    /// [`CommitErrorKind::Conflict`](crate::CommitErrorKind::Conflict). The overwrite requires
    /// that its branch does not move after that.
    pub fn with_table<F, Fut>(make: F) -> Self
    where
        F: Fn(Table) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ActionCommit>> + Send + 'static,
    {
        Self {
            make: Arc::new(move |table| Box::pin(make(table))),
        }
    }
}

impl fmt::Debug for CustomAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomAction").finish_non_exhaustive()
    }
}

#[async_trait]
impl StatelessAction for CustomAction {
    async fn commit(&self, table: &Table) -> Result<ActionCommit> {
        (self.make)(table.clone()).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::CustomAction;
    use crate::catalog::MockCatalog;
    use crate::memory::tests::new_memory_catalog;
    use crate::spec::{
        NestedField, PrimitiveType, Schema, Transform, Type, UnboundPartitionField,
        UnboundPartitionSpec,
    };
    use crate::table::Table;
    use crate::test_utils::data_file;
    use crate::transaction::tests::{
        make_v2_table, make_v3_minimal_table_in_catalog, with_retry_properties,
    };
    use crate::transaction::{ActionCommit, ApplyTransactionAction, Transaction};
    use crate::{
        Catalog, CommitErrorKind, Error, ErrorKind, NamespaceIdent, TableCreation,
        TableRequirement, TableUpdate,
    };

    fn schema(fields: &[(i32, &str)]) -> Schema {
        let fields = fields.iter().map(|(id, name)| {
            Arc::new(NestedField::optional(
                *id,
                *name,
                Type::Primitive(PrimitiveType::Long),
            ))
        });
        Schema::builder().with_fields(fields).build().unwrap()
    }

    #[tokio::test]
    async fn an_append_uses_the_schema_that_the_same_transaction_sets() {
        let catalog = new_memory_catalog().await;
        let ns = NamespaceIdent::new("ns".to_string());
        catalog
            .create_namespace(&ns, Default::default())
            .await
            .unwrap();
        let by_a = UnboundPartitionSpec::builder()
            .add_partition_field(
                UnboundPartitionField::builder()
                    .source_ids(vec![1])
                    .name("a".to_string())
                    .transform(Transform::Identity)
                    .build()
                    .unwrap(),
            )
            .unwrap()
            .build();
        let creation = TableCreation::builder()
            .name("t".to_string())
            .schema(schema(&[(1, "a")]))
            .partition_spec(by_a)
            .build();
        let table = catalog.create_table(&ns, creation).await.unwrap();

        let rename = CustomAction::new(|metadata| {
            let updates = vec![
                TableUpdate::AddSchema {
                    schema: schema(&[(1, "b")]),
                },
                TableUpdate::SetCurrentSchema { schema_id: -1 },
            ];
            let requirements = vec![TableRequirement::CurrentSchemaIdMatch {
                current_schema_id: metadata.current_schema_id(),
            }];
            Ok(ActionCommit::new(updates, requirements))
        });
        let tx = rename.apply(Transaction::new(&table)).unwrap();
        let append = tx
            .fast_append()
            .add_data_files(vec![data_file(&table, "1.parquet", 1)]);
        let table = append.apply(tx).unwrap().commit(&catalog).await.unwrap();

        let metadata = table.metadata();
        assert!(metadata.current_schema().field_by_name("b").is_some());
        let snapshot = metadata.current_snapshot().unwrap();
        assert_eq!(snapshot.schema_id(), Some(metadata.current_schema_id()));
        assert_eq!(metadata.current_schema_id(), 1);
    }

    #[tokio::test]
    async fn a_check_stops_the_transaction_it_is_part_of() {
        let catalog = new_memory_catalog().await;
        let table = make_v3_minimal_table_in_catalog(&catalog).await;
        let append = |table: &Table, path: &str| {
            let one_manifest_at_most = CustomAction::with_table(|table| async move {
                if let Some(snapshot) = table.metadata().current_snapshot() {
                    let manifests = table.manifest_list_reader(snapshot).load().await?;
                    if manifests.entries().len() > 1 {
                        let conflict = ErrorKind::Commit(CommitErrorKind::Conflict);
                        return Err(Error::new(conflict, "too many manifests"));
                    }
                }
                Ok(ActionCommit::new(vec![], vec![]))
            });
            let tx = one_manifest_at_most.apply(Transaction::new(table)).unwrap();
            let files = vec![data_file(table, path, 1)];
            tx.fast_append().add_data_files(files).apply(tx).unwrap()
        };

        let first = append(&table, "1.parquet").commit(&catalog).await.unwrap();
        // The check looks at the table of the commit, not at the one the transaction is made from.
        let stale = append(&table, "3.parquet");
        append(&first, "2.parquet").commit(&catalog).await.unwrap();
        let err = stale.commit(&catalog).await.unwrap_err();
        assert_eq!(err.message(), "too many manifests");
        let table = catalog.load_table(table.identifier()).await.unwrap();
        assert_eq!(table.metadata().snapshots().len(), 2);
    }

    #[tokio::test]
    async fn the_updates_are_made_again_for_a_retry() {
        let table = with_retry_properties(make_v2_table(), "3");
        let mut catalog = MockCatalog::new();
        let loaded = table.clone();
        catalog.expect_load_table().returning_st(move |_| {
            let loaded = loaded.clone();
            Box::pin(async move { Ok(loaded) })
        });
        catalog.expect_update_table().returning_st(|_| {
            Box::pin(async {
                Err(
                    Error::new(ErrorKind::Commit(CommitErrorKind::Conflict), "changed")
                        .with_retryable(true),
                )
            })
        });

        let calls = Arc::new(AtomicU32::new(0));
        let counted = calls.clone();
        let action = CustomAction::new(move |_| {
            counted.fetch_add(1, Ordering::Relaxed);
            let location = "s3://bucket/other".to_string();
            Ok(ActionCommit::new(
                vec![TableUpdate::SetLocation { location }],
                vec![],
            ))
        });
        let tx = action.apply(Transaction::new(&table)).unwrap();
        assert!(tx.commit(&catalog).await.is_err());
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }
}
