//! The nodes of result modes `parquet` and `stream` in the codec and in the plan of a query.

mod parquet {
    use crate::result_parquet::*;
    use std::path::PathBuf;
    use std::sync::Arc;

    use crate::distributed::bio_phys_codec::BioRangesPhysicalCodec;
    use crate::distributed::dist_options::{DistOptions, ResultMode};
    use crate::distributed::dist_payload::{Cols, DistOp, DistPayload, DistQuery, TableRef};
    use crate::distributed::dist_provider::DistBioProvider;
    use datafusion::arrow::array::{ArrayRef, Int32Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::catalog::TableProvider;
    use datafusion::common::Result;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::physical_plan::{displayable, ExecutionPlan};
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use crate::datafusion_bio_function_ranges::BioSessionExt;
    use crate::result_sink::{normalized_columns, result_mode_schema};
    use crate::test_util::parquet_dir;

    fn cols() -> Cols {
        Cols("contig".into(), "pos_start".into(), "pos_end".into())
    }

    /// An overlap result as the kernel emits it (`left_*`, `right_*` columns), in two partitions.
    fn overlap_input() -> Arc<dyn ExecutionPlan> {
        let side = |prefix: &str| {
            vec![
                Field::new(format!("{prefix}_contig"), DataType::Utf8, false),
                Field::new(format!("{prefix}_pos_start"), DataType::Int32, false),
                Field::new(format!("{prefix}_pos_end"), DataType::Int32, false),
            ]
        };
        let schema = Arc::new(Schema::new([side("left"), side("right")].concat()));
        let chrom = Arc::new(StringArray::from(vec!["chr1", "chr2"])) as ArrayRef;
        let int = Arc::new(Int32Array::from(vec![10, 20])) as ArrayRef;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::clone(&chrom), Arc::clone(&int), Arc::clone(&int), chrom, Arc::clone(&int), int],
        )
        .unwrap();
        let partitions = vec![vec![batch], vec![]];
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, schema, None).unwrap())
    }

    #[test]
    fn result_parquet_exec_round_trips_through_the_codec() {
        let dir = PathBuf::from("/tmp/bench output/run");
        let columns = normalized_columns(DistOp::Overlap, &cols());
        let node: Arc<dyn ExecutionPlan> = Arc::new(
            ResultParquetExec::try_new(overlap_input(), DistOp::Overlap, columns.clone(), dir.clone()).unwrap(),
        );
        let codec = BioRangesPhysicalCodec::default();
        let proto = PhysicalPlanNode::try_from_physical_plan(Arc::clone(&node), &codec).unwrap();
        let decoded = proto.try_into_physical_plan(&SessionContext::new().task_ctx(), &codec).unwrap();
        let parquet = decoded.downcast_ref::<ResultParquetExec>().unwrap();
        assert_eq!(parquet.op(), DistOp::Overlap);
        assert_eq!(parquet.columns(), &columns);
        assert_eq!(parquet.dir(), dir.as_path());
        let line = |plan: &dyn ExecutionPlan| displayable(plan).one_line().to_string();
        assert_eq!(line(decoded.as_ref()), line(node.as_ref()));
        assert_eq!(line(node.as_ref()).trim_end(), "ResultParquetExec: op=overlap");
    }

    async fn overlap_plan(options: DistOptions) -> Result<Arc<dyn ExecutionPlan>> {
        let tmp = tempfile::tempdir().unwrap();
        let a = parquet_dir(&tmp.path().join("a"), 400, 1);
        let b = parquet_dir(&tmp.path().join("b"), 200, 9);
        let payload = DistPayload::Overlap {
            left: TableRef::new("df1", &a),
            right: TableRef::new("df2", &b),
            cols: cols(),
            strict: true,
        };
        let mut options = options;
        options.index_dir = tmp.path().join("index");
        let provider = DistBioProvider::build(DistQuery { payload, options }).await?;
        let ctx = SessionContext::new_with_bio(crate::distributed::config::bio_session_config());
        provider.scan(&ctx.state(), None, &[], None).await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parquet_mode_plan_has_the_parquet_writer_on_top() {
        let options = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Parquet)
            .with_parquet_dir(PathBuf::from("/tmp/bench-output-run"));
        let plan = overlap_plan(options).await.unwrap();
        let text = displayable(plan.as_ref()).indent(false).to_string();
        assert_eq!(plan.name(), "ResultParquetExec", "{text}");
        assert_eq!(plan.schema(), result_mode_schema());
        assert!(!text.contains("ResultSinkExec"), "{text}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parquet_mode_without_dir_fails_at_planning() {
        let options = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Parquet);
        let err = overlap_plan(options).await.unwrap_err();
        assert!(err.to_string().contains("parquet directory"), "{err}");
    }
}

mod stream {
    use crate::result_stream::*;
    use std::sync::Arc;

    use crate::distributed::bio_phys_codec::BioRangesPhysicalCodec;
    use crate::distributed::dist_options::{DistOptions, ResultMode, StreamEndpoint};
    use crate::distributed::dist_payload::{Cols, DistOp, DistPayload, DistQuery, TableRef};
    use crate::distributed::dist_provider::DistBioProvider;
    use datafusion::arrow::array::{ArrayRef, Int32Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::catalog::TableProvider;
    use datafusion::common::Result;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::physical_plan::{displayable, ExecutionPlan};
    use datafusion::prelude::SessionContext;
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use crate::datafusion_bio_function_ranges::BioSessionExt;
    use crate::result_sink::{normalized_columns, result_mode_schema};
    use crate::test_util::parquet_dir;

    fn cols() -> Cols {
        Cols("contig".into(), "pos_start".into(), "pos_end".into())
    }

    /// An overlap result as the kernel emits it (`left_*`, `right_*` columns), in three
    /// partitions, one of them empty.
    fn overlap_input() -> Arc<dyn ExecutionPlan> {
        let side = |prefix: &str| {
            vec![
                Field::new(format!("{prefix}_contig"), DataType::Utf8, false),
                Field::new(format!("{prefix}_pos_start"), DataType::Int32, false),
                Field::new(format!("{prefix}_pos_end"), DataType::Int32, false),
            ]
        };
        let schema = Arc::new(Schema::new([side("left"), side("right")].concat()));
        let batch = |seed: i32, n: i32| {
            let chrom = |k: i32| {
                Arc::new(StringArray::from_iter_values((0..n).map(|i| format!("chr{}", (seed + i + k) % 3 + 1))))
                    as ArrayRef
            };
            let int = |k: i32| Arc::new(Int32Array::from_iter_values((0..n).map(|i| seed * 100 + i + k))) as ArrayRef;
            RecordBatch::try_new(Arc::clone(&schema), vec![chrom(0), int(0), int(50), chrom(1), int(20), int(90)])
                .unwrap()
        };
        let partitions = vec![vec![batch(1, 4), batch(2, 3)], vec![], vec![batch(3, 5)]];
        DataSourceExec::from_data_source(MemorySourceConfig::try_new(&partitions, Arc::clone(&schema), None).unwrap())
    }

    #[test]
    fn result_stream_exec_round_trips_through_the_codec() {
        let endpoint = StreamEndpoint { url: "grpc://127.0.0.1:4100".into(), token: 0xabcd_ef01_2345_6789 };
        let columns = normalized_columns(DistOp::Overlap, &cols());
        let node: Arc<dyn ExecutionPlan> = Arc::new(
            ResultStreamExec::try_new(overlap_input(), DistOp::Overlap, columns.clone(), endpoint.clone()).unwrap(),
        );
        let codec = BioRangesPhysicalCodec::default();
        let proto = PhysicalPlanNode::try_from_physical_plan(Arc::clone(&node), &codec).unwrap();
        let decoded = proto.try_into_physical_plan(&SessionContext::new().task_ctx(), &codec).unwrap();
        let stream = decoded.downcast_ref::<ResultStreamExec>().unwrap();
        assert_eq!(stream.op(), DistOp::Overlap);
        assert_eq!(stream.columns(), &columns);
        assert_eq!(stream.endpoint(), &endpoint);
        let line = |plan: &dyn ExecutionPlan| displayable(plan).one_line().to_string();
        assert_eq!(line(decoded.as_ref()), line(node.as_ref()));
        assert_eq!(line(node.as_ref()).trim_end(), "ResultStreamExec: op=overlap");
    }

    async fn overlap_plan(options: DistOptions) -> Result<Arc<dyn ExecutionPlan>> {
        let tmp = tempfile::tempdir().unwrap();
        let a = parquet_dir(&tmp.path().join("a"), 400, 1);
        let b = parquet_dir(&tmp.path().join("b"), 200, 9);
        let payload = DistPayload::Overlap {
            left: TableRef::new("df1", &a),
            right: TableRef::new("df2", &b),
            cols: cols(),
            strict: true,
        };
        let mut options = options;
        options.index_dir = tmp.path().join("index");
        let provider = DistBioProvider::build(DistQuery { payload, options }).await?;
        let ctx = SessionContext::new_with_bio(crate::distributed::config::bio_session_config());
        provider.scan(&ctx.state(), None, &[], None).await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_mode_plan_has_the_stream_sink_on_top() {
        let options = DistOptions::from_lookup(|_| None)
            .unwrap()
            .with_result_mode(ResultMode::Stream)
            .with_stream_endpoint(StreamEndpoint { url: "grpc://127.0.0.1:4100".into(), token: 5 });
        let plan = overlap_plan(options).await.unwrap();
        let text = displayable(plan.as_ref()).indent(false).to_string();
        assert_eq!(plan.name(), "ResultStreamExec", "{text}");
        assert_eq!(plan.schema(), result_mode_schema());
        assert!(!text.contains("ResultSinkExec"), "{text}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_mode_without_endpoint_fails_at_planning() {
        let options = DistOptions::from_lookup(|_| None).unwrap().with_result_mode(ResultMode::Stream);
        let err = overlap_plan(options).await.unwrap_err();
        assert!(err.to_string().contains("stream endpoint"), "{err}");
    }
}
