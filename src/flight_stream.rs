//! Result mode `stream`: the result travels from the tasks that compute it to the client over
//! Arrow Flight, while it is computed.
//!
//! - **Sender** (`send_stream`, called by `ResultStreamExec` in every task): opens one `do_put`
//!   to the client's endpoint per partition of a task and sends its batches as Arrow IPC
//!   without compression. The batches pass through a channel of `STREAM_CHANNEL_CAPACITY`
//!   batches, and HTTP/2 flow control holds the task back when the receiver does not keep up,
//!   so the result is never buffered whole. A complete stream ends with an empty message that
//!   carries `STREAM_END_MARKER` in its `app_metadata`; a stream that ends without it (the input
//!   failed, the task was cancelled) is not a complete partition.
//! - **Receiver** (`StreamReceiver`, in the client): a Flight server on `127.0.0.1:0` that
//!   implements only `do_put`. Every batch is counted (or added to the checksum) and dropped.
//!   The receiver answers a `do_put` only after the whole stream is consumed, so a task ends
//!   after its batches are counted.
//!
//! The descriptor of a stream is the path `[token as 16 hex digits, stream id]`. The stream id is
//! the task's `TaskContext::task_id()` and the partition within the task's plan
//! (`ResultStreamExec`); the engine makes the task id unique within a run: in ballista-genomics
//! the Ballista task attempt (a task receives its plan restricted to its own partitions, so the
//! partition alone does not identify the stream), in sail-genomics a per-process number of the
//! Sail task.
//!
//! The receiver rejects a stream with another token (a stream of another run), a second stream
//! with the same id, and a stream that ends without its end marker; `finish` then fails. A task
//! that the engine retries sends its partition again under a new id: if the first attempt had
//! sent rows, its stream is incomplete (rejected), or complete, and then the received rows
//! exceed the rows the tasks report, which `finish` also rejects. Rows are never lost or
//! counted twice in silence.
//!
//! The same code in the engines that have this mode (feature `flight`): ballista-genomics sends from the tasks of
//! the last stage of its plan, sail-genomics from its `mapInArrow` tasks. The end marker keeps
//! its historical value, so a receiver of either engine accepts both.

use std::collections::HashSet;
use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::{
    Action, ActionType, Criteria, Empty, FlightData, FlightDescriptor, FlightInfo,
    HandshakeRequest, HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket,
};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use futures::stream::{self, BoxStream};
use futures::{Stream, StreamExt, TryStreamExt};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::transport::{Endpoint, Server};
use tonic::{Code, Request, Response, Status, Streaming};

use crate::checksum::Checksum;
use crate::types::DistOp;

/// What the client's receiver does with the streamed batches (mode `stream`). Not part of the
/// query: the tasks only send.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveMode {
    /// Count the rows (measured runs).
    Count,
    /// Count the rows and compute the checksum of the received batches (validation runs).
    Checksum,
}

/// The client's Flight endpoint in mode `stream` and the token of the run: the receiver
/// accepts only streams that carry this token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamEndpoint {
    /// `grpc://<host>:<port>`.
    pub url: String,
    pub token: u64,
}

/// The only scheme of a stream endpoint (plain gRPC, no TLS).
pub const STREAM_URL_SCHEME: &str = "grpc://";

/// Batches a sender holds between its input and the network.
pub const STREAM_CHANNEL_CAPACITY: usize = 2;
/// The longest a sender waits for the connection to the receiver.
pub const STREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// The longest `finish` waits for open streams after the query has ended.
pub const STREAM_FINISH_TIMEOUT: Duration = Duration::from_secs(30);
/// The `app_metadata` of the last message of a complete stream.
pub const STREAM_END_MARKER: &[u8] = b"ballista-genomics:end-of-stream";
/// The largest message the receiver decodes; the encoder splits batches into messages of about
/// 2 MiB, so this only bounds a single oversized row.
const MAX_MESSAGE_BYTES: usize = 256 << 20;
/// The longest the receiver's graceful shutdown may take before the server is aborted.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// HTTP/2 settings of the built-in receiver. hyper's server defaults (1 MiB stream and
/// connection windows, 16 KiB frames) stall a sender after 1 MiB while the receiver decodes a
/// message of about 2 MiB: tonic reads the body only when it needs the next message. Every
/// stream has its own connection, so the connection window equals the stream window; the
/// receiver holds at most this much per stream.
#[derive(Debug, Clone, Copy)]
pub struct ReceiverWindows {
    pub stream_window_bytes: Option<u32>,
    pub connection_window_bytes: Option<u32>,
    pub max_frame_bytes: Option<u32>,
}

impl ReceiverWindows {
    /// The settings of `StreamReceiver::start`.
    pub const TUNED: Self = Self {
        stream_window_bytes: Some(8 << 20),
        connection_window_bytes: Some(8 << 20),
        max_frame_bytes: Some(1 << 20),
    };
    /// hyper's server defaults (diagnostics).
    pub const HYPER_DEFAULT: Self =
        Self { stream_window_bytes: None, connection_window_bytes: None, max_frame_bytes: None };
}

/// What the receiver got from all streams of a run.
#[derive(Debug, Clone)]
pub struct ReceivedSummary {
    pub rows: u64,
    /// `Some` in `ReceiveMode::Checksum`.
    pub checksum: Option<Checksum>,
    pub streams: usize,
    pub first_batch: Option<Instant>,
    pub last_batch: Option<Instant>,
}

#[derive(Default)]
struct State {
    /// The ids of the admitted streams.
    seen: HashSet<String>,
    rows: u64,
    sum: u64,
    streams: usize,
    first_batch: Option<Instant>,
    last_batch: Option<Instant>,
    errors: Vec<String>,
}

struct Shared {
    token: u64,
    op: DistOp,
    mode: ReceiveMode,
    state: Mutex<State>,
    /// The number of admitted streams not yet consumed.
    open: watch::Sender<usize>,
}

impl Shared {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records the error (so `finish` fails) and returns it as the stream's status.
    fn reject(&self, code: Code, message: String) -> Status {
        self.state().errors.push(message.clone());
        Status::new(code, message)
    }

    /// Checks the descriptor of a new stream and registers its id.
    fn admit(&self, descriptor: Option<&FlightDescriptor>) -> std::result::Result<String, Status> {
        let path = descriptor.map(|d| d.path.as_slice()).unwrap_or_default();
        let [token, stream] = path else {
            return Err(self.reject(
                Code::InvalidArgument,
                format!("a stream without the descriptor [token, stream id]: {path:?}"),
            ));
        };
        if u64::from_str_radix(token, 16).ok() != Some(self.token) {
            return Err(self.reject(Code::PermissionDenied, format!("foreign token {token}")));
        }
        let mut state = self.state();
        if !state.seen.insert(stream.clone()) {
            let message = format!("duplicate stream {stream} (a stream id is sent once)");
            state.errors.push(message.clone());
            return Err(Status::new(Code::AlreadyExists, message));
        }
        drop(state);
        self.open.send_modify(|n| *n += 1);
        Ok(stream.clone())
    }
}

/// An admitted stream: closes it on drop, and records it as interrupted unless it completed.
struct OpenStream {
    shared: Arc<Shared>,
    stream: String,
    done: bool,
}

impl Drop for OpenStream {
    fn drop(&mut self) {
        if !self.done {
            self.shared.state().errors.push(format!("stream {} was interrupted", self.stream));
        }
        self.shared.open.send_modify(|n| *n -= 1);
    }
}

#[derive(Clone)]
struct ReceiverService {
    shared: Arc<Shared>,
}

type Answer<T> = BoxStream<'static, std::result::Result<T, Status>>;

fn unimplemented<T>(what: &str) -> std::result::Result<Response<T>, Status> {
    Err(Status::unimplemented(format!("stream receiver: only do_put is served, not {what}")))
}

fn is_end_marker(data: &FlightData) -> bool {
    data.data_header.is_empty() && data.data_body.is_empty() && data.app_metadata == STREAM_END_MARKER
}

#[tonic::async_trait]
impl FlightService for ReceiverService {
    type HandshakeStream = Answer<HandshakeResponse>;
    type ListFlightsStream = Answer<FlightInfo>;
    type DoGetStream = Answer<FlightData>;
    type DoPutStream = Answer<PutResult>;
    type DoExchangeStream = Answer<FlightData>;
    type DoActionStream = Answer<arrow_flight::Result>;
    type ListActionsStream = Answer<ActionType>;

    async fn do_put(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
        let shared = &self.shared;
        let mut input = request.into_inner();
        let Some(first) = input.message().await? else {
            return Err(shared.reject(Code::InvalidArgument, "an empty stream".into()));
        };
        let stream = shared.admit(first.flight_descriptor.as_ref())?;
        let mut open = OpenStream { shared: Arc::clone(shared), stream: stream.clone(), done: false };
        // The end marker is not an IPC message: it is taken out before decoding.
        let ended = Arc::new(AtomicBool::new(false));
        let marker = Arc::clone(&ended);
        let messages = stream::once(async { Ok(first) }).chain(input.map_err(FlightError::from)).filter_map(
            move |message| {
                futures::future::ready(match message {
                    Ok(data) if is_end_marker(&data) && !marker.swap(true, Ordering::AcqRel) => None,
                    Ok(_) if marker.load(Ordering::Acquire) => {
                        Some(Err(FlightError::ProtocolError("a message after the end marker".into())))
                    }
                    other => Some(other),
                })
            },
        );
        let mut batches = FlightRecordBatchStream::new_from_flight_data(messages);
        let mut checksum = (shared.mode == ReceiveMode::Checksum).then(|| Checksum::new(shared.op));
        let (mut rows, mut first_batch, mut last_batch) = (0u64, None, None);
        let failure = loop {
            match batches.next().await {
                None => break None,
                Some(Err(e)) => break Some(format!("stream {stream} failed: {e}")),
                Some(Ok(batch)) => {
                    let now = Instant::now();
                    first_batch.get_or_insert(now);
                    last_batch = Some(now);
                    rows += batch.num_rows() as u64;
                    if let Some(checksum) = checksum.as_mut() {
                        if let Err(e) = checksum.update(&batch) {
                            break Some(format!("stream {stream}: {e}"));
                        }
                    }
                }
            }
        };
        let failure = failure.or_else(|| {
            (!ended.load(Ordering::Acquire)).then(|| {
                format!("stream {stream} ended without its end marker (the sender failed)")
            })
        });
        open.done = true;
        if let Some(message) = failure {
            return Err(shared.reject(Code::Aborted, message));
        }
        let mut state = shared.state();
        state.rows += rows;
        state.sum = state.sum.wrapping_add(checksum.map_or(0, |c| c.sum()));
        state.streams += 1;
        state.first_batch = state.first_batch.into_iter().chain(first_batch).min();
        state.last_batch = state.last_batch.into_iter().chain(last_batch).max();
        drop(state);
        // `open` drops here, after the stream is merged: `finish` never sees it half-counted.
        drop(open);
        Ok(Response::new(stream::empty().boxed()))
    }

    async fn handshake(
        &self,
        _: Request<Streaming<HandshakeRequest>>,
    ) -> std::result::Result<Response<Self::HandshakeStream>, Status> {
        unimplemented("handshake")
    }

    async fn list_flights(
        &self,
        _: Request<Criteria>,
    ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
        unimplemented("list_flights")
    }

    async fn get_flight_info(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        unimplemented("get_flight_info")
    }

    async fn poll_flight_info(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        unimplemented("poll_flight_info")
    }

    async fn get_schema(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        unimplemented("get_schema")
    }

    async fn do_get(&self, _: Request<Ticket>) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        unimplemented("do_get")
    }

    async fn do_exchange(
        &self,
        _: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        unimplemented("do_exchange")
    }

    async fn do_action(&self, _: Request<Action>) -> std::result::Result<Response<Self::DoActionStream>, Status> {
        unimplemented("do_action")
    }

    async fn list_actions(
        &self,
        _: Request<Empty>,
    ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
        unimplemented("list_actions")
    }
}

/// The client's receiver of one run: see the module documentation.
pub struct StreamReceiver {
    endpoint: StreamEndpoint,
    shared: Arc<Shared>,
    shutdown: Option<oneshot::Sender<()>>,
    server: Option<JoinHandle<std::result::Result<(), tonic::transport::Error>>>,
}

impl StreamReceiver {
    /// Starts the Flight server on `127.0.0.1:0`, accepting the streams of `token`.
    pub async fn start(op: DistOp, mode: ReceiveMode, token: u64) -> Result<Self> {
        Self::start_with(op, mode, token, ReceiverWindows::TUNED).await
    }

    /// As `start`, with the given HTTP/2 settings.
    pub async fn start_with(op: DistOp, mode: ReceiveMode, token: u64, windows: ReceiverWindows) -> Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
        let address = listener.local_addr()?;
        let shared = Arc::new(Shared {
            token,
            op,
            mode,
            state: Mutex::new(State::default()),
            open: watch::channel(0).0,
        });
        let service = FlightServiceServer::new(ReceiverService { shared: Arc::clone(&shared) })
            .max_decoding_message_size(MAX_MESSAGE_BYTES);
        let incoming = TcpListenerStream::new(listener).map_ok(|socket| {
            // Small messages (the schema, the end marker) are not held back.
            let _ = socket.set_nodelay(true);
            socket
        });
        let (shutdown, signal) = oneshot::channel::<()>();
        let mut server = Server::builder()
            .initial_stream_window_size(windows.stream_window_bytes)
            .initial_connection_window_size(windows.connection_window_bytes)
            .max_frame_size(windows.max_frame_bytes);
        let server = tokio::spawn(server.add_service(service).serve_with_incoming_shutdown(
            incoming,
            async {
                let _ = signal.await;
            },
        ));
        Ok(Self {
            endpoint: StreamEndpoint { url: format!("{STREAM_URL_SCHEME}{address}"), token },
            shared,
            shutdown: Some(shutdown),
            server: Some(server),
        })
    }

    pub fn endpoint(&self) -> StreamEndpoint {
        self.endpoint.clone()
    }

    /// After the query: waits until no stream is open (at most `STREAM_FINISH_TIMEOUT`), stops
    /// the server, and checks that no stream was rejected or broken and that the received rows
    /// are the `expected_rows` the tasks reported.
    pub async fn finish(mut self, expected_rows: u64) -> Result<ReceivedSummary> {
        let mut open = self.shared.open.subscribe();
        let idle = tokio::time::timeout(STREAM_FINISH_TIMEOUT, open.wait_for(|&n| n == 0)).await.is_ok();
        let still_open = *self.shared.open.borrow();
        self.stop().await;
        let state = std::mem::take(&mut *self.shared.state());
        let fail = |message: String| Err(DataFusionError::Execution(format!("stream receiver: {message}")));
        if !idle {
            return fail(format!(
                "{still_open} streams still open {} s after the query ended",
                STREAM_FINISH_TIMEOUT.as_secs()
            ));
        }
        if !state.errors.is_empty() {
            return fail(state.errors.join("; "));
        }
        if state.rows != expected_rows {
            return fail(format!(
                "received {} rows, the tasks reported {expected_rows} (a stream is missing, or a \
                 retried task sent its rows twice)",
                state.rows
            ));
        }
        Ok(ReceivedSummary {
            rows: state.rows,
            checksum: (self.shared.mode == ReceiveMode::Checksum)
                .then(|| Checksum::from_parts(self.shared.op, state.rows, state.sum)),
            streams: state.streams,
            first_batch: state.first_batch,
            last_batch: state.last_batch,
        })
    }

    async fn stop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(server) = self.server.take() {
            let abort = server.abort_handle();
            if tokio::time::timeout(SHUTDOWN_GRACE, server).await.is_err() {
                abort.abort();
            }
        }
    }
}

/// Aborts the accept loop. Connections already accepted run in tasks of their own (tonic) until
/// their streams end; they only touch the receiver's shared state.
impl Drop for StreamReceiver {
    fn drop(&mut self) {
        if let Some(server) = self.server.take() {
            server.abort();
        }
    }
}

/// Why feeding the request stream stopped early.
enum Feed {
    /// The input of the stream failed.
    Input(DataFusionError),
    /// The request stream is gone: the receiver answered or the connection broke.
    Closed,
}

/// The source errors of `e`, joined: tonic's transport errors say little on their own.
fn error_chain(e: &(dyn std::error::Error + 'static)) -> String {
    let mut message = e.to_string();
    let mut source = e.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

fn end_marker() -> FlightData {
    FlightData { app_metadata: STREAM_END_MARKER.to_vec().into(), ..Default::default() }
}

/// Sends one stream of the result to the receiver at `endpoint` and returns the number of rows
/// sent. Returns after the receiver has consumed the whole stream. `stream`: the id of the stream,
/// unique within the run (see the module documentation).
pub async fn send_stream(
    endpoint: &StreamEndpoint,
    stream: &str,
    schema: SchemaRef,
    batches: impl Stream<Item = Result<RecordBatch>> + Send + 'static,
) -> Result<u64> {
    let fail = |what: String| {
        DataFusionError::Execution(format!(
            "stream to {} ({stream}): {what}",
            endpoint.url
        ))
    };
    let status = |status: Status| fail(format!("{:?}: {}", status.code(), status.message()));
    let address = endpoint
        .url
        .strip_prefix(STREAM_URL_SCHEME)
        .ok_or_else(|| fail(format!("expected {STREAM_URL_SCHEME}<host>:<port>")))?;
    let target = Endpoint::from_shared(format!("http://{address}"))
        .map_err(|e| fail(error_chain(&e)))?
        .connect_timeout(STREAM_CONNECT_TIMEOUT)
        .tcp_nodelay(true);
    let channel = tokio::time::timeout(STREAM_CONNECT_TIMEOUT, target.connect())
        .await
        .map_err(|_| fail(format!("no connection within {} s", STREAM_CONNECT_TIMEOUT.as_secs())))?
        .map_err(|e| fail(format!("cannot connect: {}", error_chain(&e))))?;
    let mut client = FlightServiceClient::new(channel);

    let descriptor = FlightDescriptor::new_path(vec![
        format!("{:016x}", endpoint.token),
        stream.to_string(),
    ]);
    let (tx, rx) = mpsc::channel::<RecordBatch>(STREAM_CHANNEL_CAPACITY);
    let complete = Arc::new(AtomicBool::new(false));
    let encode_error: Arc<Mutex<Option<FlightError>>> = Arc::default();
    let request = {
        let (complete, encode_error, encode_failed) =
            (Arc::clone(&complete), Arc::clone(&encode_error), Arc::clone(&encode_error));
        FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .with_flight_descriptor(Some(descriptor))
            .build(ReceiverStream::new(rx).map(Ok))
            .scan((), move |_, message| {
                futures::future::ready(match message {
                    Ok(data) => Some(data),
                    Err(e) => {
                        *encode_error.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                        None
                    }
                })
            })
            // The end marker only after the whole input was encoded.
            .chain(stream::once(async move {
                let encoded = encode_failed.lock().unwrap_or_else(|e| e.into_inner()).is_none();
                (complete.load(Ordering::Acquire) && encoded).then(end_marker)
            }).filter_map(futures::future::ready))
    };
    let feed = async move {
        let mut batches = std::pin::pin!(batches);
        let mut rows = 0u64;
        while let Some(batch) = batches.next().await {
            let batch = batch.map_err(Feed::Input)?;
            rows += batch.num_rows() as u64;
            tx.send(batch).await.map_err(|_| Feed::Closed)?;
        }
        complete.store(true, Ordering::Release);
        Ok(rows)
    };

    let call = client.do_put(request);
    tokio::pin!(call);
    tokio::pin!(feed);
    let rows = tokio::select! {
        biased;
        // The receiver answers only after the end of the stream: an earlier answer is a refusal.
        answer = &mut call => return Err(match answer {
            Err(s) => status(s),
            Ok(_) => fail("the receiver answered before the end of the stream".into()),
        }),
        fed = &mut feed => match fed {
            Ok(rows) => rows,
            // The stream goes without its end marker: the receiver counts it as failed.
            Err(Feed::Input(e)) => return Err(e),
            Err(Feed::Closed) => return Err(match call.await {
                Err(s) => status(s),
                Ok(_) => fail("the receiver closed the stream".into()),
            }),
        },
    };
    let mut answer = call.await.map_err(status)?.into_inner();
    while answer.message().await.map_err(status)?.is_some() {}
    if let Some(e) = encode_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
        return Err(fail(format!("encoding: {e}")));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use datafusion::arrow::array::{ArrayRef, Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use futures::stream;

    const N: usize = 5;
    const TOKEN: u64 = 0x5eed_0000_0000_0007;

    /// The normalized schema of overlap.
    fn schema() -> SchemaRef {
        let side = |n: u8| {
            vec![
                Field::new(format!("chrom_{n}"), DataType::Utf8, false),
                Field::new(format!("start_{n}"), DataType::Int64, false),
                Field::new(format!("end_{n}"), DataType::Int64, false),
            ]
        };
        Arc::new(Schema::new([side(1), side(2)].concat()))
    }

    fn batch(seed: i64) -> RecordBatch {
        let chrom = |k: i64| {
            Arc::new(StringArray::from_iter_values((0..N as i64).map(|i| format!("chr{}", (seed + i + k) % 22 + 1))))
                as ArrayRef
        };
        let int = |k: i64| Arc::new(Int64Array::from_iter_values((0..N as i64).map(|i| seed * 1000 + i * 7 + k))) as ArrayRef;
        RecordBatch::try_new(schema(), vec![chrom(0), int(0), int(150), chrom(3), int(20), int(170)]).unwrap()
    }

    fn batches(seeds: &[i64]) -> impl Stream<Item = Result<RecordBatch>> + Send + 'static {
        stream::iter(seeds.iter().map(|&s| Ok(batch(s))).collect::<Vec<_>>())
    }

    fn with_token(endpoint: &StreamEndpoint, token: u64) -> StreamEndpoint {
        StreamEndpoint { url: endpoint.url.clone(), token }
    }

    #[tokio::test]
    async fn receiver_counts_rows_of_all_partitions() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        let endpoint = receiver.endpoint();
        assert!(endpoint.url.starts_with("grpc://127.0.0.1:"), "{}", endpoint.url);
        assert_eq!(endpoint.token, TOKEN);
        let sends = (0..3).map(|p| {
            let endpoint = endpoint.clone();
            async move { send_stream(&endpoint, &format!("t{p}/0"), schema(), batches(&[10 * p as i64, 10 * p as i64 + 1])).await }
        });
        for sent in futures::future::join_all(sends).await {
            assert_eq!(sent.unwrap(), 2 * N as u64);
        }
        let summary = receiver.finish(6 * N as u64).await.unwrap();
        assert_eq!(summary.rows, 6 * N as u64);
        assert_eq!(summary.streams, 3);
        assert!(summary.checksum.is_none());
        assert!(summary.first_batch.unwrap() <= summary.last_batch.unwrap());
    }

    #[tokio::test]
    async fn receiver_checksum_equals_checksum_of_sent_batches() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Checksum, TOKEN).await.unwrap();
        let endpoint = receiver.endpoint();
        let mut expected = Checksum::new(DistOp::Overlap);
        for seed in [1, 2, 3] {
            expected.update(&batch(seed)).unwrap();
        }
        send_stream(&endpoint, "t0/0", schema(), batches(&[1, 2])).await.unwrap();
        send_stream(&endpoint, "t1/0", schema(), batches(&[3])).await.unwrap();
        let summary = receiver.finish(3 * N as u64).await.unwrap();
        let checksum = summary.checksum.unwrap();
        assert_eq!(checksum.hex(), expected.hex());
        assert_eq!(checksum.rows(), 3 * N as u64);
    }

    #[tokio::test]
    async fn receiver_accepts_an_empty_stream() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Checksum, TOKEN).await.unwrap();
        let sent = send_stream(&receiver.endpoint(), "t0/0", schema(), batches(&[])).await.unwrap();
        assert_eq!(sent, 0);
        let summary = receiver.finish(0).await.unwrap();
        assert_eq!(summary.rows, 0);
        assert_eq!(summary.streams, 1);
        assert!(summary.first_batch.is_none());
    }

    #[tokio::test]
    async fn receiver_rejects_a_foreign_token() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        let foreign = with_token(&receiver.endpoint(), TOKEN + 1);
        assert!(send_stream(&foreign, "t0/0", schema(), batches(&[1])).await.is_err());
        let err = receiver.finish(0).await.unwrap_err().to_string();
        assert!(err.contains("foreign token"), "{err}");
    }

    #[tokio::test]
    async fn receiver_rejects_a_second_stream_with_the_same_id() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        let endpoint = receiver.endpoint();
        send_stream(&endpoint, "t0/0", schema(), batches(&[1])).await.unwrap();
        assert!(send_stream(&endpoint, "t0/0", schema(), batches(&[1])).await.is_err());
        let err = receiver.finish(N as u64).await.unwrap_err().to_string();
        assert!(err.contains("duplicate stream t0/0"), "{err}");
    }

    /// A retried task sends its partition again under a new task id: the received rows exceed
    /// the rows the (successful) tasks report.
    #[tokio::test]
    async fn rows_sent_twice_by_a_retried_task_fail_the_row_check() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        let endpoint = receiver.endpoint();
        send_stream(&endpoint, "TID job/0.0/1.0/0", schema(), batches(&[1])).await.unwrap();
        send_stream(&endpoint, "TID job/0.0/2.1/0", schema(), batches(&[1])).await.unwrap();
        let err = receiver.finish(N as u64).await.unwrap_err().to_string();
        assert!(err.contains("rows"), "{err}");
    }

    #[tokio::test]
    async fn finish_reports_a_row_mismatch() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        send_stream(&receiver.endpoint(), "t0/0", schema(), batches(&[1])).await.unwrap();
        let err = receiver.finish(N as u64 + 1).await.unwrap_err().to_string();
        assert!(err.contains("rows"), "{err}");
    }

    #[tokio::test]
    async fn input_error_aborts_the_stream() {
        let receiver = StreamReceiver::start(DistOp::Overlap, ReceiveMode::Count, TOKEN).await.unwrap();
        // The error comes after the first batch has reached the receiver.
        let input = stream::once(async { Ok(batch(1)) })
            .chain(stream::once(async {
                tokio::time::sleep(Duration::from_millis(300)).await;
                Err(DataFusionError::Execution("kernel failed".into()))
            }))
            .chain(stream::once(async { Ok(batch(2)) }));
        let err = send_stream(&receiver.endpoint(), "t0/0", schema(), input).await.unwrap_err();
        assert!(err.to_string().contains("kernel failed"), "{err}");
        // The batch sent before the error is not counted as a complete partition.
        let err = receiver.finish(N as u64).await.unwrap_err().to_string();
        assert!(err.contains("stream t0/0"), "{err}");
    }

    #[tokio::test]
    async fn send_to_an_unreachable_endpoint_fails_within_the_connect_timeout() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let endpoint = StreamEndpoint { url: format!("grpc://127.0.0.1:{port}"), token: TOKEN };
        let started = Instant::now();
        let result = send_stream(&endpoint, "t0/0", schema(), batches(&[1])).await;
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(10), "{:?}", started.elapsed());
    }

    /// Diagnostics, not a unit test: GB/s of P concurrent streams into the built-in receiver,
    /// with hyper's default HTTP/2 settings and with `ReceiverWindows::TUNED`. Batches of 8192
    /// rows like an overlap result (two Utf8 contigs, four Int64 coordinates). Run in release:
    /// `cargo test --release --lib stream_throughput -- --ignored --nocapture`;
    /// `STREAM_BENCH_MB` = megabytes per run (default 4000); `STREAM_BENCH_ROWS` = rows per batch
    /// (default 8192); `STREAM_BENCH_URL` = an external
    /// receiver (`grpc://host:port`) instead of the built-in one, e.g. a pyarrow Flight server.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "throughput diagnostics, run in release"]
    async fn stream_throughput() {
        let rows: usize = std::env::var("STREAM_BENCH_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
        let chrom = |k: usize| {
            Arc::new(StringArray::from_iter_values((0..rows).map(|i| format!("chr{}", (i * 7 + k) % 22 + 1)))) as ArrayRef
        };
        let int = |k: i64| Arc::new(Int64Array::from_iter_values((0..rows as i64).map(|i| (i * 37 + k) % 248_000_000))) as ArrayRef;
        let batch = RecordBatch::try_new(schema(), vec![chrom(0), int(0), int(150), chrom(3), int(20), int(170)]).unwrap();
        let batch_bytes = batch.get_array_memory_size();
        let total_mb: usize = std::env::var("STREAM_BENCH_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let batches_total = total_mb * 1_000_000 / batch_bytes;
        println!("batch: {rows} rows, {batch_bytes} B ({:.1} B/row); {batches_total} batches per run", batch_bytes as f64 / rows as f64);
        let external = std::env::var("STREAM_BENCH_URL").ok();
        let settings: &[(&str, ReceiverWindows)] = match external {
            Some(_) => &[("external", ReceiverWindows::TUNED)],
            None => &[("hyper default", ReceiverWindows::HYPER_DEFAULT), ("tuned", ReceiverWindows::TUNED)],
        };
        for &(name, windows) in settings {
            for p in [1usize, 4, 8] {
                let receiver = match external {
                    Some(_) => None,
                    None => Some(StreamReceiver::start_with(DistOp::Overlap, ReceiveMode::Count, TOKEN, windows).await.unwrap()),
                };
                let endpoint = match (&external, &receiver) {
                    (Some(url), _) => StreamEndpoint { url: url.clone(), token: TOKEN },
                    (None, Some(receiver)) => receiver.endpoint(),
                    (None, None) => unreachable!(),
                };
                let started = Instant::now();
                let sends: Vec<_> = (0..p)
                    .map(|k| {
                        let (endpoint, batch) = (endpoint.clone(), batch.clone());
                        let n = batches_total / p + usize::from(k < batches_total % p);
                        tokio::spawn(async move {
                            let input = stream::iter(std::iter::repeat_n(batch, n).map(Ok));
                            send_stream(&endpoint, &format!("t{k}/0"), schema(), input).await.unwrap()
                        })
                    })
                    .collect();
                let mut sent = 0;
                for send in sends {
                    sent += send.await.unwrap();
                }
                let elapsed = started.elapsed().as_secs_f64();
                if let Some(receiver) = receiver {
                    receiver.finish(sent).await.unwrap();
                }
                println!(
                    "{name:>13} P={p}: {elapsed:.2} s, {:.2} GB/s",
                    (batches_total * batch_bytes) as f64 / elapsed / 1e9
                );
            }
        }
    }
}
