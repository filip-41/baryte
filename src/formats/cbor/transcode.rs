//! Zero-`TreeTape` CBOR [`crate::model::DemandSink`] encoder and direct CBOR -> NDJSON transcoders.

#![forbid(unsafe_code)]

use crate::host::{ByteWrite, CancelToken, Executor};
use crate::model::binary_codec::{
    binary_to_ndjson_parallel, binary_to_ndjson_stream, define_binary_encode_sink,
};

use super::decode::decode_stream_to_sink;
use super::write::{CborCodec, CborWriteOptions};
use super::{CborError, CborOptions};

define_binary_encode_sink!(
    CborEncodeSink,
    CborCodec,
    CborWriteOptions,
    CborError,
    "RFC 8949 CBOR"
);

/// Directly transcodes an RFC 8742 CBOR sequence into compact NDJSON without a `TreeTape`.
pub fn cbor_to_ndjson_stream(
    src: &[u8],
    opts: CborOptions,
    out: &mut dyn ByteWrite,
) -> Result<u64, CborError> {
    binary_to_ndjson_stream(src, opts, out, |s, o, sink, f| {
        decode_stream_to_sink(s, o, sink, f)
    })
}

/// Parallel zero-`TreeTape` CBOR sequence -> compact NDJSON transcoder via [`Executor`].
pub fn cbor_to_ndjson_parallel(
    src: &[u8],
    opts: CborOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut dyn ByteWrite,
) -> Result<u64, CborError> {
    let fast = CborOptions {
        strict_utf8: false,
        validate_tags: false,
        ..opts
    };
    binary_to_ndjson_parallel(
        src,
        fast,
        || CborError::Cancelled,
        exec,
        cancel,
        out,
        &|s, w| cbor_to_ndjson_stream(s, opts, w),
        |s, o, sink, f| decode_stream_to_sink(s, o, sink, f),
    )
}
