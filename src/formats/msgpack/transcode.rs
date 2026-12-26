//! Zero-`TreeTape` MessagePack [`crate::model::DemandSink`] encoder and direct MsgPack -> NDJSON transcoders.

#![forbid(unsafe_code)]

use crate::host::{ByteWrite, CancelToken, Executor};
use crate::model::binary_codec::{
    binary_to_ndjson_parallel, binary_to_ndjson_stream, define_binary_encode_sink,
};

use super::decode::decode_stream_to_sink;
use super::write::{MsgPackCodec, MsgPackWriteOptions};
use super::{MsgPackError, MsgPackOptions};

define_binary_encode_sink!(
    MsgPackEncodeSink,
    MsgPackCodec,
    MsgPackWriteOptions,
    MsgPackError,
    "MessagePack"
);

/// Directly transcodes a MessagePack stream into compact NDJSON without a `TreeTape`.
pub fn msgpack_to_ndjson_stream(
    src: &[u8],
    opts: MsgPackOptions,
    out: &mut dyn ByteWrite,
) -> Result<u64, MsgPackError> {
    binary_to_ndjson_stream(src, opts, out, |s, o, sink, f| {
        decode_stream_to_sink(s, o, sink, f)
    })
}

/// Parallel zero-`TreeTape` MessagePack stream -> compact NDJSON transcoder via [`Executor`].
pub fn msgpack_to_ndjson_parallel(
    src: &[u8],
    opts: MsgPackOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut dyn ByteWrite,
) -> Result<u64, MsgPackError> {
    let fast = MsgPackOptions {
        strict_utf8: false,
        validate_timestamps: false,
        ..opts
    };
    binary_to_ndjson_parallel(
        src,
        fast,
        || MsgPackError::Cancelled,
        exec,
        cancel,
        out,
        &|s, w| msgpack_to_ndjson_stream(s, opts, w),
        |s, o, sink, f| decode_stream_to_sink(s, o, sink, f),
    )
}
