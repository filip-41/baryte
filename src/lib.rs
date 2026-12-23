#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(target_endian = "little"))]
compile_error!("baryte requires a little-endian target");

extern crate alloc;

pub mod kern;
pub mod model;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
