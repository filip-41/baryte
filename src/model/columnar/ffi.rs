//! Official Apache Arrow C Data Interface ABI structs (`ArrowSchema` and `ArrowArray`).
//!
//! Layout matches the Arrow C Data Interface specification byte-for-byte, verified by compile-time
//! `size_of` and `offset_of!` assertions.

use core::ffi::{c_char, c_void};
use core::mem::{align_of, offset_of, size_of};
use core::ptr;

/// Arrow schema flag indicating dictionary keys are ordered.
pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
/// Arrow schema flag indicating the field may contain null values.
pub const ARROW_FLAG_NULLABLE: i64 = 2;
/// Arrow schema flag indicating map keys are sorted.
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;

/// C-ABI-compatible Apache Arrow `ArrowSchema` structure.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowSchema {
    /// NUL-terminated Arrow format string (for example, `"l"` for `Int64`, `"vu"` for `Utf8View`).
    pub format: *const c_char,
    /// Optional NUL-terminated field name.
    pub name: *const c_char,
    /// Optional length-prefixed binary metadata buffer.
    pub metadata: *const c_char,
    /// Bitmask of `ARROW_FLAG_*` flags.
    pub flags: i64,
    /// Number of child schemas.
    pub n_children: i64,
    /// Pointer to array of `n_children` child schema pointers.
    pub children: *mut *mut ArrowSchema,
    /// Optional dictionary value schema pointer.
    pub dictionary: *mut ArrowSchema,
    /// Producer release callback (`None` marks a released schema).
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    /// Opaque producer-owned private context pointer.
    pub private_data: *mut c_void,
}

impl ArrowSchema {
    /// Returns a zeroed, released [`ArrowSchema`] (`release: None`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    /// Returns `true` if this schema has already been released (`release.is_none()`).
    #[inline]
    #[must_use]
    pub const fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

/// C-ABI-compatible Apache Arrow `ArrowArray` structure.
#[repr(C)]
#[derive(Debug)]
pub struct ArrowArray {
    /// Logical element count.
    pub length: i64,
    /// Number of null elements, or `-1` if unknown.
    pub null_count: i64,
    /// Logical starting offset in elements.
    pub offset: i64,
    /// Number of data buffers in `buffers`.
    pub n_buffers: i64,
    /// Number of child arrays in `children`.
    pub n_children: i64,
    /// Pointer to array of `n_buffers` buffer pointers.
    pub buffers: *const *const c_void,
    /// Pointer to array of `n_children` child array pointers.
    pub children: *mut *mut ArrowArray,
    /// Optional dictionary values array pointer.
    pub dictionary: *mut ArrowArray,
    /// Producer release callback (`None` marks a released array).
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    /// Opaque producer-owned private context pointer.
    pub private_data: *mut c_void,
}

impl ArrowArray {
    /// Returns a zeroed, released [`ArrowArray`] (`release: None`).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }

    /// Returns `true` if this array has already been released (`release.is_none()`).
    #[inline]
    #[must_use]
    pub const fn is_released(&self) -> bool {
        self.release.is_none()
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<ArrowSchema>() == 72);
    assert!(align_of::<ArrowSchema>() == 8);
    assert!(offset_of!(ArrowSchema, format) == 0);
    assert!(offset_of!(ArrowSchema, name) == 8);
    assert!(offset_of!(ArrowSchema, metadata) == 16);
    assert!(offset_of!(ArrowSchema, flags) == 24);
    assert!(offset_of!(ArrowSchema, n_children) == 32);
    assert!(offset_of!(ArrowSchema, children) == 40);
    assert!(offset_of!(ArrowSchema, dictionary) == 48);
    assert!(offset_of!(ArrowSchema, release) == 56);
    assert!(offset_of!(ArrowSchema, private_data) == 64);

    assert!(size_of::<ArrowArray>() == 80);
    assert!(align_of::<ArrowArray>() == 8);
    assert!(offset_of!(ArrowArray, length) == 0);
    assert!(offset_of!(ArrowArray, null_count) == 8);
    assert!(offset_of!(ArrowArray, offset) == 16);
    assert!(offset_of!(ArrowArray, n_buffers) == 24);
    assert!(offset_of!(ArrowArray, n_children) == 32);
    assert!(offset_of!(ArrowArray, buffers) == 40);
    assert!(offset_of!(ArrowArray, children) == 48);
    assert!(offset_of!(ArrowArray, dictionary) == 56);
    assert!(offset_of!(ArrowArray, release) == 64);
    assert!(offset_of!(ArrowArray, private_data) == 72);
};

#[cfg(all(target_pointer_width = "32", target_arch = "wasm32"))]
const _: () = {
    assert!(size_of::<ArrowSchema>() == 48);
    assert!(align_of::<ArrowSchema>() == 8);
    assert!(offset_of!(ArrowSchema, flags) == 16);
    assert!(offset_of!(ArrowSchema, release) == 40);

    assert!(size_of::<ArrowArray>() == 64);
    assert!(align_of::<ArrowArray>() == 8);
    assert!(offset_of!(ArrowArray, buffers) == 40);
    assert!(offset_of!(ArrowArray, release) == 52);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_arrow_abi_structs_are_released() {
        let schema = ArrowSchema::empty();
        let array = ArrowArray::empty();
        assert!(schema.is_released());
        assert!(array.is_released());
        assert_eq!(array.length, 0);
        assert_eq!(schema.flags, 0);
    }
}
