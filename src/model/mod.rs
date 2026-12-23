use alloc::vec::Vec;
use core::mem::{align_of, offset_of, size_of};

pub type NodeIdx = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeKind {
    Null = 0,
    False = 1,
    True = 2,
    Number = 3,
    Bytes = 4,
    String = 5,
    Array = 6,
    Object = 7,
}

impl NodeKind {
    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self, Self::Array | Self::Object)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeRole {
    Value = 0,
    Key = 1,
}

/// Global node flags. Never overload bits with format-specific meanings.
pub mod node_flags {
    pub const NEEDS_DECODE: u16 = 1 << 0;
    pub const PURE_ASCII: u16 = 1 << 1;
    pub const INT_FAST: u16 = 1 << 2;
    pub const HAS_FRAC_OR_EXP: u16 = 1 << 3;
}

/// 16-byte preorder tape node. `kind` and `role` are stored as raw `u8` so FFI/ASM writes
/// cannot create invalid Rust enum discriminants; fields stay `pub(crate)` so safe callers
/// cannot forge out-of-bounds spans or zero-width containers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct Node {
    /// Byte offset into `TreeTape::src` (content start for strings excluding quotes; opening delimiter for containers).
    pub(crate) lo: u64,
    /// Byte length for scalars; subtree node count (`>= 1`) for containers (`next_sibling = i + n`).
    pub(crate) n: u32,
    pub(crate) kind: u8,
    pub(crate) role: u8,
    pub(crate) flags: u16,
}

const _: () = {
    assert!(size_of::<Node>() == 16);
    assert!(align_of::<Node>() == 8);
    assert!(offset_of!(Node, lo) == 0);
    assert!(offset_of!(Node, n) == 8);
    assert!(offset_of!(Node, kind) == 12);
    assert!(offset_of!(Node, role) == 13);
    assert!(offset_of!(Node, flags) == 14);
};

impl Node {
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn new(lo: u64, n: u32, kind: NodeKind, role: NodeRole, flags: u16) -> Self {
        Self {
            lo,
            n,
            kind: kind as u8,
            role: role as u8,
            flags,
        }
    }

    #[inline]
    #[must_use]
    pub const fn lo(self) -> u64 {
        self.lo
    }

    #[inline]
    #[must_use]
    pub const fn n(self) -> u32 {
        self.n
    }

    #[inline]
    #[must_use]
    pub const fn flags(self) -> u16 {
        self.flags
    }

    #[inline]
    #[must_use]
    pub const fn kind(self) -> Option<NodeKind> {
        match self.kind {
            0 => Some(NodeKind::Null),
            1 => Some(NodeKind::False),
            2 => Some(NodeKind::True),
            3 => Some(NodeKind::Number),
            4 => Some(NodeKind::Bytes),
            5 => Some(NodeKind::String),
            6 => Some(NodeKind::Array),
            7 => Some(NodeKind::Object),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn role(self) -> Option<NodeRole> {
        match self.role {
            0 => Some(NodeRole::Value),
            1 => Some(NodeRole::Key),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self.kind(), Some(k) if k.is_container())
    }
}

#[derive(Debug, Clone)]
pub struct TreeTape<'src> {
    pub(crate) src: &'src [u8],
    pub(crate) nodes: Vec<Node>,
}

impl<'src> TreeTape<'src> {
    #[must_use]
    pub const fn new(src: &'src [u8]) -> Self {
        Self {
            src,
            nodes: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn src(&self) -> &'src [u8] {
        self.src
    }

    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Returns the raw scalar source span for scalar nodes, or `None` for containers,
    /// invalid tags, or out-of-bounds spans.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self, node: Node) -> Option<&'src [u8]> {
        let kind = node.kind()?;
        if kind.is_container() {
            return None;
        }
        let start = usize::try_from(node.lo).ok()?;
        let len = usize::try_from(node.n).ok()?;
        let end = start.checked_add(len)?;
        self.src.get(start..end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_tape_node_roundtrip() {
        let mut tape = TreeTape::new(br#"["hi"]"#);
        let arr = Node::new(0, 2, NodeKind::Array, NodeRole::Value, 0);
        let s = Node::new(
            2,
            2,
            NodeKind::String,
            NodeRole::Value,
            node_flags::PURE_ASCII,
        );
        tape.nodes.push(arr);
        tape.nodes.push(s);

        assert_eq!(tape.nodes().len(), 2);
        assert!(arr.is_container());
        assert_eq!(tape.raw_bytes(arr), None);
        assert_eq!(s.kind(), Some(NodeKind::String));
        assert_eq!(s.role(), Some(NodeRole::Value));
        assert_eq!(s.flags(), node_flags::PURE_ASCII);
        assert_eq!(tape.raw_bytes(s), Some(b"hi".as_slice()));

        let corrupt = Node {
            lo: 0,
            n: 1,
            kind: 99,
            role: 99,
            flags: 0,
        };
        assert_eq!(corrupt.kind(), None);
        assert_eq!(corrupt.role(), None);
        assert_eq!(tape.raw_bytes(corrupt), None);
    }
}
