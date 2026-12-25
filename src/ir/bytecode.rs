//! Compact 64-bit bytecode instruction set for the resumable fork-stack `JqVm`.

use alloc::string::String;
use alloc::vec::Vec;

use super::EvalDialect;
use crate::model::columnar::{LogicalType, ScalarValue};

/// Total number of forward VM opcodes (`0..NUM_OPCODES`); backtrack opcodes occupy
/// `NUM_OPCODES..2 * NUM_OPCODES`.
pub(crate) const NUM_OPCODES: u8 = 19;

/// Instruction flag on [`Op::AccStep`] requesting an immediate backtrack after updating the
/// accumulator slot (used by `reduce`; unset for `foreach`).
pub const ACC_STEP_BACKTRACK: u8 = 1 << 0;

/// Forward bytecode opcodes executed by the resumable fork-stack `JqVm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Op {
    /// Pushes constant `consts[imm32]` onto the VM value stack.
    PushConst = 0,
    /// Pushes the active row's input value onto the VM value stack.
    LoadInput = 1,
    /// Indexes the top-of-stack object by key constant `key_consts[imm32]`.
    Field = 2,
    /// 1:N generator (`.[]`) over top-of-stack array or object; pushes a backtrack `ForkFrame`
    /// when multiple elements remain.
    Iter = 3,
    /// Branch generator (`a, b`): pushes a backtrack frame targeting PC `imm32`, continues at
    /// `pc + 1`.
    Comma = 4,
    /// Pops `rhs`, `lhs` and pushes `lhs + rhs` under the program's [`EvalDialect`].
    Add = 5,
    /// Pops `rhs`, `lhs` and pushes `lhs > rhs` under the program's [`EvalDialect`].
    Gt = 6,
    /// Pops condition; backtracks when falsy, errors on non-bool under `Sql3vl`/`Sq`.
    Select = 7,
    /// Pops `new_val`, `obj`; COW-sets field `key_consts[imm32]` on `obj` and pushes updated
    /// `obj`.
    SetField = 8,
    /// Duplicates the top-of-stack value (marking arena containers `SHARED`).
    Dup = 9,
    /// Unconditional jump to instruction index `imm32`.
    Jump = 10,
    /// Yields the top-of-stack value to the output batch; suspends mid-row when `BATCH_SIZE` is
    /// reached.
    Ret = 11,
    /// Pops initial value into accumulator slot `reg_a` (persists across `BACKTRACK`).
    AccInit = 12,
    /// Pops updated value into accumulator slot `reg_a` (persists across `BACKTRACK`); backtracks
    /// immediately when [`ACC_STEP_BACKTRACK`] is set in `flags`.
    AccStep = 13,
    /// Pushes accumulator slot `reg_a` onto the value stack (marking arena containers `SHARED`).
    AccLoad = 14,
    /// Begins recording traversed [`Op::Field`]/[`Op::Iter`] steps onto the fork-safe path tape.
    PathBegin = 15,
    /// Pops the traversed value and matching path-tape mark, pushing an array of recorded path
    /// steps onto the value stack.
    PathEnd = 16,
    /// Pushes local slot `reg_a` from the active call frame onto the value stack.
    LoadLocal = 17,
    /// Pops top-of-stack value into local slot `reg_a` of the active call frame.
    StoreLocal = 18,
}

/// Maps a forward [`Op`] to its dual backtrack opcode (`op as u8 + NUM_OPCODES`).
#[inline(always)]
#[must_use]
pub const fn on_backtrack(op: Op) -> u8 {
    (op as u8) + NUM_OPCODES
}

/// Strictly 64-bit bytecode instruction pairing [`Op`], `flags`, a 16-bit slot/register index
/// (`reg_a`), and a 32-bit immediate (`imm32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Instr {
    /// Operation code.
    pub op: Op,
    /// Instruction-specific bitflags (for example [`ACC_STEP_BACKTRACK`]).
    pub flags: u8,
    /// Local variable or accumulator slot index.
    pub reg_a: u16,
    /// Immediate operand (constant index, key index, or instruction PC).
    pub imm32: u32,
}

const _: () = assert!(core::mem::size_of::<Instr>() == 8);

impl Instr {
    /// Constructs a bytecode instruction with `flags = 0` and `reg_a = 0`.
    #[inline]
    #[must_use]
    pub const fn new(op: Op, imm32: u32) -> Self {
        Self {
            op,
            flags: 0,
            reg_a: 0,
            imm32,
        }
    }

    /// Constructs a bytecode instruction addressing slot `reg_a` with `flags = 0`.
    #[inline]
    #[must_use]
    pub const fn with_reg(op: Op, reg_a: u16, imm32: u32) -> Self {
        Self {
            op,
            flags: 0,
            reg_a,
            imm32,
        }
    }

    /// Constructs a bytecode instruction with explicit `flags`, `reg_a`, and `imm32`.
    #[inline]
    #[must_use]
    pub const fn with_flags(op: Op, flags: u8, reg_a: u16, imm32: u32) -> Self {
        Self {
            op,
            flags,
            reg_a,
            imm32,
        }
    }
}

/// Compiled bytecode program executed by `engine::vm::VectorVmOperator`.
#[derive(Debug, Clone, PartialEq)]
pub struct JqProgram {
    /// Flat instruction stream.
    pub code: Vec<Instr>,
    /// Constant pool indexed by [`Op::PushConst`].
    pub consts: Vec<ScalarValue>,
    /// Field-name constant pool indexed by [`Op::Field`] and [`Op::SetField`].
    pub key_consts: Vec<String>,
    /// Evaluation dialect governing arithmetic, truthiness, and comparisons.
    pub dialect: EvalDialect,
    /// Optional pinned output [`LogicalType`] preventing per-batch schema drift across batches.
    pub output_type: Option<LogicalType>,
    /// Optional zero-based input column indices passed through directly without VM boxing
    /// (empty forwards all input columns).
    pub passthrough_cols: Vec<usize>,
}

impl JqProgram {
    /// Creates a new [`JqProgram`] with the given instructions, constants, key names, and dialect.
    #[inline]
    #[must_use]
    pub const fn new(
        code: Vec<Instr>,
        consts: Vec<ScalarValue>,
        key_consts: Vec<String>,
        dialect: EvalDialect,
    ) -> Self {
        Self {
            code,
            consts,
            key_consts,
            dialect,
            output_type: None,
            passthrough_cols: Vec::new(),
        }
    }

    /// Pins every output batch materialized by this program to `ty` (e.g. [`LogicalType::Variant`]
    /// for polymorphic jq programs).
    #[inline]
    #[must_use]
    pub fn with_output_type(mut self, ty: LogicalType) -> Self {
        self.output_type = Some(ty);
        self
    }

    /// Selects the exact input column indices passed through zero-copy without VM boxing.
    #[inline]
    #[must_use]
    pub fn with_passthrough_cols(mut self, cols: Vec<usize>) -> Self {
        self.passthrough_cols = cols;
        self
    }
}
