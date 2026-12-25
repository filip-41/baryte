//! Bytecode instruction set for the resumable fork-stack `JqVm`.

use alloc::string::String;
use alloc::vec::Vec;

use super::EvalDialect;
use crate::model::columnar::ScalarValue;

/// Total number of forward VM opcodes (`0..NUM_OPCODES`); backtrack opcodes occupy
/// `NUM_OPCODES..2 * NUM_OPCODES`.
pub(crate) const NUM_OPCODES: u8 = 12;

/// Forward bytecode opcodes executed by the resumable fork-stack `JqVm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Op {
    /// Pushes constant `consts[arg]` onto the VM value stack.
    PushConst = 0,
    /// Pushes the active row's input value onto the VM value stack.
    LoadInput = 1,
    /// Indexes the top-of-stack object by key constant `key_consts[arg]`.
    Field = 2,
    /// 1:N generator (`.[]`) over top-of-stack array or object; pushes a backtrack `ForkFrame`
    /// when multiple elements remain.
    Iter = 3,
    /// Branch generator (`a, b`): pushes a backtrack frame targeting PC `arg`, continues at `pc + 1`.
    Comma = 4,
    /// Pops `rhs`, `lhs` and pushes `lhs + rhs` under the program's [`EvalDialect`].
    Add = 5,
    /// Pops `rhs`, `lhs` and pushes `lhs > rhs` under the program's [`EvalDialect`].
    Gt = 6,
    /// Pops condition; backtracks when falsy, errors on non-bool under `Sql3vl`/`Sq`.
    Select = 7,
    /// Pops `new_val`, `obj`; COW-sets field `key_consts[arg]` on `obj` and pushes updated `obj`.
    SetField = 8,
    /// Duplicates the top-of-stack value (marking arena containers `SHARED`).
    Dup = 9,
    /// Unconditional jump to instruction index `arg`.
    Jump = 10,
    /// Yields the top-of-stack value to the output batch; suspends mid-row when `BATCH_SIZE` is
    /// reached.
    Ret = 11,
}

/// Maps a forward [`Op`] to its dual backtrack opcode (`op as u8 + NUM_OPCODES`).
#[inline(always)]
#[must_use]
pub const fn on_backtrack(op: Op) -> u8 {
    (op as u8) + NUM_OPCODES
}

/// One bytecode instruction pairing an [`Op`] with a 32-bit operand (`const_idx`, `key_idx`, or
/// jump target PC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Instr {
    /// Operation code.
    pub op: Op,
    /// Immediate operand (constant index, key index, or instruction PC).
    pub arg: u32,
}

impl Instr {
    /// Constructs a new bytecode instruction.
    #[inline]
    #[must_use]
    pub const fn new(op: Op, arg: u32) -> Self {
        Self { op, arg }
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
        }
    }
}
