//! Composable worker-local [`PushOperator`]s (`FilterOp`, `ProjectOp`, `VmPushOp`)
//! and pipeline factory aliases.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::host::CancelToken;
use crate::ir::{EvalDialect, Expr, ExprArena, ExprId, JqProgram};
use crate::model::columnar::{BATCH_SIZE, BudgetAccount, DynMorselSource, OwnedBatch, VectorBatch};

use super::super::EngineError;
use super::super::budget::{BudgetPool, MemoryReservation};
use super::super::filter::apply_filter_arena;
use super::super::project::apply_project_arena_owned;
use super::super::vm::{ValueHandle, VectorVmOperator, VmStore};
use super::ArtifactStore;

/// Execution status returned by a [`PushOperator`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpStatus {
    /// Consumed input and needs another batch (or [`PushOperator::finish`]).
    NeedMoreInput,
    /// Emitted output and has more buffered output for the same input (1:N or multi-batch drain).
    HaveMoreOutput,
    /// Terminated early and needs no more input.
    Finished,
}

/// Composable push-based vectorized operator supporting 1:0, 1:1, 1:N, N:1, and early-stop flow.
pub trait PushOperator: Send {
    /// Operator label recorded in [`super::super::QueryProfile`].
    fn name(&self) -> &'static str;

    /// Optional zero-copy in-place filter hook run directly on borrowed scan batches.
    fn try_filter_in_place(
        &mut self,
        _batch: &mut VectorBatch<'_>,
    ) -> Option<Result<(), EngineError>> {
        None
    }

    /// Optional zero-copy execution directly on a borrowed scan batch, avoiding scan-batch
    /// reallocation and cloning when the operator gathers its own output batches.
    fn try_execute_borrowed(
        &mut self,
        _batch: &VectorBatch<'_>,
        _output: &mut Option<OwnedBatch>,
        _cancel: &dyn CancelToken,
    ) -> Option<Result<OpStatus, EngineError>> {
        None
    }

    /// Processes an incoming `input` batch (or `None` to poll additional output after
    /// [`OpStatus::HaveMoreOutput`]), writing any emitted batch into `output`.
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError>;

    /// Processes an incoming `input` batch while polling `cancel` inside long-running loops.
    fn execute_with_cancel(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        _cancel: &dyn CancelToken,
    ) -> Result<OpStatus, EngineError> {
        self.execute(input, output)
    }

    /// Flushes any buffered state at end-of-stream.
    fn finish(&mut self, _output: &mut Option<OwnedBatch>) -> Result<OpStatus, EngineError> {
        Ok(OpStatus::Finished)
    }
}

/// Thread-safe factory constructing one worker-local [`PushOperator`] per parallel worker.
pub type OpFactory = Arc<dyn Fn() -> Box<dyn PushOperator> + Send + Sync>;

/// Thread-safe factory constructing one worker-local [`PushOperator`] per parallel worker with
/// read-only access to upstream [`ArtifactStore`] entries and the stage [`BudgetAccount`].
pub type ArtifactOpFactory = Arc<
    dyn Fn(&ArtifactStore, &Arc<dyn BudgetAccount>) -> Result<Box<dyn PushOperator>, EngineError>
        + Send
        + Sync,
>;

/// Thread-safe factory constructing a [`DynMorselSource`] lazily from upstream [`ArtifactStore`]
/// entries and the stage [`BudgetAccount`].
pub type ArtifactSourceFactory = Arc<
    dyn Fn(
            &ArtifactStore,
            &Arc<dyn BudgetAccount>,
        ) -> Result<Box<dyn DynMorselSource<'static>>, EngineError>
        + Send
        + Sync,
>;

/// Vectorized filter [`PushOperator`].
pub struct FilterOp {
    arena: ExprArena,
    root: ExprId,
    dialect: EvalDialect,
    sel_scratch: Vec<u32>,
}

impl FilterOp {
    /// Creates a new [`FilterOp`] evaluating `expr` under `dialect`.
    #[inline]
    #[must_use]
    pub fn new(expr: Expr, dialect: EvalDialect) -> Self {
        let mut arena = ExprArena::new();
        let root = arena.lower_expr(&expr);
        Self::from_arena(arena, root, dialect)
    }
    /// Creates a new [`FilterOp`] directly from a canonical [`ExprArena`] and [`ExprId`].
    #[inline]
    #[must_use]
    pub fn from_arena(arena: ExprArena, root: ExprId, dialect: EvalDialect) -> Self {
        Self {
            arena,
            root,
            dialect,
            sel_scratch: Vec::with_capacity(BATCH_SIZE),
        }
    }
}

impl PushOperator for FilterOp {
    #[inline]
    fn name(&self) -> &'static str {
        "Filter"
    }
    #[inline]
    fn try_filter_in_place(
        &mut self,
        batch: &mut VectorBatch<'_>,
    ) -> Option<Result<(), EngineError>> {
        Some(apply_filter_arena(
            batch,
            &self.arena,
            self.root,
            self.dialect,
            &mut self.sel_scratch,
        ))
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(mut batch) = input {
            apply_filter_arena(
                &mut batch,
                &self.arena,
                self.root,
                self.dialect,
                &mut self.sel_scratch,
            )?;
            if !batch.is_empty() {
                *output = Some(batch);
            }
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

/// Vectorized projection [`PushOperator`].
pub struct ProjectOp {
    arena: ExprArena,
    exprs: Vec<ExprId>,
    dialect: EvalDialect,
}

impl ProjectOp {
    /// Creates a new [`ProjectOp`] evaluating `exprs` under `dialect`.
    #[inline]
    #[must_use]
    pub fn new(exprs: Vec<Expr>, dialect: EvalDialect) -> Self {
        let mut arena = ExprArena::new();
        let ids = exprs.iter().map(|e| arena.lower_expr(e)).collect();
        Self::from_arena(arena, ids, dialect)
    }
    /// Creates a new [`ProjectOp`] directly from a canonical [`ExprArena`] and [`ExprId`] list.
    #[inline]
    #[must_use]
    pub fn from_arena(arena: ExprArena, exprs: Vec<ExprId>, dialect: EvalDialect) -> Self {
        Self {
            arena,
            exprs,
            dialect,
        }
    }
}

impl PushOperator for ProjectOp {
    #[inline]
    fn name(&self) -> &'static str {
        "Project"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            let projected =
                apply_project_arena_owned(batch, &self.arena, &self.exprs, self.dialect)?;
            if !projected.is_empty() {
                *output = Some(projected);
            }
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

/// Resumable 1:N [`PushOperator`] executing a compiled [`JqProgram`] via [`VectorVmOperator`].
pub struct VmPushOp {
    vm: VectorVmOperator<'static>,
    input_col: usize,
    has_active_input: bool,
    reservation: Option<MemoryReservation>,
    cancel: Option<Arc<dyn CancelToken + Send + Sync>>,
}

impl VmPushOp {
    /// Creates a new [`VmPushOp`] running `program` over column `input_col`.
    #[must_use]
    pub fn new(program: &JqProgram, input_col: usize) -> Self {
        Self {
            vm: VectorVmOperator::from_program(program, VmStore::new(&[])),
            input_col,
            has_active_input: false,
            reservation: None,
            cancel: None,
        }
    }
    /// Attaches a [`BudgetPool`] enforcing persistent working-memory and output-buffer limits.
    #[must_use]
    pub fn with_budget(mut self, pool: Arc<BudgetPool>) -> Self {
        let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool) as Arc<dyn BudgetAccount>;
        self.vm = self.vm.with_output_budget(acct);
        self.reservation = Some(pool.register_reservation(0));
        self
    }
    /// Attaches a cooperative [`CancelToken`] polled during standalone [`PushOperator::execute`]
    /// calls.
    #[must_use]
    pub fn with_cancel(mut self, cancel: Arc<dyn CancelToken + Send + Sync>) -> Self {
        self.cancel = Some(cancel);
        self
    }
    /// Returns a reference to the underlying [`VectorVmOperator`].
    #[inline]
    #[must_use]
    pub const fn vm(&self) -> &VectorVmOperator<'static> {
        &self.vm
    }

    fn step(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        cancel: Option<&dyn CancelToken>,
    ) -> Result<OpStatus, EngineError> {
        if let Some(batch) = input {
            super::super::check_col(self.input_col, batch.columns.len())?;
            let col = &batch.columns[self.input_col];
            let row_inputs: Vec<ValueHandle> = (0..batch.len())
                .map(|i| {
                    let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                    self.vm.store.from_column_row(col, phys)
                })
                .collect();
            self.vm.push_input(batch, row_inputs);
            self.has_active_input = true;
        }
        if !self.has_active_input {
            return Ok(OpStatus::NeedMoreInput);
        }
        if let Some(out_batch) = self
            .vm
            .get_output_with_cancel(self.reservation.as_mut(), cancel)?
        {
            *output = Some(out_batch);
            return Ok(OpStatus::HaveMoreOutput);
        }
        self.has_active_input = false;
        self.vm.compact_idle_store();
        if let Some(res) = self.reservation.as_mut() {
            let _ = self.vm.store.sync_reservation(res);
        }
        Ok(OpStatus::NeedMoreInput)
    }
}

impl PushOperator for VmPushOp {
    #[inline]
    fn name(&self) -> &'static str {
        "VectorVm"
    }
    fn execute(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
    ) -> Result<OpStatus, EngineError> {
        let cancel = self.cancel.clone();
        self.step(
            input,
            output,
            cancel.as_deref().map(|c| c as &dyn CancelToken),
        )
    }
    fn execute_with_cancel(
        &mut self,
        input: Option<OwnedBatch>,
        output: &mut Option<OwnedBatch>,
        cancel: &dyn CancelToken,
    ) -> Result<OpStatus, EngineError> {
        self.step(input, output, Some(cancel))
    }
}
