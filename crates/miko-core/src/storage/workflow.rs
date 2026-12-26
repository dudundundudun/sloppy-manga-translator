//! MA-13.1: Durable SQLite storage for local workflows (`ai_workflow`) and their
//! phase/action steps (`ai_step`) in `StudioDb` (`user_version=3`).
//! Stores only technical IDs, plan hashes, MA-05 step definitions, input version hashes,
//! checkpoints, and verified outcomes — never chat messages or API secrets.
use super::{migration, StorageError, StudioDb};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

/// Exact 7 workflow states mandated by MA-13.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowState {
    Queued,
    Running,
    WaitingChoice,
    Partial,
    Done,
    Stopped,
    Failed,
}

impl WorkflowState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::WaitingChoice => "waiting_choice",
            Self::Partial => "partial",
            Self::Done => "done",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Queued => "в очереди",
            Self::Running => "выполняется",
            Self::WaitingChoice => "ждёт выбора",
            Self::Partial => "частично",
            Self::Done => "завершено",
            Self::Stopped => "остановлено",
            Self::Failed => "ошибка",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "waiting_choice" => Some(Self::WaitingChoice),
            "partial" => Some(Self::Partial),
            "done" => Some(Self::Done),
            "stopped" => Some(Self::Stopped),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Partial | Self::Done | Self::Stopped | Self::Failed
        )
    }
}

/// Step lifecycle states inside `ai_step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowStepState {
    Queued,
    Running,
    WaitingChoice,
    Partial,
    Done,
    Stopped,
    Failed,
    Skipped,
    Unavailable,
}

impl WorkflowStepState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::WaitingChoice => "waiting_choice",
            Self::Partial => "partial",
            Self::Done => "done",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
            Self::Unavailable => "unavailable",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Queued => "в очереди",
            Self::Running => "выполняется",
            Self::WaitingChoice => "ждёт выбора",
            Self::Partial => "частично",
            Self::Done => "завершено",
            Self::Stopped => "остановлено",
            Self::Failed => "ошибка",
            Self::Skipped => "пропущено",
            Self::Unavailable => "недоступно",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "queued" => Some(Self::Queued),
            "running" => Some(Self::Running),
            "waiting_choice" => Some(Self::WaitingChoice),
            "partial" => Some(Self::Partial),
            "done" => Some(Self::Done),
            "stopped" => Some(Self::Stopped),
            "failed" => Some(Self::Failed),
            "skipped" => Some(Self::Skipped),
            "unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowRecord {
    pub id: String,
    pub operation_key: String,
    pub schema_version: u32,
    pub preset: String,
    pub title: String,
    pub entry_point: String,
    pub owner_tab: String,
    pub folder_path: String,
    pub target_lang: String,
    pub scope_json: String,
    pub plan_json: String,
    pub plan_hash: String,
    pub options_json: String,
    pub state: WorkflowState,
    pub subphase: String,
    pub uncertain_reason: String,
    pub folder_run_id: String,
    pub report_json: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowStepRecord {
    pub id: String,
    pub workflow_id: String,
    pub step_key: String,
    pub phase: u8,
    pub action_kind: String,
    pub depends_on_json: String,
    pub enabled: bool,
    pub params_json: String,
    pub input_version_hash: String,
    pub state: WorkflowStepState,
    pub child_operation_id: String,
    pub checkpoint_json: String,
    pub result_json: String,
    pub error_text: String,
    pub started_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowWithSteps {
    pub workflow: WorkflowRecord,
    pub steps: Vec<WorkflowStepRecord>,
}

#[derive(Debug, Clone)]
pub struct NewWorkflowInput {
    pub operation_key: String,
    pub schema_version: u32,
    pub preset: String,
    pub title: String,
    pub entry_point: String,
    pub owner_tab: String,
    pub folder_path: String,
    pub target_lang: String,
    pub scope_json: String,
    pub plan_json: String,
    pub plan_hash: String,
    pub options_json: String,
    pub initial_state: WorkflowState,
}

#[derive(Debug, Clone)]
pub struct NewStepInput {
    pub step_key: String,
    pub phase: u8,
    pub action_kind: String,
    pub depends_on_json: String,
    pub enabled: bool,
    pub params_json: String,
    pub input_version_hash: String,
    pub initial_state: WorkflowStepState,
    pub result_json: String,
    pub error_text: String,
}

#[derive(Debug, Clone, Default)]
pub struct StepUpdatePatch {
    pub state: Option<WorkflowStepState>,
    pub input_version_hash: Option<String>,
    pub child_operation_id: Option<String>,
    pub checkpoint_json: Option<String>,
    pub result_json: Option<String>,
    pub error_text: Option<String>,
    pub mark_started: bool,
}

fn row_to_workflow(r: &rusqlite::Row<'_>) -> rusqlite::Result<WorkflowRecord> {
    let state_s: String = r.get(13)?;
    Ok(WorkflowRecord {
        id: r.get(0)?,
        operation_key: r.get(1)?,
        schema_version: r.get::<_, u32>(2)?,
        preset: r.get(3)?,
        title: r.get(4)?,
        entry_point: r.get(5)?,
        owner_tab: r.get(6)?,
        folder_path: r.get(7)?,
        target_lang: r.get(8)?,
        scope_json: r.get(9)?,
        plan_json: r.get(10)?,
        plan_hash: r.get(11)?,
        options_json: r.get(12)?,
        state: WorkflowState::parse(&state_s).unwrap_or(WorkflowState::Failed),
        subphase: r.get(14)?,
        uncertain_reason: r.get(15)?,
        folder_run_id: r.get(16)?,
        report_json: r.get(17)?,
        created_at: r.get(18)?,
        updated_at: r.get(19)?,
    })
}

fn row_to_step(r: &rusqlite::Row<'_>) -> rusqlite::Result<WorkflowStepRecord> {
    let state_s: String = r.get(9)?;
    Ok(WorkflowStepRecord {
        id: r.get(0)?,
        workflow_id: r.get(1)?,
        step_key: r.get(2)?,
        phase: r.get::<_, u8>(3)?,
        action_kind: r.get(4)?,
        depends_on_json: r.get(5)?,
        enabled: r.get::<_, i64>(6)? != 0,
        params_json: r.get(7)?,
        input_version_hash: r.get(8)?,
        state: WorkflowStepState::parse(&state_s).unwrap_or(WorkflowStepState::Failed),
        child_operation_id: r.get(10)?,
        checkpoint_json: r.get(11)?,
        result_json: r.get(12)?,
        error_text: r.get(13)?,
        started_at: r.get(14)?,
        updated_at: r.get(15)?,
    })
}

const WF_COLS: &str = "id, operation_key, schema_version, preset, title, entry_point, owner_tab, \
     folder_path, target_lang, scope_json, plan_json, plan_hash, options_json, state, subphase, \
     uncertain_reason, folder_run_id, report_json, created_at, updated_at";

const STEP_COLS: &str = "id, workflow_id, step_key, phase, action_kind, depends_on_json, enabled, \
     params_json, input_version_hash, state, child_operation_id, checkpoint_json, result_json, \
     error_text, started_at, updated_at";

impl StudioDb {
    /// Atomically creates a workflow and all its steps, enforcing `operation_key` idempotency (X13):
    /// - same `operation_key` + same `plan_hash` -> returns `(existing, true)` without duplicating;
    /// - same `operation_key` + different `plan_hash` -> returns `StorageError::Conflict`.
    pub fn create_workflow_with_steps(
        &self,
        input: &NewWorkflowInput,
        steps: &[NewStepInput],
    ) -> Result<(WorkflowWithSteps, bool), StorageError> {
        let mut guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = guard.transaction()?;

        let existing: Option<WorkflowRecord> = tx
            .query_row(
                &format!("SELECT {WF_COLS} FROM ai_workflow WHERE operation_key = ?1"),
                params![input.operation_key],
                row_to_workflow,
            )
            .optional()?;
        if let Some(wf) = existing {
            if wf.plan_hash != input.plan_hash {
                return Err(StorageError::Conflict);
            }
            let mut st = tx.prepare(&format!(
                "SELECT {STEP_COLS} FROM ai_step WHERE workflow_id = ?1 ORDER BY phase ASC, rowid ASC"
            ))?;
            let step_rows = st
                .query_map(params![wf.id], row_to_step)?
                .collect::<Result<Vec<_>, _>>()?;
            drop(st);
            tx.commit()?;
            return Ok((
                WorkflowWithSteps {
                    workflow: wf,
                    steps: step_rows,
                },
                true,
            ));
        }

        let now = Self::unix_ts();
        let wf_id = migration::nonce()?;
        tx.execute(
            "INSERT INTO ai_workflow (
                id, operation_key, schema_version, preset, title, entry_point, owner_tab,
                folder_path, target_lang, scope_json, plan_json, plan_hash, options_json,
                state, subphase, uncertain_reason, folder_run_id, report_json, created_at, updated_at
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,'','','','{}',?15,?15)",
            params![
                wf_id,
                input.operation_key,
                input.schema_version,
                input.preset,
                input.title,
                input.entry_point,
                input.owner_tab,
                input.folder_path,
                input.target_lang,
                input.scope_json,
                input.plan_json,
                input.plan_hash,
                input.options_json,
                input.initial_state.as_str(),
                now,
            ],
        )?;

        let mut step_records = Vec::with_capacity(steps.len());
        for s in steps {
            let sid = migration::nonce()?;
            tx.execute(
                "INSERT INTO ai_step (
                    id, workflow_id, step_key, phase, action_kind, depends_on_json, enabled,
                    params_json, input_version_hash, state, child_operation_id, checkpoint_json,
                    result_json, error_text, started_at, updated_at
                 ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'','{}',?11,?12,0,?13)",
                params![
                    sid,
                    wf_id,
                    s.step_key,
                    s.phase,
                    s.action_kind,
                    s.depends_on_json,
                    i64::from(s.enabled),
                    s.params_json,
                    s.input_version_hash,
                    s.initial_state.as_str(),
                    s.result_json,
                    s.error_text,
                    now,
                ],
            )?;
            step_records.push(WorkflowStepRecord {
                id: sid,
                workflow_id: wf_id.clone(),
                step_key: s.step_key.clone(),
                phase: s.phase,
                action_kind: s.action_kind.clone(),
                depends_on_json: s.depends_on_json.clone(),
                enabled: s.enabled,
                params_json: s.params_json.clone(),
                input_version_hash: s.input_version_hash.clone(),
                state: s.initial_state,
                child_operation_id: String::new(),
                checkpoint_json: "{}".to_string(),
                result_json: s.result_json.clone(),
                error_text: s.error_text.clone(),
                started_at: 0,
                updated_at: now,
            });
        }

        tx.commit()?;
        let wf = WorkflowRecord {
            id: wf_id,
            operation_key: input.operation_key.clone(),
            schema_version: input.schema_version,
            preset: input.preset.clone(),
            title: input.title.clone(),
            entry_point: input.entry_point.clone(),
            owner_tab: input.owner_tab.clone(),
            folder_path: input.folder_path.clone(),
            target_lang: input.target_lang.clone(),
            scope_json: input.scope_json.clone(),
            plan_json: input.plan_json.clone(),
            plan_hash: input.plan_hash.clone(),
            options_json: input.options_json.clone(),
            state: input.initial_state,
            subphase: String::new(),
            uncertain_reason: String::new(),
            folder_run_id: String::new(),
            report_json: "{}".to_string(),
            created_at: now,
            updated_at: now,
        };
        Ok((
            WorkflowWithSteps {
                workflow: wf,
                steps: step_records,
            },
            false,
        ))
    }

    pub fn get_workflow(&self, id: &str) -> Result<Option<WorkflowWithSteps>, StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let Some(wf) = guard
            .query_row(
                &format!("SELECT {WF_COLS} FROM ai_workflow WHERE id = ?1"),
                params![id],
                row_to_workflow,
            )
            .optional()?
        else {
            return Ok(None);
        };
        let mut st = guard.prepare(&format!(
            "SELECT {STEP_COLS} FROM ai_step WHERE workflow_id = ?1 ORDER BY phase ASC, rowid ASC"
        ))?;
        let steps = st
            .query_map(params![id], row_to_step)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(WorkflowWithSteps {
            workflow: wf,
            steps,
        }))
    }

    pub fn get_workflow_by_operation_key(
        &self,
        op_key: &str,
    ) -> Result<Option<WorkflowWithSteps>, StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let Some(wf) = guard
            .query_row(
                &format!("SELECT {WF_COLS} FROM ai_workflow WHERE operation_key = ?1"),
                params![op_key],
                row_to_workflow,
            )
            .optional()?
        else {
            return Ok(None);
        };
        let mut st = guard.prepare(&format!(
            "SELECT {STEP_COLS} FROM ai_step WHERE workflow_id = ?1 ORDER BY phase ASC, rowid ASC"
        ))?;
        let steps = st
            .query_map(params![wf.id], row_to_step)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(WorkflowWithSteps {
            workflow: wf,
            steps,
        }))
    }

    pub fn list_workflows(
        &self,
        folder_path: Option<&str>,
        target_lang: Option<&str>,
        limit: usize,
    ) -> Result<Vec<WorkflowRecord>, StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let lim = limit.clamp(1, 200) as i64;
        if let (Some(folder), Some(lang)) = (folder_path, target_lang) {
            let mut st = guard.prepare(&format!(
                "SELECT {WF_COLS} FROM ai_workflow
                 WHERE folder_path = ?1 AND target_lang = ?2
                 ORDER BY updated_at DESC, created_at DESC LIMIT ?3"
            ))?;
            let rows = st
                .query_map(params![folder, lang, lim], row_to_workflow)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        } else {
            let mut st = guard.prepare(&format!(
                "SELECT {WF_COLS} FROM ai_workflow
                 ORDER BY updated_at DESC, created_at DESC LIMIT ?1"
            ))?;
            let rows = st
                .query_map(params![lim], row_to_workflow)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        }
    }

    pub fn update_workflow_state(
        &self,
        id: &str,
        state: WorkflowState,
        subphase: &str,
        uncertain_reason: &str,
        folder_run_id: Option<&str>,
        report_json: Option<&str>,
    ) -> Result<(), StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let now = Self::unix_ts();
        guard.execute(
            "UPDATE ai_workflow
             SET state = ?2,
                 subphase = ?3,
                 uncertain_reason = ?4,
                 folder_run_id = COALESCE(?5, folder_run_id),
                 report_json = COALESCE(?6, report_json),
                 updated_at = ?7
             WHERE id = ?1",
            params![
                id,
                state.as_str(),
                subphase,
                uncertain_reason,
                folder_run_id,
                report_json,
                now,
            ],
        )?;
        Ok(())
    }

    pub fn update_workflow_reconciled_scope(
        &self,
        id: &str,
        scope_json: &str,
        plan_hash: &str,
    ) -> Result<(), StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let now = Self::unix_ts();
        guard.execute(
            "UPDATE ai_workflow
             SET scope_json = ?2,
                 plan_hash = ?3,
                 updated_at = ?4
             WHERE id = ?1",
            params![id, scope_json, plan_hash, now],
        )?;
        Ok(())
    }

    pub fn update_step(
        &self,
        workflow_id: &str,
        step_key: &str,
        patch: &StepUpdatePatch,
    ) -> Result<(), StorageError> {
        let guard = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let now = Self::unix_ts();
        let started_val: Option<i64> = patch.mark_started.then_some(now);
        guard.execute(
            "UPDATE ai_step
             SET state = COALESCE(?3, state),
                 input_version_hash = COALESCE(?4, input_version_hash),
                 child_operation_id = COALESCE(?5, child_operation_id),
                 checkpoint_json = COALESCE(?6, checkpoint_json),
                 result_json = COALESCE(?7, result_json),
                 error_text = COALESCE(?8, error_text),
                 started_at = CASE WHEN ?9 IS NOT NULL AND started_at = 0 THEN ?9 ELSE started_at END,
                 updated_at = ?10
             WHERE workflow_id = ?1 AND step_key = ?2",
            params![
                workflow_id,
                step_key,
                patch.state.map(|s| s.as_str()),
                patch.input_version_hash.as_deref(),
                patch.child_operation_id.as_deref(),
                patch.checkpoint_json.as_deref(),
                patch.result_json.as_deref(),
                patch.error_text.as_deref(),
                started_val,
                now,
            ],
        )?;
        guard.execute(
            "UPDATE ai_workflow SET updated_at = ?2 WHERE id = ?1",
            params![workflow_id, now],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workflow_crud_idempotency_and_step_updates() {
        let db = StudioDb::open_in_memory().unwrap();
        let inp = NewWorkflowInput {
            operation_key: "wf_op_test_001".into(),
            schema_version: 1,
            preset: "full_processing".into(),
            title: "Полная обработка".into(),
            entry_point: "button".into(),
            owner_tab: "0123456789abcdef0123456789abcdef".into(),
            folder_path: "C:/manga/ch01".into(),
            target_lang: "ru".into(),
            scope_json: r#"{"pages":["01.png"]}"#.into(),
            plan_json: r#"{"steps":[]}"#.into(),
            plan_hash: "hash_v1".into(),
            options_json: r#"{"story_types":["annotation"]}"#.into(),
            initial_state: WorkflowState::Queued,
        };
        let steps = vec![
            NewStepInput {
                step_key: "phase1_check".into(),
                phase: 1,
                action_kind: "read_status".into(),
                depends_on_json: "[]".into(),
                enabled: true,
                params_json: "{}".into(),
                input_version_hash: "in_1".into(),
                initial_state: WorkflowStepState::Queued,
                result_json: "{}".into(),
                error_text: String::new(),
            },
            NewStepInput {
                step_key: "phase4_choice".into(),
                phase: 4,
                action_kind: "apply_redraw_layer".into(),
                depends_on_json: r#"["phase1_check"]"#.into(),
                enabled: true,
                params_json: "{}".into(),
                input_version_hash: "in_4".into(),
                initial_state: WorkflowStepState::Queued,
                result_json: "{}".into(),
                error_text: String::new(),
            },
        ];

        // First insert creates durable workflow + 2 steps
        let (created, replayed) = db.create_workflow_with_steps(&inp, &steps).unwrap();
        assert!(!replayed);
        assert_eq!(created.workflow.state, WorkflowState::Queued);
        assert_eq!(created.steps.len(), 2);

        // X13: same operation_key + same plan_hash -> replayed without duplicate
        let (same, replayed2) = db.create_workflow_with_steps(&inp, &steps).unwrap();
        assert!(replayed2);
        assert_eq!(same.workflow.id, created.workflow.id);
        assert_eq!(db.list_workflows(None, None, 20).unwrap().len(), 1);

        // X13: same operation_key + different plan_hash -> Conflict
        let mut mutated = inp.clone();
        mutated.plan_hash = "hash_v2".into();
        assert!(matches!(
            db.create_workflow_with_steps(&mutated, &steps),
            Err(StorageError::Conflict)
        ));

        // State & step updates
        db.update_workflow_state(
            &created.workflow.id,
            WorkflowState::WaitingChoice,
            "phase_4_choice",
            "",
            Some("run_99"),
            None,
        )
        .unwrap();
        db.update_step(
            &created.workflow.id,
            "phase1_check",
            &StepUpdatePatch {
                state: Some(WorkflowStepState::Done),
                result_json: Some(r#"{"pages":1}"#.into()),
                mark_started: true,
                ..Default::default()
            },
        )
        .unwrap();

        let loaded = db.get_workflow(&created.workflow.id).unwrap().unwrap();
        assert_eq!(loaded.workflow.state, WorkflowState::WaitingChoice);
        assert_eq!(loaded.workflow.folder_run_id, "run_99");
        assert_eq!(loaded.steps[0].state, WorkflowStepState::Done);
        assert!(loaded.steps[0].started_at > 0);
    }
}
