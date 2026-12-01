CREATE TABLE IF NOT EXISTS maintenance_task_definitions (
 id BIGSERIAL PRIMARY KEY, machine_id TEXT NOT NULL, arburg_job_number TEXT,
 task_name TEXT NOT NULL, component_subsystem TEXT NOT NULL, description TEXT,
 source_classification TEXT NOT NULL, interval_value DOUBLE PRECISION,
 interval_unit TEXT, counter_basis TEXT NOT NULL, condition_code TEXT, effect TEXT,
 document_name TEXT, document_page TEXT, supporting_excerpt TEXT,
 active BOOLEAN NOT NULL DEFAULT TRUE, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
 UNIQUE(machine_id, source_classification, arburg_job_number, task_name, counter_basis, interval_value)
);
CREATE TABLE IF NOT EXISTS maintenance_task_state (
 task_id BIGINT PRIMARY KEY REFERENCES maintenance_task_definitions(id) ON DELETE CASCADE,
 workflow_status TEXT NOT NULL DEFAULT 'NOT_STARTED', last_completed_at TIMESTAMPTZ,
 last_completed_counter DOUBLE PRECISION, next_due_counter DOUBLE PRECISION,
 next_due_date DATE, assigned_to TEXT, planned_date DATE,
 updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS maintenance_work_history (
 id BIGSERIAL PRIMARY KEY,
 task_id BIGINT NOT NULL REFERENCES maintenance_task_definitions(id) ON DELETE CASCADE,
 timestamp TIMESTAMPTZ NOT NULL DEFAULT now(), action_type TEXT NOT NULL,
 old_status TEXT, new_status TEXT, comment TEXT, counter_value DOUBLE PRECISION,
 counter_basis TEXT, user_name TEXT NOT NULL
);
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS operational BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS superseded_by_task_id BIGINT REFERENCES maintenance_task_definitions(id);
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS mapping_status TEXT NOT NULL DEFAULT 'RESOLVED';
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_document TEXT;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_source TEXT;
ALTER TABLE maintenance_task_definitions ADD COLUMN IF NOT EXISTS instruction_source_pages JSONB;
