CREATE TABLE IF NOT EXISTS pdm_downtime_reasons (
    id SERIAL PRIMARY KEY,
    code VARCHAR(50) UNIQUE NOT NULL,
    label VARCHAR(120) NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


CREATE TABLE IF NOT EXISTS pdm_downtime_events (
    id BIGSERIAL PRIMARY KEY,

    machine_id VARCHAR(100) NOT NULL,

    start_time TIMESTAMPTZ NOT NULL,
    end_time TIMESTAMPTZ NOT NULL,

    reason_id INTEGER NOT NULL
        REFERENCES pdm_downtime_reasons(id),

    comment TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT valid_downtime_period
        CHECK (end_time > start_time)
);


CREATE INDEX IF NOT EXISTS
    idx_downtime_events_machine_time
ON pdm_downtime_events (
    machine_id,
    start_time,
    end_time
);


INSERT INTO pdm_downtime_reasons
    (code, label)
VALUES
    ('MACHINE_FAILURE', 'Machine failure'),
    ('HYDRAULIC', 'Hydraulic system'),
    ('ELECTRICAL', 'Electrical / control system'),
    ('MECHANICAL', 'Mechanical problem'),
    ('MOLD_TOOLING', 'Mold / tooling problem'),
    ('MATERIAL_SHORTAGE', 'Material shortage'),
    ('MATERIAL_QUALITY', 'Material quality problem'),
    ('SETUP_CHANGEOVER', 'Setup / changeover'),
    ('PARAMETER_ADJUSTMENT', 'Parameter adjustment'),
    ('PLANNED_MAINTENANCE', 'Planned maintenance'),
    ('UNPLANNED_MAINTENANCE', 'Unplanned maintenance'),
    ('QUALITY_ISSUE', 'Quality issue'),
    ('OPERATOR_UNAVAILABLE', 'Operator unavailable'),
    ('WAITING_TECHNICIAN', 'Waiting for technician'),
    ('WAITING_MATERIAL', 'Waiting for material'),
    ('WAITING_TOOLING', 'Waiting for tooling'),
    ('NO_PRODUCTION_ORDER', 'Production planning / no order'),
    ('CLEANING', 'Cleaning'),
    ('SAFETY_STOP', 'Safety stop'),
    ('UTILITY_FAILURE', 'Utility failure'),
    ('OTHER', 'Other')

ON CONFLICT (code) DO NOTHING;