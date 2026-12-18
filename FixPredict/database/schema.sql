-- FixPredict AI SQLite Schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('resident', 'admin')),
    block TEXT,
    flat_number TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks_flats (
    block TEXT NOT NULL,
    flat_number TEXT NOT NULL,
    PRIMARY KEY (block, flat_number)
);

CREATE TABLE IF NOT EXISTS category_sla (
    category TEXT PRIMARY KEY,
    sla_hours REAL NOT NULL CHECK (sla_hours > 0)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    block TEXT NOT NULL,
    flat_number TEXT NOT NULL,
    category TEXT NOT NULL CHECK (
        category IN (
            'Plumbing',
            'Water Leakage',
            'Lift Malfunction',
            'Electrical',
            'Structural',
            'Security',
            'Waste Management',
            'Other'
        )
    ),
    reported_severity TEXT NOT NULL CHECK (reported_severity IN ('Low', 'Medium', 'High', 'Severe')),
    verified_severity TEXT CHECK (verified_severity IS NULL OR verified_severity IN ('Low', 'Medium', 'High', 'Severe')),
    description TEXT NOT NULL CHECK (length(trim(description)) >= 5),
    residents_affected INTEGER NOT NULL DEFAULT 1 CHECK (residents_affected >= 1),
    reported_date TEXT NOT NULL,
    resolved_date TEXT,
    complaint_status TEXT NOT NULL DEFAULT 'Open' CHECK (
        complaint_status IN ('Open', 'Assigned', 'In Progress', 'Resolved', 'Closed', 'Reopened')
    ),
    priority_level TEXT NOT NULL DEFAULT 'P3 Medium' CHECK (
        priority_level IN ('P1 Urgent', 'P2 High', 'P3 Medium', 'P4 Low')
    ),
    priority_overridden INTEGER NOT NULL DEFAULT 0 CHECK (priority_overridden IN (0, 1)),
    is_emergency_flag INTEGER NOT NULL DEFAULT 0 CHECK (is_emergency_flag IN (0, 1)),
    reopened_count INTEGER NOT NULL DEFAULT 0 CHECK (reopened_count >= 0),
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS complaint_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('Open', 'Assigned', 'In Progress', 'Resolved', 'Closed', 'Reopened')
    ),
    changed_by INTEGER NOT NULL,
    changed_at TEXT NOT NULL,
    note TEXT,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE,
    FOREIGN KEY (changed_by) REFERENCES users (user_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS complaint_comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    comment_text TEXT NOT NULL CHECK (length(trim(comment_text)) > 0),
    created_at TEXT NOT NULL,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    predicted_probability REAL NOT NULL CHECK (predicted_probability >= 0.0 AND predicted_probability <= 1.0),
    predicted_class INTEGER NOT NULL CHECK (predicted_class IN (0, 1)),
    threshold_used REAL NOT NULL CHECK (threshold_used >= 0.0 AND threshold_used <= 1.0),
    model_version TEXT NOT NULL,
    feature_snapshot_json TEXT NOT NULL,
    explanation_json TEXT NOT NULL,
    prediction_date TEXT NOT NULL,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS technicians (
    technician_id INTEGER PRIMARY KEY AUTOINCREMENT,
    technician_name TEXT NOT NULL,
    specialization TEXT NOT NULL,
    availability INTEGER NOT NULL DEFAULT 1 CHECK (availability IN (0, 1)),
    phone TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assignments (
    assignment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    technician_id INTEGER NOT NULL,
    assigned_date TEXT NOT NULL,
    resolution_date TEXT,
    assigned_by INTEGER NOT NULL,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE,
    FOREIGN KEY (technician_id) REFERENCES technicians (technician_id) ON DELETE RESTRICT,
    FOREIGN KEY (assigned_by) REFERENCES users (user_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS prediction_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    prediction_id INTEGER NOT NULL,
    reviewer_id INTEGER NOT NULL,
    actual_outcome INTEGER NOT NULL CHECK (actual_outcome IN (0, 1)),
    override_reason TEXT,
    review_date TEXT NOT NULL,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE,
    FOREIGN KEY (prediction_id) REFERENCES predictions (prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (reviewer_id) REFERENCES users (user_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS priority_overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_id INTEGER NOT NULL,
    admin_id INTEGER NOT NULL,
    old_priority TEXT NOT NULL,
    new_priority TEXT NOT NULL,
    reason TEXT NOT NULL CHECK (length(trim(reason)) >= 3),
    created_at TEXT NOT NULL,
    FOREIGN KEY (complaint_id) REFERENCES complaints (complaint_id) ON DELETE CASCADE,
    FOREIGN KEY (admin_id) REFERENCES users (user_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    action TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_id INTEGER,
    details TEXT,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    message TEXT NOT NULL,
    is_read INTEGER NOT NULL DEFAULT 0 CHECK (is_read IN (0, 1)),
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
);

-- Indexes for analytical queries, queue sorting, and feature computation
CREATE INDEX IF NOT EXISTS idx_complaints_user ON complaints (user_id);
CREATE INDEX IF NOT EXISTS idx_complaints_status ON complaints (complaint_status);
CREATE INDEX IF NOT EXISTS idx_complaints_block_cat_date ON complaints (block, category, reported_date);
CREATE INDEX IF NOT EXISTS idx_complaints_flat_cat_date ON complaints (block, flat_number, category, reported_date);
CREATE INDEX IF NOT EXISTS idx_predictions_complaint_date ON predictions (complaint_id, prediction_date DESC);
CREATE INDEX IF NOT EXISTS idx_assignments_complaint ON assignments (complaint_id);
CREATE INDEX IF NOT EXISTS idx_assignments_tech ON assignments (technician_id, resolution_date);
CREATE INDEX IF NOT EXISTS idx_notifications_user_read ON notifications (user_id, is_read, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp ON audit_log (timestamp DESC);
