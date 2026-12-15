-- Independent diagnosis cache; never appended to main-answer run events.
CREATE TABLE diagnosis_contradictions (
    run_id TEXT PRIMARY KEY,
    result_json TEXT NOT NULL
);

CREATE TABLE diagnosis_model_requests (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    record_json TEXT NOT NULL
);

CREATE TABLE diagnosis_context (
    run_id TEXT PRIMARY KEY,
    context_json TEXT NOT NULL
);
