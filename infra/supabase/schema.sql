-- CoffeeDoc schema for Supabase / Postgres.
-- Generated from src/api/storage.py (the API also creates these tables on startup).
-- Run in Supabase: Dashboard -> SQL Editor -> paste -> Run.

CREATE TABLE IF NOT EXISTS feedback (
	id SERIAL NOT NULL,
	trace_id VARCHAR(64),
	score INTEGER,
	comment TEXT,
	created_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (id)
);
CREATE INDEX IF NOT EXISTS ix_feedback_trace_id ON feedback (trace_id);

CREATE TABLE IF NOT EXISTS messages (
	id SERIAL NOT NULL,
	session_id VARCHAR(64) NOT NULL,
	trace_id VARCHAR(64),
	role VARCHAR(16) NOT NULL,
	content TEXT NOT NULL,
	payload TEXT,
	created_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (id)
);
CREATE INDEX IF NOT EXISTS ix_messages_created_at ON messages (created_at);
CREATE INDEX IF NOT EXISTS ix_messages_session_id ON messages (session_id);
CREATE INDEX IF NOT EXISTS ix_messages_trace_id ON messages (trace_id);

CREATE TABLE IF NOT EXISTS requests (
	trace_id VARCHAR(64) NOT NULL,
	session_id VARCHAR(64),
	endpoint VARCHAR(32),
	route VARCHAR(32),
	label VARCHAR(32),
	confidence FLOAT,
	is_ood INTEGER,
	model_version VARCHAR(128),
	violations INTEGER,
	latency_ms FLOAT,
	created_at TIMESTAMP WITH TIME ZONE,
	PRIMARY KEY (trace_id)
);
CREATE INDEX IF NOT EXISTS ix_requests_created_at ON requests (created_at);
CREATE INDEX IF NOT EXISTS ix_requests_session_id ON requests (session_id);

-- The API connects with the database password (server side), which bypasses RLS.
-- Enabling RLS without policies blocks the public anon/authenticated keys from reading
-- conversation data through Supabase's auto-generated REST API.
alter table requests enable row level security;
alter table messages enable row level security;
alter table feedback enable row level security;
