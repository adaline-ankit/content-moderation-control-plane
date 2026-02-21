-- Local schema for Postgres + pgvector

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS policies (
  id TEXT PRIMARY KEY,
  payload JSONB NOT NULL,
  payload_hash TEXT NOT NULL,
  category TEXT,
  severity TEXT,
  locales TEXT[] NOT NULL DEFAULT '{}',
  policy_references TEXT[] NOT NULL DEFAULT '{}',
  banned_terms TEXT[] NOT NULL DEFAULT '{}',
  embedding_model TEXT NOT NULL,
  embedding vector(1536) NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY,
  payload JSONB NOT NULL,
  payload_hash TEXT NOT NULL,
  content TEXT NOT NULL,
  normalized_content TEXT NOT NULL,
  locale TEXT,
  decision TEXT NOT NULL,
  category TEXT NOT NULL,
  policy_references TEXT[] NOT NULL DEFAULT '{}',
  source TEXT NOT NULL DEFAULT 'seed',
  reviewed_at TIMESTAMPTZ,
  review_reason TEXT,
  embedding_model TEXT NOT NULL,
  embedding vector(1536) NOT NULL,
  normalized_embedding vector(1536) NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS cases_normalized_content_idx ON cases (normalized_content);
