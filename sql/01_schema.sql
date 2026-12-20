CREATE SCHEMA IF NOT EXISTS fs;
CREATE SCHEMA IF NOT EXISTS fs_data;


CREATE TABLE IF NOT EXISTS fs.entity (
    entity_name  text PRIMARY KEY CHECK (entity_name ~ '^[a-z][a-z0-9_]{0,40}$'),
    description  text,
    created_at   timestamptz NOT NULL DEFAULT now()
);


CREATE TABLE IF NOT EXISTS fs.feature_group (
    group_id       integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    group_name     text NOT NULL UNIQUE CHECK (group_name ~ '^[a-z][a-z0-9_]{0,40}$'),
    entity_name    text NOT NULL REFERENCES fs.entity(entity_name),
    version        integer NOT NULL DEFAULT 1 CHECK (version > 0),
    ttl            interval,
    description    text,
    offline_table  text NOT NULL,
    online_table   text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
);


CREATE TABLE IF NOT EXISTS fs.feature_definition (
    feature_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    group_id     integer NOT NULL REFERENCES fs.feature_group(group_id) ON DELETE CASCADE,
    feature_name text NOT NULL CHECK (feature_name ~ '^[a-z][a-z0-9_]{0,60}$'),
    dtype        text NOT NULL,
    description  text,
    UNIQUE (group_id, feature_name)
);


CREATE TABLE IF NOT EXISTS fs.operation_log (
    op_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    group_name   text,
    operation    text NOT NULL,
    rows_affected bigint,
    duration_ms  numeric(12,3),
    created_at   timestamptz NOT NULL DEFAULT now()
);
