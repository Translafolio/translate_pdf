#!/usr/bin/env bash
# Boots PostgreSQL from docker-compose.yml, so the real mounts and script order run,
# then runs database/setup_server.sql on a second empty server and fails when the two
# databases differ. Every password is a throwaway made for this run.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

work="$(mktemp -d)"
project="db-check-$$"

export POSTGRES_USER=postgres
export POSTGRES_ROOT_PASSWORD="ci-${RANDOM}${RANDOM}"
export APP_USER=translator # the role name setup_server.sql creates
export APP_PASSWORD="ci-${RANDOM}${RANDOM}"

# pg_isready over TCP: the image's temporary init server only listens on the Unix
# socket, so this passes only after every init script has run. No restart, or a
# failed script would be skipped by a second start on the half-made database.
cat > "$work/compose.yml" <<'YAML'
services:
  postgres:
    container_name: !reset null
    restart: "no"
    ports: !reset []
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -h 127.0.0.1 -U $${POSTGRES_USER}"]
      interval: 2s
      retries: 60
YAML

# The second server gets no init scripts.
cat > "$work/manual.yml" <<'YAML'
services:
  postgres:
    volumes: !override
      - ${POSTGRES_DATA_DIR}:/var/lib/postgresql
YAML

from_compose() {
  POSTGRES_DB=translate_pdf POSTGRES_DATA_DIR="$work/compose-data" \
    docker compose -p "$project" -f docker-compose.yml -f "$work/compose.yml" "$@"
}

from_manual() {
  POSTGRES_DB=postgres POSTGRES_DATA_DIR="$work/manual-data" \
    docker compose -p "${project}-manual" \
    -f docker-compose.yml -f "$work/compose.yml" -f "$work/manual.yml" "$@"
}

cleanup() {
  local server
  for server in from_compose from_manual; do
    # The data belongs to the container's postgres user, so a container removes it.
    "$server" run --rm --no-deps --entrypoint sh postgres \
      -c 'find /var/lib/postgresql -mindepth 1 -delete' >/dev/null 2>&1 || true
    "$server" down --volumes >/dev/null 2>&1 || true
  done
  rm -rf "$work" || true
}
trap cleanup EXIT

# An init script error stops the container, so the wait fails and shows its log.
start() {
  if ! "$1" up --detach --wait --wait-timeout 180; then
    "$1" logs --no-color postgres
    exit 1
  fi
}

# run_sql SERVER DATABASE: runs stdin as the administrator and stops on an error.
run_sql() {
  "$1" exec -T postgres psql --quiet -v ON_ERROR_STOP=1 -U postgres -d "$2"
}

# Schema with grants, seed rows, then what a single database dump leaves out.
describe() {
  "$1" exec -T postgres pg_dump -U postgres -d translate_pdf --schema-only
  "$1" exec -T postgres pg_dump -U postgres -d translate_pdf --data-only --inserts
  run_sql "$1" translate_pdf <<'SQL'
\pset format unaligned
SELECT rolsuper, rolinherit, rolcreaterole, rolcreatedb, rolcanlogin,
       rolreplication, rolbypassrls,
       has_database_privilege(rolname, current_database(), 'CONNECT') AS can_connect,
       has_database_privilege(rolname, current_database(), 'CREATE') AS can_create,
       has_database_privilege(rolname, current_database(), 'TEMPORARY') AS can_temp
FROM pg_roles
WHERE rolname = 'translator';
SELECT pg_encoding_to_char(encoding), datcollate, datctype
FROM pg_database
WHERE datname = current_database();
SQL
}

# pg_dump 18 writes a random token on its \restrict lines.
dump() {
  describe "$1" | sed '/^\\\(un\)\{0,1\}restrict /d'
}

echo "Starting PostgreSQL from docker-compose.yml"
start from_compose
# Read before the use below, which advances the ID sequences even when rolled back.
dump from_compose > "$work/compose.sql"

# The service name resolves to the container's network address, where the image
# asks for the password; it trusts connections from 127.0.0.1.
echo "Using the database as ${APP_USER}"
from_compose exec -T -e PGPASSWORD="$APP_PASSWORD" postgres \
  psql --quiet -v ON_ERROR_STOP=1 -h postgres -U "$APP_USER" -d translate_pdf <<'SQL'
BEGIN;
INSERT INTO series (title) VALUES ('check');
INSERT INTO documents (file_name, file_sha256, total_pages)
VALUES ('check.pdf', sha256('check'), 1);
INSERT INTO document_pages (document_id, page_number, extraction_config_sha256)
SELECT id, 1, sha256('check') FROM documents;
INSERT INTO translations (page_id, language_id, source_language, source_sha256,
                          provider_sha256, llm_model, prompt_version)
SELECT document_pages.id, languages.id, 'eng', sha256('check'), sha256('check'), 'm', '1'
FROM document_pages, languages
WHERE languages.language_tag = 'spa';
INSERT INTO processing_runs (document_id) SELECT id FROM documents;
INSERT INTO end2end_suites (code_version, working_tree_dirty, settings)
VALUES ('check', FALSE, '{}');
UPDATE documents SET file_name = 'renamed.pdf';
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM translations) THEN
        RAISE EXCEPTION 'The seed data has no spa language';
    END IF;
END
$$;
ROLLBACK;
SQL

echo "Running database/setup_server.sql on a second server"
start from_manual
# PHASE 1 creates the role and database; the rest needs a connection to the latter.
sed -n '/^-- PHASE 1:/,/^-- PHASE 2:/p' database/setup_server.sql | run_sql from_manual postgres
sed -n '/^-- PHASE 2:/,$p' database/setup_server.sql | run_sql from_manual translate_pdf

echo "Comparing the two databases"
dump from_manual > "$work/manual.sql"
if ! diff -u --label docker-compose "$work/compose.sql" --label setup_server.sql "$work/manual.sql"; then
  echo "::error::database/setup_server.sql differs from the scripts docker-compose.yml runs."
  exit 1
fi
echo "Both databases match."
