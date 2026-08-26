#!/usr/bin/env bash
# Provision Postgres 16 + pgvector inside WSL, as a Docker-free local alternative.
#
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/.../scripts/setup_postgres_wsl.sh
#
# docker-compose.yml remains the documented path for evaluators. This script
# exists because a local machine may not have a working Docker daemon, and the
# database is not the interesting part of the assignment to be blocked on.
#
# Idempotent: safe to re-run.

set -euo pipefail

DB_USER="${DB_USER:-lenny}"
DB_PASS="${DB_PASS:-lenny}"
DB_NAME="${DB_NAME:-lenny}"

echo "==> Installing PostgreSQL and pgvector"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Ubuntu 24.04 ships pgvector as postgresql-16-pgvector.
apt-get install -y -qq postgresql postgresql-contrib postgresql-16-pgvector >/dev/null

PG_VER="$(ls /etc/postgresql | sort -V | tail -1)"
PG_CONF="/etc/postgresql/${PG_VER}/main/postgresql.conf"
PG_HBA="/etc/postgresql/${PG_VER}/main/pg_hba.conf"
echo "==> Found PostgreSQL ${PG_VER}"

echo "==> Configuring listeners"
# WSL2 forwards Windows localhost to services bound inside the VM.
sed -i "s/^#\?listen_addresses.*/listen_addresses = '*'/" "$PG_CONF"

# Allow password auth from the WSL bridge so the Windows-side app can connect.
if ! grep -q "lenny-growth-assistant" "$PG_HBA"; then
  cat >> "$PG_HBA" <<'EOF'

# lenny-growth-assistant (local development)
host    all             all             127.0.0.1/32            md5
host    all             all             ::1/128                 md5
host    all             all             10.0.0.0/8              md5
host    all             all             172.16.0.0/12           md5
host    all             all             192.168.0.0/16          md5
EOF
fi

echo "==> Starting PostgreSQL"
pg_ctlcluster "$PG_VER" main start 2>/dev/null || service postgresql restart
sleep 3

echo "==> Creating role and database"
run_sql() { su - postgres -c "psql -tAc \"$1\""; }

if [ "$(run_sql "SELECT 1 FROM pg_roles WHERE rolname='${DB_USER}'")" != "1" ]; then
  su - postgres -c "psql -c \"CREATE ROLE ${DB_USER} LOGIN PASSWORD '${DB_PASS}' SUPERUSER\"" >/dev/null
  echo "    role ${DB_USER} created"
else
  su - postgres -c "psql -c \"ALTER ROLE ${DB_USER} LOGIN PASSWORD '${DB_PASS}' SUPERUSER\"" >/dev/null
  echo "    role ${DB_USER} updated"
fi

if [ "$(run_sql "SELECT 1 FROM pg_database WHERE datname='${DB_NAME}'")" != "1" ]; then
  su - postgres -c "createdb -O ${DB_USER} ${DB_NAME}"
  echo "    database ${DB_NAME} created"
else
  echo "    database ${DB_NAME} already present"
fi

echo "==> Enabling extensions"
su - postgres -c "psql -d ${DB_NAME} -c 'CREATE EXTENSION IF NOT EXISTS vector'" >/dev/null
su - postgres -c "psql -d ${DB_NAME} -c 'CREATE EXTENSION IF NOT EXISTS pg_trgm'" >/dev/null

VEC_VER="$(su - postgres -c "psql -d ${DB_NAME} -tAc \"SELECT extversion FROM pg_extension WHERE extname='vector'\"")"
echo "==> Ready. pgvector ${VEC_VER} on PostgreSQL ${PG_VER}"
echo "    DATABASE_URL=postgresql://${DB_USER}:${DB_PASS}@localhost:5432/${DB_NAME}"
