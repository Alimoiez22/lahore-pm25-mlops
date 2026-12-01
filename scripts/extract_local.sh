#!/usr/bin/env bash
# Export Sentinel-AQ's verified tables into data/raw/.
#   scripts/extract_local.sh /path/to/sentinel-aq
# Reads the database settings from that repository's .env without printing them.
# The Sentinel-AQ database must be running (`make up` in that repository).
set -euo pipefail
SENTINEL_REPO="${1:?usage: $0 /path/to/sentinel-aq}"
cd "$(dirname "$0")/.."
set -a
# shellcheck disable=SC1091
. "$SENTINEL_REPO/.env"
set +a
export PGHOST=127.0.0.1 PGPORT="${POSTGRES_PORT:-5434}"
uv run pm25 extract --sentinel-repo "$SENTINEL_REPO"
