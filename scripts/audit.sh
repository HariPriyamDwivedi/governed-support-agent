#!/usr/bin/env bash
# Checks every locked dependency for known vulnerabilities. Needs pip-audit.
set -euo pipefail
cd "$(dirname "$0")/.."

# pip-audit looks packages up on PyPI by version. spaCy's model isn't on PyPI
# (it is locked by URL and hash), so its entry is left out.
pins=$(mktemp)
trap 'rm -f "$pins"' EXIT
awk '/^[A-Za-z0-9]/ {keep = !/ @ /} keep' requirements.lock > "$pins"

ignore=()
while read -r id; do ignore+=(--ignore-vuln "$id"); done < <(grep -E '^[A-Z]' scripts/audit-ignore.txt)
pip-audit -r "$pins" --require-hashes --disable-pip "${ignore[@]}"
