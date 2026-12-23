#!/usr/bin/env bash
# Usage from the project root: bash resident_llm/check_local_examples.sh NEW_DIRECTORY 0
# Keep each device process behind the project's guard and stop on the first error.
set -euo pipefail
if [[ $# != 2 || ! $2 =~ ^[01]$ ]]; then
    echo "usage: bash resident_llm/check_local_examples.sh NEW_DIRECTORY {0|1}" >&2
    exit 2
fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
out=$1
pd=$2
mkdir -- "$out"
.venv/bin/python -B -m resident_llm.local_examples "$out/models" > "$out/reference.json"
.venv/bin/python -B - "$out/reference.json" <<'PY'
import json, sys
from pathlib import Path
from resident_llm.local_check import references
from resident_llm.local_spec import require
rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
require({r["family"]:r for r in rows} == references(), "regenerated vectors differ from local_reference.json")
PY
for dir in "$out"/models/*/; do
    family=$(basename "$dir")
    result="$out/$family-pd$pd.json"
    ./run --timeout 120 -- python -B -m resident_llm.local --model "$dir" --devices "$pd" \
        --chunk 6 --tokens 8 --json '한국어 17 217 108 55 40 64 78 9 21 36 20' > "$result"
    .venv/bin/python -B -m resident_llm.local_check "$result"
done
.venv/bin/python -B -m resident_llm.local_check --require-pd "$pd" "$out"/*-pd"$pd".json
