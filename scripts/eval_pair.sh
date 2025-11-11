#!/bin/sh
set -e

usage() {
  printf "Usage: %s --base-gguf <path> --student-gguf <path>\n" "$0"
  exit 1
}

BASE_GGUF=""
STUDENT_GGUF=""

while [ $# -gt 0 ]; do
  case "$1" in
    --base-gguf)
      BASE_GGUF="$2"
      shift 2
      ;;
    --student-gguf)
      STUDENT_GGUF="$2"
      shift 2
      ;;
    *)
      usage
      ;;
  esac
done

if [ -z "$BASE_GGUF" ] || [ -z "$STUDENT_GGUF" ]; then
  usage
fi

if [ ! -f "$BASE_GGUF" ]; then
  printf "Error: base GGUF not found at %s\n" "$BASE_GGUF" >&2
  exit 1
fi

if [ ! -f "$STUDENT_GGUF" ]; then
  printf "Error: student GGUF not found at %s\n" "$STUDENT_GGUF" >&2
  exit 1
fi

DATASETS_YAML="datasets.yaml"
DATASETS_BACKUP="datasets.yaml.backup.$$"

cp "$DATASETS_YAML" "$DATASETS_BACKUP"

cleanup() {
  if [ -f "$DATASETS_BACKUP" ]; then
    mv "$DATASETS_BACKUP" "$DATASETS_YAML"
  fi
}
trap cleanup EXIT INT TERM

set_model_path() {
  MODEL_PATH="$1"
  sed "s|^  model_path:.*|  model_path: $MODEL_PATH|" "$DATASETS_BACKUP" > "$DATASETS_YAML"
}

find_latest_report_dir() {
  PREFIX="$1"
  find reports/eval -type d -name "${PREFIX}*" 2>/dev/null | sort -r | head -n 1
}

printf "Running baseline evaluation with %s\n" "$BASE_GGUF"
set_model_path "$BASE_GGUF"
poetry run abx eval run --eval-file data/eval.jsonl --pdf --timeout-seconds 36000

BASELINE_DIR=$(find_latest_report_dir "")
if [ -z "$BASELINE_DIR" ]; then
  printf "Error: could not find baseline report directory\n" >&2
  exit 1
fi
BASELINE_PDF="${BASELINE_DIR}/report.pdf"

printf "Running student evaluation with %s\n" "$STUDENT_GGUF"
set_model_path "$STUDENT_GGUF"
poetry run abx eval run --eval-file data/eval.jsonl --pdf --timeout-seconds 36000

STUDENT_DIR=$(find_latest_report_dir "")
if [ -z "$STUDENT_DIR" ] || [ "$STUDENT_DIR" = "$BASELINE_DIR" ]; then
  printf "Error: could not find student report directory\n" >&2
  exit 1
fi
STUDENT_PDF="${STUDENT_DIR}/report.pdf"

printf "Running comparison: baseline vs student\n"
poetry run abx eval compare --a "$BASELINE_DIR" --b "$STUDENT_DIR" --pdf

COMPARE_DIR=$(find reports/eval_compare -type d -name "20*" 2>/dev/null | sort -r | head -n 1)
if [ -z "$COMPARE_DIR" ]; then
  printf "Error: could not find comparison report directory\n" >&2
  exit 1
fi
COMPARE_PDF="${COMPARE_DIR}/report_compare.pdf"

printf "\nEvaluation complete!\n"
printf "Baseline PDF:    %s\n" "$BASELINE_PDF"
printf "Student PDF:     %s\n" "$STUDENT_PDF"
printf "Comparison PDF:  %s\n" "$COMPARE_PDF"

rm "$DATASETS_BACKUP"
trap - EXIT

exit 0
