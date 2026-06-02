#!/usr/bin/env bash
# Merge cheatsheet PDFs into a single file (requires: qpdf — brew install qpdf)
#
# Usage:
#   bash cheatsheets/scripts/merge_pdfs.sh
#   bash cheatsheets/scripts/merge_pdfs.sh /path/to/custom-output.pdf
#
# Default output: cheatsheets/pdf/all-cheatsheets.pdf

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PDF_DIR="$(cd "$SCRIPT_DIR/../pdf" && pwd)"
OUTPUT="${1:-$PDF_DIR/all-cheatsheets.pdf}"

# Order: base handouts → generated exercise sheets → lectures (theory then exercises)
FILES=(
  base-exercise-autoencoder.pdf
  base-exercise-bert.pdf
  base-exercise-cnn.pdf
  base-exercise-cross-entropy.pdf
  base-exercise-language-model.pdf
  base-exercise-rnn-sentiment.pdf
  base-exercise-seq2seq-part2-wo-attention.pdf
  base-exercise-seq2seq-part2.pdf
  base-exercise-seq2seq.pdf
  base-exercise-softmax.pdf
  base-exercise-tf.idf.pdf
  base-exercise-word-context.pdf
  exercise-autoencoder.pdf
  exercise-bert.pdf
  exercise-cnn.pdf
  exercise-cross-entropy.pdf
  exercise-language-model.pdf
  exercise-neural-advanced-solutions.pdf
  exercise-rnn-sentiment.pdf
  exercise-seq2seq.pdf
  exercise-softmax.pdf
  exercise-word-context.pdf
  lecture-01-theory.pdf
  lecture-01-exercises.pdf
  lecture-02-theory.pdf
  lecture-02-exercises.pdf
  lecture-03-theory.pdf
  lecture-03-exercises.pdf
  lecture-04-theory.pdf
  lecture-04-exercises.pdf
  lecture-05-theory.pdf
  lecture-05-exercises.pdf
  lecture-06-theory.pdf
  lecture-06-exercises.pdf
)

if ! command -v qpdf &>/dev/null; then
    echo "ERROR: qpdf not found. Install with: brew install qpdf" >&2
    exit 1
fi

INPUTS=()
MISSING=0
for name in "${FILES[@]}"; do
    path="$PDF_DIR/$name"
    if [ ! -f "$path" ]; then
        echo "WARNING: missing $name" >&2
        MISSING=$((MISSING + 1))
        continue
    fi
    INPUTS+=("$path")
done

if [ "${#INPUTS[@]}" -eq 0 ]; then
    echo "ERROR: no PDF files found in $PDF_DIR" >&2
    exit 1
fi

echo "Merging ${#INPUTS[@]} PDFs → $OUTPUT"
qpdf --empty --pages "${INPUTS[@]}" -- "$OUTPUT"
echo "Done: $OUTPUT ($(du -h "$OUTPUT" | cut -f1))"
[ "$MISSING" -gt 0 ] && echo "Skipped $MISSING missing file(s)." >&2
