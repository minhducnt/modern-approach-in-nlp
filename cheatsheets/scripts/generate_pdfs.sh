#!/usr/bin/env bash
# Generate PDF for every Markdown cheatsheet in cheatsheets/.
#
# Pipeline per file:
#   1. (if Mermaid blocks present) preprocess_mermaid.py renders them to PNG
#   2. pandoc converts Markdown → HTML5 with MathML (handles all $...$ equations)
#   3. Chrome headless prints the HTML → PDF
#
# Why this stack:
#   - MathML: Chrome renders math natively; no CDN, no async delay.
#   - Chrome: handles all Unicode (arrows, subscripts, Vietnamese) via system fonts.
#   - mmdc: renders Mermaid flowcharts to PNG before HTML conversion.
#
# Output: cheatsheets/pdf/<name>.pdf
#
# Usage (from repo root or cheatsheets/):
#   bash cheatsheets/scripts/generate_pdfs.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CHEATSHEETS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$CHEATSHEETS_DIR/pdf"
TEMP_ROOT="$(mktemp -d)"
PREPROCESS="$SCRIPT_DIR/preprocess_mermaid.py"
CSS="$SCRIPT_DIR/print.css"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

cleanup() { rm -rf "$TEMP_ROOT"; }
trap cleanup EXIT

mkdir -p "$OUTPUT_DIR"

# Ensure mmdc is accessible
if ! command -v mmdc &>/dev/null; then
    echo "mmdc not found — installing @mermaid-js/mermaid-cli ..."
    npm install -g @mermaid-js/mermaid-cli
fi

# Ensure Chrome is available
if [ ! -x "$CHROME" ]; then
    echo "ERROR: Google Chrome not found at: $CHROME" >&2
    exit 1
fi

convert_file() {
    local md_file="$1"
    local basename
    basename="$(basename "$md_file" .md)"
    local output_pdf="$OUTPUT_DIR/$basename.pdf"
    local file_temp="$TEMP_ROOT/$basename"
    mkdir -p "$file_temp"

    local input_md="$md_file"

    # Step 1: Pre-process Mermaid blocks → PNG images
    if grep -q '```mermaid' "$md_file"; then
        local processed_md="$file_temp/$basename.md"
        python3 "$PREPROCESS" "$md_file" "$processed_md" "$file_temp"
        input_md="$processed_md"
    fi

    # Step 2: Markdown → HTML5 with MathML (equations rendered natively by Chrome)
    local html_file="$file_temp/$basename.html"
    pandoc "$input_md" \
        --to html5 \
        --standalone \
        --mathml \
        --css="$CSS" \
        --resource-path="$file_temp:$CHEATSHEETS_DIR" \
        -o "$html_file"

    # Step 3: Chrome headless → PDF
    "$CHROME" \
        --headless \
        --disable-gpu \
        --no-pdf-header-footer \
        --print-to-pdf="$output_pdf" \
        "file://$html_file" 2>/dev/null

    echo "  ✓  $basename.pdf"
}

echo "=== Generating PDFs into $OUTPUT_DIR ==="
echo ""

FAILED=0
for md_file in "$CHEATSHEETS_DIR"/*.md; do
    name="$(basename "$md_file")"
    printf "%-54s" "$name"
    if convert_file "$md_file"; then
        :
    else
        echo "  ✗  FAILED"
        FAILED=$((FAILED + 1))
    fi
done

echo ""
if [ "$FAILED" -eq 0 ]; then
    total="$(ls "$OUTPUT_DIR"/*.pdf | wc -l | tr -d ' ')"
    echo "=== All $total PDFs generated successfully ==="
else
    echo "=== Done — $FAILED file(s) failed ==="
    exit 1
fi
