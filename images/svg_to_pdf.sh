#!/bin/bash

# Script to convert all SVG files in a directory to PDF format using Inkscape
# Usage: ./svg_to_pdf.sh [input_directory] [output_directory]

# Set default directories
INPUT_DIR="${1:-.}"  # Current directory if not specified
OUTPUT_DIR="${2:-pdf_output}"  # Create pdf_output folder if not specified
DPI=400

# Check if input directory exists
if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: Input directory '$INPUT_DIR' does not exist."
    exit 1
fi

# Check if Inkscape is available
if ! command -v inkscape >/dev/null 2>&1; then
    echo "Error: Inkscape is not installed or not in PATH."
    exit 1
fi

# Create output directory if it doesn't exist
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Creating output directory: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

# Count SVG files
svg_count=$(find "$INPUT_DIR" -maxdepth 1 -name "*.svg" -type f | wc -l)

if [ "$svg_count" -eq 0 ]; then
    echo "No SVG files found in '$INPUT_DIR'"
    exit 0
fi

echo "Found $svg_count SVG file(s) in '$INPUT_DIR'"
echo "Converting to PDF format (DPI: $DPI)..."

# Convert each SVG file to PDF
converted=0
failed=0

for svg_file in "$INPUT_DIR"/*.svg; do
    # Check if file exists (in case glob doesn't match anything)
    if [ ! -f "$svg_file" ]; then
        continue
    fi

    # Get filename without path and extension
    filename=$(basename "$svg_file" .svg)

    # Set output file path
    pdf_file="$OUTPUT_DIR/${filename}.pdf"

    echo "Converting: $(basename "$svg_file") -> ${filename}.pdf"

    # Convert using Inkscape
    if inkscape "$svg_file" --export-type=pdf --export-filename="$pdf_file" --export-dpi="$DPI" 2>/dev/null; then
        ((converted++))
    else
        echo "  Error: Failed to convert $(basename "$svg_file")"
        ((failed++))
    fi
done

# Summary
echo ""
echo "Conversion complete!"
echo "Successfully converted: $converted files"
if [ "$failed" -gt 0 ]; then
    echo "Failed conversions: $failed files"
fi
echo "Output directory: $OUTPUT_DIR"
