#!/bin/bash
# Run OpenFace FeatureExtraction on all PhysDrive IR.mp4 videos
# Parallelized with xargs -P for ~8x speedup

OPENFACE="/home2/umang.tiwari/tools/OpenFace/build/bin/FeatureExtraction"
DATA_ROOT="/scratch/umang.tiwari/datasets/PhysDrive(Publication)"
OUT_ROOT="/scratch/umang.tiwari/datasets/PhysDrive_openface"
NPROCS=8  # number of parallel OpenFace processes

mkdir -p "$OUT_ROOT"

# Find all IR.mp4 files
TOTAL=$(find "$DATA_ROOT" -type f -name "IR.mp4" | wc -l)
echo "Found $TOTAL IR.mp4 videos"
echo "Output directory: $OUT_ROOT"
echo "Parallel workers: $NPROCS"

process_video() {
    vid="$1"
    DATA_ROOT="$2"
    OUT_ROOT="$3"
    OPENFACE="$4"

    rel=${vid#"$DATA_ROOT/"}
    subject=$(echo "$rel" | cut -d'/' -f1)
    session=$(echo "$rel" | cut -d'/' -f2)

    outdir="$OUT_ROOT/${subject}_${session}"
    csv_file="$outdir/IR.csv"

    if [ -f "$csv_file" ]; then
        echo "SKIP ${subject}_${session}"
        return
    fi

    mkdir -p "$outdir"
    echo "START ${subject}_${session}"

    $OPENFACE -f "$vid" -out_dir "$outdir" -2Dfp -nomask -quiet 2>/dev/null

    if [ $? -eq 0 ]; then
        echo "DONE ${subject}_${session}"
    else
        echo "ERROR ${subject}_${session}"
    fi
}

export -f process_video

find "$DATA_ROOT" -type f -name "IR.mp4" | sort | \
    xargs -P "$NPROCS" -I {} bash -c 'process_video "$@"' _ {} "$DATA_ROOT" "$OUT_ROOT" "$OPENFACE"

echo "OpenFace extraction complete."
