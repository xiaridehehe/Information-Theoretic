#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash run_stage_experiments.sh {imagenet|scratch} {full|no-anchor|no-rank|all} [seed]" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
initialization=$1
variant=$2
seed=${3:-42}
data_root=${MRNET_DATA_ROOT:-/root/autodl-tmp/MRNet}
output_root=${EXPERIMENT_ROOT:-runs/controlled}
python_bin=${PYTHON_BIN:-python}
batch_size=${STAGE1_BATCH_SIZE:-4}
image_size=${STAGE1_SIZE:-256}
stage1_epochs=${STAGE1_EPOCHS:-100}
stage2_epochs=${STAGE2_EPOCHS:-100}

case "$initialization" in
    imagenet) initialization_flags=() ;;
    scratch) initialization_flags=(--no-pretrained) ;;
    *) echo "Initialization must be imagenet or scratch" >&2; exit 2 ;;
esac
case "$variant" in
    all) variants=(full no-anchor no-rank) ;;
    full|no-anchor|no-rank) variants=("$variant") ;;
    *) echo "Variant must be full, no-anchor, no-rank or all" >&2; exit 2 ;;
esac
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a nonnegative integer" >&2
    exit 2
fi

base="$output_root/seed_$seed/$initialization"
stage1="$base/stage1"
metadata_flags=()
if [[ -n "${MRNET_METADATA:-}" ]]; then
    metadata_flags=(--metadata "$MRNET_METADATA")
fi

stage1_settings=$(printf '%s\n' "$data_root" "${MRNET_METADATA:-}" "$batch_size" "$image_size" "$stage1_epochs")
if [[ -f "$stage1/completed.settings" && -f "$stage1/best.pt" ]]; then
    if [[ $(cat "$stage1/completed.settings") != "$stage1_settings" ]]; then
        echo "Stage 1 settings differ from the saved run. Choose a fresh EXPERIMENT_ROOT." >&2
        exit 1
    fi
else
    if [[ -e "$stage1/metrics.csv" || -e "$stage1/best.pt" ]]; then
        echo "Stage 1 output exists without a verified completed run. Choose a fresh EXPERIMENT_ROOT." >&2
        exit 1
    fi
    "$python_bin" train_stage1.py --data-root "$data_root" "${metadata_flags[@]}" \
        --output "$stage1" --seed "$seed" --batch-size "$batch_size" --size "$image_size" \
        --epochs "$stage1_epochs" "${initialization_flags[@]}"
    if [[ ! -f "$stage1/best.pt" ]]; then
        echo "Stage 1 finished without a best.pt. Check validation AUC." >&2
        exit 1
    fi
    printf '%s\n' "$stage1_settings" > "$stage1/completed.settings"
fi

config=$(mktemp)
trap 'rm -f -- "$config"' EXIT
for experiment in "${variants[@]}"; do
    output="$base/stage2_$experiment"
    if [[ -e "$output/metrics.csv" ]]; then
        echo "Output already has metrics: $output" >&2
        exit 1
    fi
    printf 'seed: %d\nepochs: %d\n' "$((10#$seed))" "$stage2_epochs" > "$config"
    case "$experiment" in
        no-anchor) printf 'lambda_anchor: 0\n' >> "$config" ;;
        no-rank) printf 'lambda_rank: 0\n' >> "$config" ;;
    esac
    "$python_bin" train_stage2.py --data-root "$data_root" "${metadata_flags[@]}" \
        --stage1-checkpoint "$stage1/best.pt" --config "$config" --output "$output"
done
