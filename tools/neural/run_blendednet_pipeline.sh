#!/usr/bin/env bash
# Unattended .58 GPU 0 pipeline:
#   1. Waits for BlendedNet full ZIP download + extraction (and 1,100-mesh export);
#   2. Precomputes all 9,700 DPanel compressible filament free-wake baselines on GPU 0;
#   3. Runs Phase 2 controlled Arm A (no_token) vs Arm B (hybrid_k3) + Virtual Sensor ablation;
#   4. Runs Phase 3 fast No-Token Transolver panel surrogate F_hat_p + Dual-Mode swap verification.
set -euo pipefail

REPO="/mnt/sda/zyx/Dpanel"
DATA="${REPO}/data/blendednet"
EXT="${DATA}/extracted"
PRE="${DATA}/precomputed_v2"
OUT_RANS="${REPO}/models/rans_head/blendednet_full"
OUT_SURR="${REPO}/models/panel_surrogate/blendednet_full"
PY="/home/ps/miniconda3/bin/python"
export PYTHONPATH="${REPO}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

mkdir -p "${OUT_RANS}" "${OUT_SURR}"

echo "[pipeline] Waiting for BlendedNet download & extraction to complete..."
while pgrep -f "tools.neural.fetch_blendednet" > /dev/null 2>&1; do
    sleep 60
done

if [ ! -f "${EXT}/train/case_data.dat" ] || [ ! -f "${EXT}/test/case_data.dat" ]; then
    echo "[pipeline] ERROR: ${EXT} missing after fetch_blendednet exited!"
    exit 1
fi

echo "[pipeline] Waiting for 1,100-mesh OpenVSP export if still running..."
while pgrep -f "export-meshes-only" > /dev/null 2>&1; do
    sleep 15
done

echo "[pipeline] Step 1: Precomputing fingerprinted DPanel free-wake baselines + valid-only VJP on GPU ${CUDA_VISIBLE_DEVICES}..."
${PY} -u -m tools.neural.precompute_blendednet \
    --data-root "${EXT}" \
    --out "${PRE}" \
    --splits train test \
    --device cuda \
    --wake-mode free_filament \
    --iterations 20 \
    --max-nfev 320 \
    --core-radius 0.08 \
    --out-cluster 0.25 \
    --compute-vjp \
    --vsp-workers 16

echo "[pipeline] Step 2a: Phase 2 Arm A (pure No-Token Transolver, strict L1 converged only, no test access)..."
${PY} -u -m tools.neural.train_correction \
    --precomputed "${PRE}" \
    --out "${OUT_RANS}/arm_a_no_token" \
    --no-test \
    --backbone no_token \
    --width 64 --heads 4 --layers 2 \
    --epochs 80 --batch 32 --lr 1.5e-3 --device cuda

echo "[pipeline] Step 2b: Phase 2 Arm B (Hybrid No-Token Transolver + K=3 crease-aware edge, no test access)..."
${PY} -u -m tools.neural.train_correction \
    --precomputed "${PRE}" \
    --out "${OUT_RANS}/arm_b_hybrid_k3" \
    --no-test \
    --backbone hybrid_k3 \
    --width 64 --edge-width 24 --heads 4 --layers 2 \
    --epochs 80 --batch 32 --lr 1.5e-3 --device cuda

echo "[pipeline] Step 2c: Selecting best Phase 2 head on validation score..."
BEST_HEAD=$(${PY} -c "import json; a=json.load(open('${OUT_RANS}/arm_a_no_token/metrics.json'))['best_score']; b=json.load(open('${OUT_RANS}/arm_b_hybrid_k3/metrics.json'))['best_score']; print('arm_a_no_token' if a < b else 'arm_b_hybrid_k3')")
echo "[pipeline] Selected validation winner: ${BEST_HEAD}"

echo "[pipeline] Step 2d: Phase 2 Virtual Sensor heterogeneous ablation (30% integral-only + 20% taps-only, no test access)..."
${PY} -u -m tools.neural.train_correction \
    --precomputed "${PRE}" \
    --out "${OUT_RANS}/hetero_sensors" \
    --no-test \
    --backbone hybrid_k3 \
    --width 64 --edge-width 24 --heads 4 --layers 2 \
    --integral-only-frac 0.30 --taps-only-frac 0.20 \
    --epochs 80 --batch 32 --lr 1.5e-3 --device cuda

echo "[pipeline] Step 3: Phase 3 Panel Surrogate F_hat_p (K=3 + Sobolev VJP + Swap Consistency, no test access)..."
${PY} -u -m tools.neural.train_surrogate \
    --precomputed "${PRE}" \
    --out "${OUT_SURR}" \
    --no-test \
    --width 92 --heads 4 --layers 2 \
    --use-k3 --edge-width 24 --vjp-weight 0.5 --swap-weight 1.0 \
    --epochs 100 --batch 32 --lr 1.5e-3 --device cuda \
    --correction-ckpt "${OUT_RANS}/${BEST_HEAD}/best.pt"

${PY} -u -m tools.neural.plot_training --exp-dir "${OUT_RANS}" --kind rans_head
${PY} -u -m tools.neural.plot_training --exp-dir "${OUT_SURR}" --kind panel_surrogate

echo "[pipeline] ALL PHASES COMPLETE!"
