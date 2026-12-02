#!/usr/bin/env bash
# Every experiment the revision needs, in the order the paper uses them.
#
#   Seeds : 13 21 42 123 2025      (5 seeds x 3 CV repeats x 5 folds per configuration)
#   Output: $OUT/                  OOF predictions, summaries, checkpoints
#           $OUT/logs/<job>.log    one log per job (each model / ablation / step)
#           $OUT/logs/master.log   everything the orchestrator prints, with timestamps
#           $OUT/logs/status.tsv   job, status, exit code, start, end, duration
#           $OUT/results/          all final tables + RESULTS.md
#
# Resumable: a finished job leaves $OUT/.done/<job>; re-running the script skips it.
# A failed job is logged and the remaining jobs keep running; re-run to retry only the failures.
# To start from scratch: rm -rf $OUT
#
# Environment overrides (optional):
#   JOBS=3        GPU jobs run in parallel (one conformer run uses ~1 GB VRAM, ~60% of a 4090)
#   SEEDS="..."   OUT=dir   EPOCHS=N (quick test only)   META=units_meta.csv (grouped folds)
set -uo pipefail
cd "$(dirname "$0")/../src"

DATA="${DATA:?set DATA=/path/to/DataSet before running, e.g. DATA=~/data/DataSet bash scripts/run_all_experiments.sh}"
SEEDS="${SEEDS:-13 21 42 123 2025}"
OUT="${OUT:-../runs}"
JOBS="${JOBS:-3}"
EP="${EPOCHS:+--epochs $EPOCHS}"         # empty unless EPOCHS is set
LOGS="$OUT/logs"
DONE="$OUT/.done"
mkdir -p "$OUT" "$LOGS" "$DONE"

ALL_MODELS="slstm rocket ast conformer_ltsf scaleformer timesnet conformer informer scinet crossformer gnn \
tcn kmean wavenet lstm rnn gru autoformer itransformer patchtst"   # slowest first (better packing)
MAIN_MODELS="${MAIN_MODELS:-$ALL_MODELS}"

exec > >(while IFS= read -r l; do printf '[%(%F %T)T] %s\n' -1 "$l"; done | tee -a "$LOGS/master.log") 2>&1
[ -f "$LOGS/status.tsv" ] || printf 'job\tstatus\texit_code\tstart\tend\tduration_min\n' > "$LOGS/status.tsv"

echo "================ run_revision_experiments.sh ================"
echo "seeds=[$SEEDS] out=$OUT jobs=$JOBS ${EPOCHS:+epochs=$EPOCHS}"
{ echo "date: $(date)"; echo "host: $(hostname)"; echo "seeds: $SEEDS"
  python -c "import torch,sys;print('python',sys.version.split()[0],'torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null; } > "$LOGS/environment.txt"
cp "../scripts/$(basename "$0")" "$LOGS/run_all_experiments.sh.used"

FAILED=0
# run_job NAME cmd...   -> runs cmd, log in $LOGS/NAME.log, status in status.tsv, skip if already done
run_job() {
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "SKIP  $name (already done)"; return 0; fi
  local t0=$(date +%s) s0=$(date '+%F %T')
  echo "START $name"
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$? t1=$(date +%s)
  local dur=$(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.1f",(b-a)/60}')
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; st=OK; else st=FAILED; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$st" "$rc" "$s0" "$(date '+%F %T')" "$dur" >> "$LOGS/status.tsv"
  echo "$st $name  (rc=$rc, ${dur} min)  log: $LOGS/$name.log"
  [ $rc -eq 0 ] && grep -A8 "ABLATION SUMMARY" "$LOGS/$name.log" | tail -n +2
  return $rc
}
# submit NAME cmd...    -> run_job in the background, at most $JOBS at a time
submit() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done
  run_job "$@" &
  sleep 2
}
wait_all() { wait; }

# ablation wrapper: cleans its own outputs first so a retried job never appends duplicate OOF rows
abl() {  # abl <out-prefix> <ablation.py args...>
  local pre=$1; shift
  rm -f "${pre}_oof.csv" "${pre}_summary.csv" "${pre}_results.json"
  python -u ablation.py --dataset "$DATA" --seeds $SEEDS --folds-files $FOLDS $EP --out-prefix "$pre" "$@"
}
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------------------------
# 0) Folds: unit-level, class-stratified, grouped by refrigerator MODEL if you have a
#    units_meta.csv (sample,model_id,manufacturer,...). 5 repeats of 5-fold CV.
run_job 00_folds python make_folds.py --dataset "$DATA" --out-dir "$OUT/folds" --repeats 5 \
    ${META:+--meta $META --group-col model_id} || { echo "fold creation failed, aborting"; exit 1; }
FOLDS="$OUT/folds/folds_r0.csv $OUT/folds/folds_r1.csv $OUT/folds/folds_r2.csv"

# 1) Transparent baselines on the same folds (majority, flag-only, physics, LR/RF/GBM)
#    --thresholds: IEE upper bounds of A..E of YOUR labelling scheme (check them!)
for f in $FOLDS; do
  r=$(basename "$f" .csv)
  run_job 01_baselines_$r python baselines.py --dataset "$DATA" --folds-file "$f" --thresholds 50 60 70 80 90 \
      --oof-out "$OUT/oof_baselines_$r.csv" --features-out "$OUT/unit_features.csv" || FAILED=1
  run_job 01_baselines_win360_$r python baselines.py --dataset "$DATA" --folds-file "$f" --window-rows 360 \
      --thresholds 50 60 70 80 90 --oof-out "$OUT/oof_baselines_win360_$r.csv" \
      --features-out "$OUT/unit_features_win360.csv" || FAILED=1
done
# baselines.py appends nothing (it rewrites its OOF file), so no clean-up needed

# ---------------------------------------------------------------------------------------------
# GPU queue (steps 2-6), $JOBS jobs in parallel, one job per model so each has its own log/OOF.

# 3) Main benchmark: all 20 backbones, full stack, inner-split selection, 5 seeds x 3 CV repeats
for m in $MAIN_MODELS; do
  submit 03_main20_$m abl "$OUT/main20_$m" --experiment stack --stages full --models $m
done

# 2) Protocol check: how much did selecting on the reported fold inflate V6 numbers?
for m in lstm conformer; do
  submit 02_protocol_$m abl "$OUT/abl_protocol_$m" --experiment protocol --models $m
done

# 4) Training-stack ablation: one backbone per family
for m in tcn lstm conformer patchtst; do
  submit 04_stack_$m abl "$OUT/abl_stack_$m" --experiment stack --models $m
done

# 5) Channel / shortcut ablation (Energy, Power, Is Dual, volumes, physics-consistent augmentation)
for m in lstm conformer; do
  submit 05_channels_$m abl "$OUT/abl_channels_$m" --experiment channels --models $m
done

# 6) Autoformer diagnosis: original vs keep-trend (tests the "level information is discarded" hypothesis)
autoformer_diag() {
  rm -f "$OUT/oof_autoformer.csv"
  for s in $SEEDS; do
    python -u train.py --dataset "$DATA" --model autoformer --augment --mixup-alpha 0.3 --cls-loss corn $EP \
        --folds-file "$OUT/folds/folds_r0.csv" --seed $s --oof-out "$OUT/oof_autoformer.csv" --tag orig \
        --checkpoint-dir "$OUT/ckpt_af_orig_s$s" || return 1
    python -u train.py --dataset "$DATA" --model autoformer --augment --mixup-alpha 0.3 --cls-loss corn $EP \
        --autoformer-keep-trend --folds-file "$OUT/folds/folds_r0.csv" --seed $s \
        --oof-out "$OUT/oof_autoformer.csv" --tag keep_trend --checkpoint-dir "$OUT/ckpt_af_keep_s$s" || return 1
  done
}
submit 06_autoformer_diag autoformer_diag

# 6b) keep-trend Autoformer on CV repeats r1 and r2 too (r0 is in oof_autoformer.csv), so it can be
#     compared with the main benchmark on all three repeats
autoformer_keep_r12() {
  for r in 1 2; do
    rm -f "$OUT/oof_af_keep_r$r.csv"
    for s in $SEEDS; do
      python -u train.py --dataset "$DATA" --model autoformer --augment --mixup-alpha 0.3 --cls-loss corn $EP \
          --autoformer-keep-trend --folds-file "$OUT/folds/folds_r$r.csv" --seed $s \
          --oof-out "$OUT/oof_af_keep_r$r.csv" --tag keep_trend:r$r --checkpoint-dir "$OUT/ckpt_af_keep_r${r}_s$s" \
          || return 1
    done
  done
}
submit 06b_autoformer_keep_r12 autoformer_keep_r12

# 9) Physics + deep-learning hybrid (hybrid.py): the best transparent baselines (iee_linear, mean power x 24 h,
#    refitted per fold on the training units) + a network that learns the correction / uses them as features
for m in tcn lstm conformer scaleformer; do
  submit 09_hybrid_$m abl "$OUT/abl_hybrid_$m" --experiment hybrid --models $m
done

wait_all
echo "GPU queue finished"

# merge the per-model files into the combined files used by stats.py / the paper
python collect_results.py merge "$OUT" main20       $MAIN_MODELS
python collect_results.py merge "$OUT" abl_protocol lstm conformer
python collect_results.py merge "$OUT" abl_stack    tcn lstm conformer patchtst
python collect_results.py merge "$OUT" abl_channels lstm conformer
python collect_results.py merge "$OUT" abl_hybrid   tcn lstm conformer scaleformer

# ---------------------------------------------------------------------------------------------
# 7) Statistics: refrigerator-level bootstrap CIs, per-class metrics, paired tests
#    (stats.py appends per_class/confusion files, so each output folder is cleared first)
stats() { local d=$1; shift; rm -rf "$d"; python stats.py "$@" --out-prefix "$d/"; }
rm -f "$DONE"/07_*   # cheap: always recomputed from the current OOF files
run_job 07_stats_main       stats "$OUT/stats_main" "$OUT/main20_oof.csv" "$OUT/oof_baselines_folds_r0.csv" \
                                  --ref stack:full:lstm || FAILED=1
run_job 07_stats_stack      stats "$OUT/stats_stack"      "$OUT/abl_stack_oof.csv"    || FAILED=1
run_job 07_stats_channels   stats "$OUT/stats_channels"   "$OUT/abl_channels_oof.csv" || FAILED=1
run_job 07_stats_protocol   stats "$OUT/stats_protocol"   "$OUT/abl_protocol_oof.csv" || FAILED=1
run_job 07_stats_autoformer stats "$OUT/stats_autoformer" "$OUT/oof_autoformer.csv" --ref orig:autoformer || FAILED=1
python collect_results.py autoformer_oof "$OUT" && \
run_job 07_stats_autoformer_r012 stats "$OUT/stats_autoformer_r012" "$OUT/autoformer_r012_oof.csv" \
                                  --ref stack:full:autoformer || FAILED=1
python collect_results.py hybrid_oof "$OUT" && {
run_job 07_stats_hybrid        stats "$OUT/stats_hybrid" "$OUT/hybrid_compare_oof.csv" \
                                     --ref baseline_w360:iee_linear || FAILED=1
run_job 07_stats_hybrid_energy stats "$OUT/stats_hybrid_energy" "$OUT/hybrid_compare_oof.csv" \
                                     --ref baseline_w360:energy_power24 || FAILED=1; }

# ---------------------------------------------------------------------------------------------
python collect_results.py report "$OUT" "$LOGS"
echo "================ finished ================"
n_fail=$(awk -F'\t' 'NR>1{last[$1]=$2}END{n=0;for(j in last)if(last[j]=="FAILED")n++;print n}' "$LOGS/status.tsv")
if [ "$n_fail" -gt 0 ]; then
  echo "$n_fail job(s) FAILED (latest attempt):"
  awk -F'\t' 'NR>1{last[$1]=$2}END{for(j in last)if(last[j]=="FAILED")print "  "j}' "$LOGS/status.tsv"
  echo "see $LOGS/<job>.log, then re-run this script to retry only those jobs"
  exit 1
fi
echo "all jobs OK. Results: $OUT/results/RESULTS.md"
