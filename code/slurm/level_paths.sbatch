#!/bin/bash
#SBATCH --job-name=level_paths
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
# Constant-loss paths (results/level_paths.tex) on one GPU. Several jobs share the work through lock files, and a job
# can be requeued or resubmitted (outputs that exist are skipped):
#   - TRAIN=1 (for the default LP_SUITE, reruns of ts10m_main, on L40S only like ts10m_main: --gres=gpu:l40s:1;
#     another LP_SUITE trains on any GPU): the ts10m_level_paths reruns (configs written by
#     launch.py --dry-run), all four at once; then the losses of their checkpoints, the levels (select.json) and the
#     deletion of the unselected checkpoints;
#   - meanwhile WORKERS processes (default by GPU memory) of `level_paths work`, which take the profiles, bands and
#     walks in priority order (tiers <= MAXTIER, default 4; see task_list). The late level needs no reruns.
#   - GROUP=1: one job per job name runs at a time (submit the same name with several GPU types): the first to start
#     holds the others and releases them when it ends or is requeued (of two that start together, the lower id stays);
#   - KINDS="walk": the workers take only these kinds of tasks (profile, band, band01, walk); MINTIER: the lowest tier;
#   - RUNS (TRAIN=1): the reruns to train and select checkpoints of (default orders 0 and 1); with other runs, LOSSES
#     names the file of their losses, and select.json (moved away first) is rebuilt from all losses_rerun*.json;
#   - LP_SUITE, LP_DIR: another rerun suite and analysis directory (default ts10m_level_paths, analysis/level_paths), e.g.
#     the init seeds (scripts/init_seeds_submit.sh); LEVELS: the AdamW d0 steps of the levels; MAIN_LEVEL: a step whose
#     level goes to select_main.json (main/ outputs) from the reruns themselves; BAND_N: only bands of these N;
#   - YIELD=1: the workers take no new task while another job of the user, not a level-paths one, waits for this
#     partition (for deferred work on shared slots, with --nice). YIELD=limit: only while that job waits for a per-user limit
#     (it would start if this job ended).
# Any failure ends the job, and every wait checks every 1-2 minutes that what it waits for is alive.
# From the code directory (or with --chdir): sbatch --exclude node4207,node2809,node2810 -o <log> slurm/level_paths.sbatch
source "${OPTSPLIT_CODE:-$PWD}/slurm/env.sh" || exit 1
command -v python > /dev/null || { echo "no python: slurm/env.sh not found from $PWD"; exit 1; }
cd "$OPTSPLIT_CODE"
export LP_SUITE=${LP_SUITE:-ts10m_level_paths}
R=$OPTSPLIT_ROOT/runs/$LP_SUITE
A=${LP_DIR:-$OPTSPLIT_ROOT/analysis/level_paths}
mkdir -p $A/logs
# the AdamW d0 checkpoints whose loss defines each level (tiers: optsplit.analysis.level_paths.TIERS)
LEVELS=${LEVELS:-397 5000 1440 3300 7500 272 680 10000}
GPU=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
MEM=${GPU##*, }
if [ "$MEM" -ge 90000 ]; then W=4; elif [ "$MEM" -ge 70000 ]; then W=3; else W=2; fi  # up to 40 points each
WORKERS=${WORKERS:-$W}
MAXTIER=${MAXTIER:-4}
MINTIER=${MINTIER:-1}
RUNS=${RUNS:-adamw_d0 adamw_d1 muon_d0 muon_d1}
LOSSES=${LOSSES:-$A/losses_rerun.json}
TRAIN=${TRAIN:-0}
if [ "$TRAIN" = 1 ] && [ "$LP_SUITE" = ts10m_level_paths ] && [[ "$GPU" != *L40S* ]]; then
    echo "the reruns of ts10m_main train only on L40S"; TRAIN=0
fi
LP="python -m optsplit.analysis.level_paths --chunk 64"
echo "GPU $GPU, workers $WORKERS, max tier $MAXTIER, train $TRAIN"
set -x

siblings() { squeue -u $USER -h -n "$SLURM_JOB_NAME" -t PD -o %i; }
if [ "${GROUP:-0}" = 1 ]; then
    squeue -u $USER -h -n "$SLURM_JOB_NAME" -t R -o %i | awk -v me=$SLURM_JOB_ID '$1 < me' | grep -q . &&
        { echo "a job of $SLURM_JOB_NAME runs"; exit 0; }
    for j in $(siblings); do scontrol hold $j; done
    trap 'for j in $(siblings); do scontrol release $j; done' EXIT
fi
# near the time limit or on preemption: stop the children (training saves latest.pt) and requeue
trap 'trap "" TERM; kill -TERM 0; wait; scontrol requeue $SLURM_JOB_ID 2>/dev/null; exit 0' TERM
fail() { echo "FAILED: $*"; trap - EXIT; trap "" TERM; kill -TERM 0 2>/dev/null; exit 1; }  # siblings stay held
fg() { "$@" & wait $!; }  # a foreground command that the trap can interrupt

mine() {  # take the lock of $1 unless another running job holds it (a pending, e.g. preempted, one does not)
    (set -o noclobber; echo $SLURM_JOB_ID > "$1") 2>/dev/null && return 0
    o=$(cat "$1"); [ "$o" != "$SLURM_JOB_ID" ] && squeue -h -t R -j "$o" 2>/dev/null | grep -q . && return 1
    echo $SLURM_JOB_ID > "$1"
}
train() {  # the reruns that no other running job is training, all at once; a failed run is reported at once
    [ "$TRAIN" = 1 ] || return 0
    local r p tp= s=0
    for r in $RUNS; do
        if [ -e $R/$r/done ] || ! mine $R/$r/train.lock; then continue; fi
        ( python -m optsplit.train $R/$r/config.yaml >> $R/$r/train.out 2>&1 ||
            { echo "FAILED: training $r (see $R/$r/train.out)"; exit 1; } ) &
        tp="$tp $!"
    done
    for p in $tp; do wait $p || s=1; done
    return $s
}
all_done() { for r in $RUNS; do [ -e $R/$r/done ] || return 1; done; }
training_alive() { [ -n "$(find $R -mmin -20 2>/dev/null | head -1)" ]; }
release_eval() {  # held level-paths groups with no running job: release them (there is new work)
    run=$(squeue -u $USER -h -t R -o %j)
    squeue -u $USER -h -t PD -o "%i %j %r" | while read j n r; do
        [[ "$n" == lp_* && "$r" == *Held* ]] && ! grep -qx "$n" <<< "$run" && scontrol release $j
    done
}

pids=
for i in $(seq $WORKERS); do  # a failed worker is reported at once (exit 3: waiting for the reruns)
    ( $LP work $A --min-tier $MINTIER --max-tier $MAXTIER ${KINDS:+--kinds $KINDS} ${BAND_N:+--band-n $BAND_N} > $A/logs/work-$SLURM_JOB_ID-$i.out 2>&1 || { s=$?; [ $s = 3 ] ||
        echo "FAILED: worker $i (exit $s): see $A/logs/work-$SLURM_JOB_ID-$i.out"; exit $s; } ) &
    pids="$pids $!"
done
if [ "$TRAIN" = 1 ]; then
    train & TP=$!
    wait $TP || fail "training: see $R/*/train.out"
    until all_done; do  # another job may be training them
        fg sleep 120
        fg train || fail "training: see $R/*/train.out"
        training_alive || fail "training stalled: no file of the reruns changed in 20 minutes"
    done
fi
if all_done && [ ! -e $A/select.json ] && mine $A/select.lock; then
    [ -e $LOSSES ] || fg $LP losses $(for r in $RUNS; do echo $LP_SUITE/$r; done) --out $LOSSES || fail losses
    if [ -n "${MAIN_LEVEL:-}" ]; then  # before select.json: workers may start on it, prune keeps its picks
        fg $LP select --losses $A/losses_rerun*.json --out $A/select_main.json --suite $LP_SUITE \
            --levels $LP_SUITE/adamw_d0:$MAIN_LEVEL || fail select
    fi
    fg $LP select --losses $A/losses_rerun*.json --out $A/select.json \
        --levels $(for s in $LEVELS; do echo $LP_SUITE/adamw_d0:$s; done) || fail select
    fg $LP prune $A/select.json ${MAIN_LEVEL:+$A/select_main.json} || fail prune
    release_eval
fi
waiting=0
for p in $pids; do
    wait $p; s=$?
    if [ $s = 3 ]; then waiting=1; elif [ $s != 0 ]; then fail "a worker failed: see $A/logs/work-$SLURM_JOB_ID-*.out"; fi
done
# no work until the reruns are done: the held jobs of the group stay held (the selection releases them)
[ $waiting = 1 ] && trap - EXIT
echo "done"
