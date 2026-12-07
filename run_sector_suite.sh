#!/usr/bin/env bash
# Run the eleven methods sequentially with one set of sector and seed settings.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -n "${CONDA_ENV:-}" ]]; then
    if [[ -n "${CONDA_SH:-}" ]]; then
        source "$CONDA_SH"
    else
        eval "$(conda shell.bash hook)"
    fi
    conda activate "$CONDA_ENV"
fi
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

python_bin=${PYTHON_BIN:-python}
source_seed=${SOURCE_SEED:-0}
adapt_seed=${ADAPT_SEED:-42}
width=${SECTOR_WIDTH_DEG:-45}
source_root=${SOURCE_ROOT:-runs/sector11_sources_time45/src${source_seed}}
output_root=${OUT_ROOT:-runs/sector11_w${width}_src${source_seed}_adapt${adapt_seed}_${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)_$$}}

methods=(
    reptile_fastkan reptile_ppo reptile_mlp
    multitask_fastkan multitask_ppo multitask_mlp
    random_fastkan random_mlp random_vanilla_ppo random_vanilla_dqn
    reptile_actor_critic
)
labels=(
    reptile_fastkan_ppo reptile_ppo reptile_mlp_ppo
    multitask_fastkan_ppo multitask_ppo multitask_mlp_ppo
    fastkan_ppo mlp_ppo vanilla_ppo vanilla_dqn
    reptile_actor_critic
)
scopes=(fastkan vanilla_actor_critic mlp fastkan vanilla_actor_critic mlp
        "" "" "" "" actor_critic)
external_inits=(
    "${REPTILE_FASTKAN_INIT:-}" "${REPTILE_PPO_INIT:-}" "${REPTILE_MLP_INIT:-}"
    "${MULTITASK_FASTKAN_INIT:-}" "${MULTITASK_PPO_INIT:-}" "${MULTITASK_MLP_INIT:-}"
    "" "" "" "" "${REPTILE_ACTOR_CRITIC_INIT:-}"
)
source_args=(
    --source-seed "$source_seed" --observation-nodes 21 --num-grids 16
    --meta-iters 4 --meta-batch-size 4 --source-rollout-steps 512
    --source-steps-per-task 5120 --batch-size 128 --amplitude 0.08 --dt 1e-4
)
target_args=(
    --seed "$adapt_seed" --eval-seed "${EVAL_SEED:-10000}"
    --sector-width-deg "$width" --sector-radius "${SECTOR_RADIUS:-2}"
    --target "${TARGET_X:--1}" "${TARGET_Y:--1.5}" --heading-deg 180 --target-eta 1
    --target-max-steps 750 --adapt-episodes "${ADAPT_EPISODES:-300}"
    --final-test-episodes "${TEST_EPISODES:-40}" --test-center-radius "${TEST_CENTER_RADIUS:-0}"
)

for i in "${!methods[@]}"; do
    target_dir="$output_root/${labels[i]}"
    if [[ -e "$target_dir" ]]; then
        printf 'Output already exists: %s\n' "$target_dir" >&2
        exit 1
    fi
    if [[ -n "${external_inits[i]}" && ! -f "${external_inits[i]}" ]]; then
        printf 'Checkpoint not found: %s\n' "${external_inits[i]}" >&2
        exit 1
    fi
done

for i in "${!methods[@]}"; do
    method=${methods[i]}
    scope=${scopes[i]}
    checkpoint=${external_inits[i]}
    if [[ -n "$scope" && -z "$checkpoint" ]]; then
        source_dir="$source_root/$method"
        mkdir -p "$source_root"
        # The lock protects the source cache if several sector jobs share it.
        checkpoint=$(
            {
                flock 9 || exit 1
                if [[ ! -e "$source_dir" ]]; then
                    "$python_bin" -u run_sector.py --method "$method" "${source_args[@]}" \
                        --device cpu --source-only --out "$source_dir" >&2 || exit 1
                fi
                "$python_bin" resolve_source_checkpoint.py "$source_dir" "$method" "$source_seed" "$scope"
            } 9>"$source_dir.lock"
        )
    fi
    command=("$python_bin" -u run_sector.py --method "$method" "${source_args[@]}"
             "${target_args[@]}" --device "${DEVICE:-cuda}" --out "$output_root/${labels[i]}")
    if [[ -n "$checkpoint" ]]; then
        command+=(--init "$checkpoint")
    fi
    printf '[sector] %s\n' "$method"
    "${command[@]}"
done
