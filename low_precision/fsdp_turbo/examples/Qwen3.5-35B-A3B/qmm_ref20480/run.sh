#!/usr/bin/env bash
set -euo pipefail
umask 027
LAUNCH_DIR=$(cd -- "$(dirname -- "$0")" && pwd)

# Use the dependency checkouts prepared by install.sh in qmm_ref20480 mode.
: "${WORK_DIR:?Set WORK_DIR to the dependency directory}"
: "${MODEL_PATH:?Set MODEL_PATH to the MXFP8 model directory}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training parquet file}"
: "${TEST_FILE:?Set TEST_FILE to the validation parquet file}"
SOURCE_ROOT=$(cd -- "$WORK_DIR" && pwd)
VERL_ROOT="$SOURCE_ROOT/verl"
VLLM_ROOT="$SOURCE_ROOT/vllm"
PYTHON_BIN=${PYTHON_BIN:-"${VENV_DIR:-${VIRTUAL_ENV:-$SOURCE_ROOT/.venv}}/bin/python"}
CANN_ENV=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
OUT_DIR=${OUT_DIR:-"$SOURCE_ROOT/qmm-$(date +%Y%m%d-%H%M%S)"}
CACHE_ROOT=${CACHE_ROOT:-"$SOURCE_ROOT/compile-cache"}
PRECISION=mxfp8
EP_VARIANT=ep-local
export VERL_EP_LOCAL_EXPERT_EXPORT=1
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
ACTOR_REUSE_DISPATCH_SPLITS=${ACTOR_REUSE_DISPATCH_SPLITS:-1}
ROLLOUT_SHARED_EXPERT_DP=${ROLLOUT_SHARED_EXPERT_DP:-1}
ROLLOUT_ENABLE_PREFIX_CACHING=${ROLLOUT_ENABLE_PREFIX_CACHING:-True}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
ACTOR_MAX_TOKENS=${ACTOR_MAX_TOKENS:-28672}
REF_MAX_TOKENS=${REF_MAX_TOKENS:-20480}
ROLLOUT_LOGPROB_MAX_TOKENS=${ROLLOUT_LOGPROB_MAX_TOKENS:-8192}
FSDP_SIZE=${FSDP_SIZE:-8}
TRAIN_EP=${TRAIN_EP:-8}
SP_SIZE=${SP_SIZE:-1}
ROLLOUT_TP=${ROLLOUT_TP:-4}
ROLLOUT_DP=${ROLLOUT_DP:-2}
ROLLOUT_EP=${ROLLOUT_EP:-8}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-320}
ROLLOUT_CUDAGRAPH_CAPTURE_SIZES=${ROLLOUT_CUDAGRAPH_CAPTURE_SIZES:-'[4,12,24,48,64,96,128,152,182,200,256,300,320]'}
ROLLOUT_N=${ROLLOUT_N:-5}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}

TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-20}
ACTOR_FSDP_OFFLOAD_POLICY=${ACTOR_FSDP_OFFLOAD_POLICY:-True}
PROFILE_STEP=${PROFILE_STEP:-5}
ROLLOUT_PROFILE_END=${ROLLOUT_PROFILE_END:-11}
[[ "$TOTAL_TRAINING_STEPS" =~ ^[1-9][0-9]*$ && "$PROFILE_STEP" =~ ^(0|[1-9][0-9]*)$ ]]
(( PROFILE_STEP <= TOTAL_TRAINING_STEPS ))
########################### environment ###########################
case "$*" in
    "") action=run ;;
    "--cfg job") action=check ;;
    *) printf 'Usage: bash %s [--cfg job]\n' "$0" >&2; exit 2 ;;
esac
[[ "$OUT_DIR" = /* && -d "$MODEL_PATH" && -r "$TRAIN_FILE" && -r "$TEST_FILE" ]]
[[ -x "$PYTHON_BIN" ]]

set +u
source "$CANN_ENV"
set -u
CANN_TOOLKIT=${CANN_TOOLKIT:-${ASCEND_HOME_PATH:-$(dirname "$CANN_ENV")}}
export LD_LIBRARY_PATH="$CANN_TOOLKIT/tools/mstx/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export PYTHONPATH="$LAUNCH_DIR:$VERL_ROOT:$SOURCE_ROOT/FSDPTurbo:$SOURCE_ROOT/torchao-ascend:$SOURCE_ROOT/MindSpeed-Ops:$VLLM_ROOT:$SOURCE_ROOT/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export VERL_EXPERT_REFIT_INDEX=1

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export TRANSFORMERS_VERBOSITY=error HF_DEACTIVATE_ASYNC_LOAD=1 RAY_memory_usage_threshold=0.98
export HCCL_CONNECT_TIMEOUT=1500 HCCL_HOST_SOCKET_PORT_RANGE=60000-60050 HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1 TASK_QUEUE_ENABLE=2 MULTI_STREAM_MEMORY_REUSE=1 HCCL_OP_EXPANSION_MODE=AIV
export VLLM_USE_V1=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1 VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
if [[ "${CPU_AFFINITY_CONF:-0}" == 1 ]]; then
    export CPU_AFFINITY_CONF=1
else
    unset CPU_AFFINITY_CONF
fi
unset VLLM_ASCEND_ONLINE_WEIGHT_QUANT
unset VERL_WEIGHT_SYNC_DEBUG_DIR VERL_EXPERT_REFIT_MODE VERL_EXPERT_REFIT_STEADY VERL_MEMORY_SNAPSHOT_STEP

PROFILE_DIR=/tmp/qwen35-timing-profile-preflight
record_exit() {
    local status=$?
    printf 'exit_code\t%s\nended_at\t%s\n' "$status" "$(date -Is)" > "$OUT_DIR/exit.tsv"
    if (( PROFILE_STEP )) && ! cp -a -- "$PROFILE_DIR" "$OUT_DIR/profiling"; then
        printf 'Profiling remains in %s\n' "$PROFILE_DIR" >&2
        if (( status == 0 )); then status=1; fi
    fi
    exit "$status"
}

for spec in verl:verl vllm:vllm vllm-ascend:vllm-ascend FSDPTurbo:fsdp; do
    repo=${spec%:*}
    file="$LAUNCH_DIR/../../../patch/qmm_ref20480/${spec#*:}.patch"
    git -C "$SOURCE_ROOT/$repo" apply --reverse --check "$file" || {
        echo "Missing or incompatible QMM patch in $repo. Check the install profile." >&2
        exit 2
    }
done

if [[ "$action" == run ]]; then
    if [[ $(npu-smi info | awk '/No running processes found in NPU/{n++} END{print n+0}') != 8 ]]; then
        printf 'This run requires eight idle NPUs.\n' >&2
        exit 4
    fi
    mkdir "$OUT_DIR"
    npu-smi info > "$OUT_DIR/npu-before.txt"
    if (( PROFILE_STEP )); then
        PROFILE_DIR=$(mktemp -d /tmp/qwen35-timing-profile.XXXXXXXX)
    fi
    trap record_exit EXIT
fi

ACTOR_TURBO=actor_rollout_ref.actor.fsdp_config.turbo_config
REF_TURBO=actor_rollout_ref.ref.fsdp_config.turbo_config

########################### Hydra parameter arrays ###########################
DATA=(
    'algorithm.adv_estimator=grpo'
    'algorithm.use_kl_in_reward=False'
    'algorithm.rollout_correction.bypass_mode=True'
    'algorithm.rollout_correction.loss_type=ppo_clip'
    "data.train_files='$TRAIN_FILE'"
    "data.val_files='$TEST_FILE'"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    'data.filter_overlong_prompts=True'
    'data.truncation=error'
    'data.image_key=images'
    'data.shuffle=False'
)

MODEL=(
    "actor_rollout_ref.model.path='$MODEL_PATH'"
    'actor_rollout_ref.model.trust_remote_code=True'
    'actor_rollout_ref.model.use_remove_padding=True'
    'actor_rollout_ref.model.enable_gradient_checkpointing=False'
)

ACTOR=(
    'actor_rollout_ref.actor.optim.lr=1e-6'
    'actor_rollout_ref.actor.optim.optimizer=AdamW'
    'actor_rollout_ref.actor.ppo_mini_batch_size=128'
    'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2'
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_MAX_TOKENS"
    'actor_rollout_ref.actor.use_dynamic_bsz=True'
    'actor_rollout_ref.actor.use_kl_loss=True'
    'actor_rollout_ref.actor.entropy_coeff=0'
    'actor_rollout_ref.actor.kl_loss_coef=0.01'
    'actor_rollout_ref.actor.kl_loss_type=low_var_kl'
    'actor_rollout_ref.actor.strategy=fsdp_turbo'
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=$FSDP_SIZE"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=$TRAIN_EP"
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=$SP_SIZE"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules={model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=['model.language_model.layers.{*}']"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=all2all"
    "++${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "+${ACTOR_TURBO}.memory.recompute_plan=['model.language_model.layers.{*}','model.visual.blocks.{*}']"
    "+${ACTOR_TURBO}.model.use_fused_causal_conv1d=True"
    "+${ACTOR_TURBO}.model.use_fused_gdn=True"
    "+${ACTOR_TURBO}.model.model_name_or_path=qwen3_5_moe"
    'actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True'
    'actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True'
    'actor_rollout_ref.actor.entropy_from_logits_with_chunking=True'
    'actor_rollout_ref.actor.use_torch_compile=False'
    "actor_rollout_ref.actor.fsdp_config.offload_policy=$ACTOR_FSDP_OFFLOAD_POLICY"
    'actor_rollout_ref.actor.fsdp_config.param_offload=True'
    'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True'
)

if [[ "${ACTOR_REUSE_DISPATCH_SPLITS:-0}" == 1 ]]; then
    ACTOR+=("+${ACTOR_TURBO}.distributed.ep_plan.reuse_dispatch_splits=True")
fi

REF=(
    'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2'
    'actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True'
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$REF_MAX_TOKENS"
    'actor_rollout_ref.ref.strategy=fsdp_turbo'
    "${REF_TURBO}.distributed.fully_shard_parallel_size=$FSDP_SIZE"
    "${REF_TURBO}.distributed.expert_parallel_size=$TRAIN_EP"
    "${REF_TURBO}.distributed.ulysses_parallel_size=$SP_SIZE"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules={model.visual.blocks.\{*\}:{},model.visual.patch_embed:{},model.visual.pos_embed:{},model.language_model.embed_tokens:{},model.language_model.layers.\{*\}:{},lm_head:{}}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=['model.language_model.layers.{*}']"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=all2all"
    "++${REF_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=['model.language_model.layers.{*}.mlp.experts']"
    "+${REF_TURBO}.memory.recompute=True"
    "+${REF_TURBO}.memory.recompute_plan=['model.language_model.layers.{*}','model.visual.blocks.{*}']"
    "+${REF_TURBO}.model.use_fused_causal_conv1d=True"
    "+${REF_TURBO}.model.use_fused_gdn=True"
    "+${REF_TURBO}.model.model_name_or_path=qwen3_5_moe"
    'actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True'
    'actor_rollout_ref.ref.entropy_from_logits_with_chunking=True'
    'actor_rollout_ref.ref.use_torch_compile=False'
    'actor_rollout_ref.ref.fsdp_config.offload_policy=True'
    'actor_rollout_ref.ref.fsdp_config.param_offload=True'
)

ROLLOUT=(
    'actor_rollout_ref.rollout.name=vllm'
    'actor_rollout_ref.rollout.ignore_eos=False'
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1'
    'actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True'
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ROLLOUT_LOGPROB_MAX_TOKENS"
    'actor_rollout_ref.rollout.dtype=bfloat16'
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    'actor_rollout_ref.rollout.enable_chunked_prefill=True'
    'actor_rollout_ref.rollout.free_cache_engine=True'
    'actor_rollout_ref.rollout.enforce_eager=False'
    'actor_rollout_ref.rollout.disable_log_stats=False'
    "actor_rollout_ref.rollout.enable_prefix_caching=${ROLLOUT_ENABLE_PREFIX_CACHING:-False}"
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY'
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.enabled=true'
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.multistream_overlap_shared_expert=${SHARED_OVERLAP:-true}"
    "actor_rollout_ref.rollout.data_parallel_size=$ROLLOUT_DP"
    "actor_rollout_ref.rollout.expert_parallel_size=$ROLLOUT_EP"
    '++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True'
    "actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=$ROLLOUT_CUDAGRAPH_CAPTURE_SIZES"
)

if [[ "${ROLLOUT_SHARED_EXPERT_DP:-0}" == 1 ]]; then
    ROLLOUT+=('+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_shared_expert_dp=True')
fi

TRAINER=(
    'trainer.critic_warmup=0'
    'trainer.logger=[console]'
    'trainer.project_name=GRPO-Qwen3_5'
    "trainer.experiment_name=Qwen35-Geo3K-1K2K-$PRECISION"
    'trainer.n_gpus_per_node=8'
    'trainer.nnodes=1'
    'trainer.balance_batch=True'
    'trainer.resume_mode=disable'
    'trainer.val_before_train=False'
    'trainer.save_freq=-1'
    'trainer.test_freq=-1'
    'trainer.total_epochs=100'
    "trainer.total_training_steps=$TOTAL_TRAINING_STEPS"
    "trainer.default_local_dir='$OUT_DIR/checkpoints'"
)

PROFILER=(
    'global_profiler.tool=null'
    'global_profiler.steps=null'
    'actor_rollout_ref.actor.profiler.enable=false'
    'actor_rollout_ref.ref.profiler.enable=false'
    'actor_rollout_ref.rollout.profiler.enable=false'
)

if (( PROFILE_STEP )); then
    PROFILER=(
        'global_profiler.tool=npu'
        "global_profiler.steps=[$PROFILE_STEP]"
        'global_profiler.profile_continuous_steps=false'
        "global_profiler.save_path='$PROFILE_DIR'"
        'actor_rollout_ref.actor.profiler.enable=true'
        'actor_rollout_ref.actor.profiler.all_ranks=true'
        'actor_rollout_ref.actor.profiler.ranks=[0,1,2,3,4,5,6,7]'
        'actor_rollout_ref.actor.profiler.tool_config.npu.contents=[npu]'
        'actor_rollout_ref.actor.profiler.tool_config.npu.level=level1'
        'actor_rollout_ref.actor.profiler.tool_config.npu.analysis=true'
        'actor_rollout_ref.actor.profiler.tool_config.npu.discrete=true'
        'actor_rollout_ref.ref.profiler.enable=false'
        'actor_rollout_ref.rollout.profiler.enable=true'
        'actor_rollout_ref.rollout.profiler.all_ranks=true'
        'actor_rollout_ref.rollout.profiler.ranks=[0,1,2,3,4,5,6,7]'
        'actor_rollout_ref.rollout.profiler.tool_config.npu.contents=[npu]'
        'actor_rollout_ref.rollout.profiler.tool_config.npu.discrete=true'
        'actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=0'
        "actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=$ROLLOUT_PROFILE_END"
    )
fi

RUNTIME=(
    '+ray_kwargs.ray_init.address=local'
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_EXPERT_REFIT_INDEX='1'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.TRITON_CACHE_DIR='$TRITON_CACHE_DIR'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.TORCHINDUCTOR_CACHE_DIR='$TORCHINDUCTOR_CACHE_DIR'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_CACHE_ROOT='$VLLM_CACHE_ROOT'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_EP_LOCAL_EXPERT_EXPORT='$VERL_EP_LOCAL_EXPERT_EXPORT'"
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$PYTHONPATH'"
)

if [[ -n "${CPU_AFFINITY_CONF:-}" ]]; then
    RUNTIME+=("+ray_kwargs.ray_init.runtime_env.env_vars.CPU_AFFINITY_CONF='$CPU_AFFINITY_CONF'")
fi

if [[ "$PRECISION" == mxfp8 ]]; then
    ACTOR+=(
        "+${ACTOR_TURBO}.quantization.quantization_plan.quant_recipe=mxfp8"
        "+${ACTOR_TURBO}.quantization.quantization_plan.quant_format=E4M3"
        "+${ACTOR_TURBO}.quantization.quantization_plan.converters=['quantize.linear.mx','quantize.moe.mx']"
        "+${ACTOR_TURBO}.quantization.quantization_plan.quant_apply_modules=['model.language_model.layers.{*}']"
        "+${ACTOR_TURBO}.quantization.quantization_plan.quant_ignored_modules=['model.language_model.layers.{*}.linear_attn.*']"
        "+${ACTOR_TURBO}.quantization.quantization_plan.enable_fsdp_low_precision_all_gather=False"
        "+${ACTOR_TURBO}.quantization.quantization_plan.fsdp_low_precision_all_gather_mode=on-demand"
    )
    REF+=(
        "+${REF_TURBO}.quantization.quantization_plan.quant_recipe=mxfp8"
        "+${REF_TURBO}.quantization.quantization_plan.quant_format=E4M3"
        "+${REF_TURBO}.quantization.quantization_plan.converters=['quantize.linear.mx','quantize.moe.mx']"
        "+${REF_TURBO}.quantization.quantization_plan.quant_apply_modules=['model.language_model.layers.{*}']"
        "+${REF_TURBO}.quantization.quantization_plan.quant_ignored_modules=['model.language_model.layers.{*}.linear_attn.*']"
        "+${REF_TURBO}.quantization.quantization_plan.enable_fsdp_low_precision_all_gather=False"
        "+${REF_TURBO}.quantization.quantization_plan.fsdp_low_precision_all_gather_mode=on-demand"
    )
    ROLLOUT+=('++actor_rollout_ref.rollout.engine_kwargs.vllm.quantization=ascend')
    RUNTIME+=(
        '++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=ep_local_export_e2e.setup'
    )
fi

########################### launch ###########################
args=(
    "${DATA[@]}" "${MODEL[@]}" "${ACTOR[@]}" "${REF[@]}" "${ROLLOUT[@]}"
    "${TRAINER[@]}" "${PROFILER[@]}" "${RUNTIME[@]}"
    "hydra.run.dir='$OUT_DIR/hydra'"
)
if [[ "$action" == check ]]; then
    exec "$PYTHON_BIN" -B - "$VERL_ROOT/verl/trainer/config" "${args[@]}" <<'PY'
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

with initialize_config_dir(config_dir=sys.argv[1], version_base=None):
    cfg = compose(config_name="ppo_trainer", overrides=sys.argv[2:])
print(OmegaConf.to_yaml(cfg, resolve=False))
PY
fi

profiling=off
if (( PROFILE_STEP )); then profiling=on; fi
printf 'precision\t%s\nsteps\t%s\nstarted_at\t%s\nactor_max_tokens\t%s\nrollout_logprob_max_tokens\t%s\nref_max_tokens\t%s\nprofiling\t%s\nsnapshot\toff\nweight_sync_probe\toff\ncache_root\t%s\n' \
    "$PRECISION" "$TOTAL_TRAINING_STEPS" "$(date -Is)" "$ACTOR_MAX_TOKENS" "$ROLLOUT_LOGPROB_MAX_TOKENS" "$REF_MAX_TOKENS" "$profiling" "$CACHE_ROOT" > "$OUT_DIR/manifest.tsv"
if (( PROFILE_STEP )); then
    printf 'profiling_step\t%s\nprofiling_stack\tfalse\nprofiling_local_path\t%s\n' "$PROFILE_STEP" "$PROFILE_DIR" >> "$OUT_DIR/manifest.tsv"
fi
printf 'Log: %s/run.log\n' "$OUT_DIR"
printf 'ep_variant\t%s\nep_local_export\t%s\nverl_commit\t%s\n' \
    "$EP_VARIANT" "$VERL_EP_LOCAL_EXPERT_EXPORT" "$(git -C "$VERL_ROOT" rev-parse HEAD)" >> "$OUT_DIR/manifest.tsv"
for repo in verl vllm vllm-ascend FSDPTurbo torchao-ascend MindSpeed-Ops; do
    printf '%s_base\t%s\n' "$repo" "$(git -C "$SOURCE_ROOT/$repo" rev-parse HEAD)"
done >> "$OUT_DIR/manifest.tsv"
cd "$LAUNCH_DIR"
"$PYTHON_BIN" -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$OUT_DIR/run.log"
