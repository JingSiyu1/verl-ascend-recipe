"""Ray worker hook for QKV activation reuse and the EP8 layout check."""

from collections import Counter
from contextlib import ExitStack
from functools import wraps
from unittest.mock import patch


def projection_scopes(model, counts, enabled, *, qkv_only=False):
    from torchao_npu.ops.npu import mx_ops

    stack = ExitStack()
    scopes = []
    real = mx_ops.dynamic_mx_quant_with_dual_axis

    def enter(_module, args, kwargs):
        value = args[0] if args else kwargs.get("hidden_states")
        scopes.append((value, {}))

    def leave(_module, _args, _kwargs, _output):
        scopes.pop()

    def quantize(value, *args, **kwargs):
        if scopes:
            source, cached = scopes[-1]
            if source is not None and (
                value.data_ptr(), value.numel(), value.dtype
            ) == (source.data_ptr(), source.numel(), source.dtype):
                key = (tuple(value.shape), args, tuple(kwargs.items()))
                counts["activation_requests"] += 1
                if enabled and key in cached:
                    return cached[key]
                counts["activation_kernels"] += 1
                result = real(value, *args, **kwargs)
                if enabled:
                    cached[key] = result
                return result
        return real(value, *args, **kwargs)

    for module in model.modules():
        if all(hasattr(module, key) for key in ("q_proj", "k_proj", "v_proj")) or (
            not qkv_only
            and all(hasattr(module, key) for key in ("gate_proj", "up_proj", "down_proj"))
            and type(module).__name__ == "Qwen3_5MoeMLP"
        ):
            pre = module.register_forward_pre_hook(enter, with_kwargs=True)
            post = module.register_forward_hook(leave, with_kwargs=True, always_call=True)
            stack.callback(pre.remove)
            stack.callback(post.remove)
    stack.enter_context(patch.object(mx_ops, "dynamic_mx_quant_with_dual_axis", quantize))
    return stack


_installed = False


def install_qkv():
    global _installed
    if _installed:
        return

    from torch.distributed import get_rank
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

    engine = FSDPTurboEngineWithLMHead
    original = engine.forward_backward_batch

    @wraps(original)
    def run(self, data, loss_function, forward_only=False):
        if forward_only:
            return original(self, data, loss_function, forward_only=True)
        counts = Counter()
        with projection_scopes(self.module, counts, enabled=True, qkv_only=True):
            result = original(self, data, loss_function, forward_only=False)
        requests = counts["activation_requests"]
        kernels = counts["activation_kernels"]
        if not 0 < kernels < requests:
            raise RuntimeError(f"QKV reuse did not reduce quantization: {dict(counts)}")
        if get_rank() == 0:
            print(f"ACTOR_QKV_REUSE requests={requests} kernels={kernels}", flush=True)
        return result

    engine.forward_backward_batch = run
    _installed = True


def _check_layout(module):
    adapter = module.ServerAdapter
    original = adapter.get_ep_local_export_ids

    @wraps(original)
    async def checked(self):
        import torch.distributed as dist

        ids = await original(self)
        if ids is None or len(ids) != 32:
            raise RuntimeError("EP-local E2E expected exactly 32 local experts on each rollout rank")
        if dist.get_rank() == 0:
            update = getattr(self, "_ep_e2e_updates", 0)
            self._ep_e2e_updates = update + 1
            print(f"EP_LOCAL_E2E_LAYOUT update={update} local_experts={len(ids)}", flush=True)
        return ids

    adapter.get_ep_local_export_ids = checked


def setup():
    from wrapt import register_post_import_hook

    install_qkv()
    register_post_import_hook(_check_layout, "verl.workers.rollout.vllm_rollout.vllm_rollout")
