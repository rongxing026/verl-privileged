# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Privileged GRPO teachers for FSDP2 full tuning and shared-base LoRA."""

import logging
import os
from contextlib import contextmanager
from time import perf_counter

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

logger = logging.getLogger(__name__)


def _shard_path(path: str) -> str:
    return os.path.join(path, f"model_world_size_{dist.get_world_size()}_rank_{dist.get_rank()}.pt")


def _teacher_path(actor_path: str) -> str:
    return os.path.join(os.path.dirname(actor_path.rstrip("/")), "ema_teacher")


class _LoRAWeights:
    """Local FP32 EMA shards, outside the actor's module, optimizer and rollout state."""

    def __init__(self, actor):
        self.actor = actor
        self.weights = {name: shard.to(dtype=torch.float32, copy=True) for name, shard in self._shards().items()}

    def _shards(self):
        # A preceding forward may leave unsharded parameters registered on the module.
        for module in self.actor.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

        factors = {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"}
        shards = {}
        for name, param in self.actor.named_parameters():
            if not param.requires_grad:
                continue
            if factors.isdisjoint(name.split(".")):
                raise ValueError(f"Shared-base EMA requires a frozen base, got trainable parameter {name}")
            local = param.to_local() if isinstance(param, DTensor) else param
            shards[name] = local.detach()
        if not shards:
            raise ValueError("No trainable LoRA parameters found for privileged EMA")
        return shards

    def update(self, rate):
        for name, src in self._shards().items():
            dst = self.weights[name]
            if rate == 1.0:
                dst.copy_(src)
            else:
                dst.lerp_(src.to(dst), rate)

    @contextmanager
    def teacher_weights(self):
        """Only synchronous privileged inference may run inside this context."""
        with torch.no_grad():
            shards = self._shards()
            backup = {name: p.clone() for name, p in shards.items()}
            try:
                for name, p in shards.items():
                    p.copy_(self.weights[name])
                yield
            finally:
                # Inference/offload may have replaced the original local tensor views.
                for name, p in self._shards().items():
                    p.copy_(backup[name])

    def restore(self, shard):
        saved = torch.load(shard, map_location="cpu", weights_only=True)
        if saved.keys() != self.weights.keys() or any(saved[k].shape != p.shape for k, p in self.weights.items()):
            raise ValueError(f"LoRA EMA checkpoint does not match the current adapter: {shard}")
        for name, dst in self.weights.items():
            dst.copy_(saved[name])


class PrivilegedEMA:
    def __init__(self, actor_engine, ref_worker, rate: float):
        self.actor = actor_engine.module
        self.ref = ref_worker
        self.rate = rate
        self._stepped = False
        self.lora = _LoRAWeights(self.actor) if ref_worker is None else None
        if self.lora is None:
            self._update_weights(1.0)
        actor_engine.optimizer.register_step_post_hook(self._record_step)

    def _record_step(self, optimizer, args, kwargs):
        # AMP-aware fused optimizers can receive found_inf even when step() is called.
        if not getattr(optimizer, "found_inf", False):
            self._stepped = True

    def update(self) -> float:
        """Update once per actor batch, even when it contains multiple optimizer steps."""
        if not self._stepped:
            return 0.0
        start = perf_counter()
        self._update_weights(self.rate)
        self._stepped = False
        return perf_counter() - start

    @torch.no_grad()
    def _update_weights(self, rate: float) -> None:
        if self.lora is not None:
            self.lora.update(rate)
            return

        teacher = self.ref.engine.module
        # A forward-only FSDP2 root may still hold unsharded weights after inference.
        for module in teacher.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

        sources = dict(self.actor.named_parameters())
        targets = dict(teacher.named_parameters())
        if sources.keys() != targets.keys():
            raise ValueError("EMA actor and teacher parameter names differ")
        for name, dst in targets.items():
            src = sources[name]
            if dst.dtype != torch.float32:
                raise ValueError("Privileged EMA requires actor_rollout_ref.ref.fsdp_config.model_dtype=fp32")
            if src.shape != dst.shape or isinstance(src, DTensor) != isinstance(dst, DTensor):
                raise ValueError(f"EMA parameter layout mismatch for {name}")
            if isinstance(dst, DTensor):
                if src.device_mesh != dst.device_mesh or src.placements != dst.placements:
                    raise ValueError(f"EMA FSDP2 sharding mismatch for {name}")
                src, dst = src.to_local(), dst.to_local()
            if src.shape != dst.shape:
                raise ValueError(f"EMA local shard shape mismatch for {name}")
            if rate == 1.0:
                dst.copy_(src)
            else:
                dst.lerp_(src.to(dst), rate)

    def save_checkpoint(self, actor_path, hdfs_path, global_step, max_ckpt_to_keep):
        if self.lora is not None:
            # Nest under actor/ so the actor's retention policy also removes these shards.
            path = os.path.join(actor_path, "ema_lora")
            os.makedirs(path, exist_ok=True)
            torch.save(self.lora.weights, _shard_path(path))
            dist.barrier()
            return
        self.ref.save_checkpoint(
            _teacher_path(actor_path),
            _teacher_path(hdfs_path) if hdfs_path else None,
            global_step,
            max_ckpt_to_keep,
        )

    def load_checkpoint(self, actor_path):
        """Only a legacy checkpoint without any teacher directory may fall back to the actor."""
        path = os.path.join(actor_path, "ema_lora") if self.lora is not None else _teacher_path(actor_path)
        self._stepped = False
        # Agree on restore vs. initialization before entering the checkpoint manager's barriers.
        world_size = dist.get_world_size()
        shard = _shard_path(path)
        states = [None] * world_size
        dist.all_gather_object(states, (os.path.exists(path), os.path.isfile(shard)))
        if not any(exists for exists, _ in states):
            logger.warning("No EMA checkpoint at %s. Initializing teacher from the restored actor.", path)
            self._update_weights(1.0)
        elif not all(ready for _, ready in states):
            raise RuntimeError(f"Incomplete EMA checkpoint or different FSDP world size at {path}")
        elif self.lora is not None:
            self.lora.restore(shard)
        else:
            self.ref.load_checkpoint(path)
