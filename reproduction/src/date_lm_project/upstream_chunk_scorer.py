"""Thin adapter that reuses the pinned DATE-LM model/attributor across chunks.

All loss construction, data formatting, loaders, and attributor classes mirror
``methods/dattri.py`` at ``95c9a6db8edd4e450b3e9fe018413bbc4f50bb45``. No score
calculation is implemented here; each chunk calls the official attributor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class PinnedDateLmChunkScorer:
    def __init__(
        self,
        *,
        upstream_module: Any,
        config: Any,
        method: str,
        base_model_path: str,
        checkpoint: str,
        device: str = "cuda",
    ):
        self.upstream = upstream_module
        self.config = config
        self.method = method
        self.device = device
        # This is the exact model/tokenizer loading call used by upstream.
        self.tokenizer, self.model = upstream_module.checkpoints_load_func(
            None, checkpoint, base_model_path
        )
        self.base_model_path = base_model_path
        self.checkpoint = checkpoint

        import torch
        from dattri.task import AttributionTask

        def loss_func(params, data_target_pair):
            input_ids, labels = data_target_pair
            outputs = torch.func.functional_call(
                self.model,
                params,
                input_ids,
            # Preserve upstream's default CUDA behavior on cuda:0 while also
            # allowing an isolated worker to target cuda:1 explicitly.
            kwargs={"labels": labels.to(self.device)},
            )
            return outputs.loss

        lora_layers, lora_count = upstream_module.get_lora_layers(self.model)
        task = AttributionTask(
            loss_func=loss_func,
            model=self.model,
            base_model_path=base_model_path,
            checkpoints=checkpoint,
            checkpoints_load_func=upstream_module.checkpoints_load_func,
        )
        if method == "Grad_Dot":
            self.attributor = upstream_module.BaseInnerProductAttributor(
                task=task, device=device
            )
        elif method == "Grad_Sim":
            self.attributor = upstream_module.BaseCosineSimilarityAttributor(
                task=task, device=device
            )
        elif method == "LESS":
            self.attributor = upstream_module.IFAttributorLESS(
                task=task,
                layer_name=lora_layers,
                proj_dim=config.proj_dim,
                grad_in_dim=lora_count,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported pinned DATE-LM method: {method}")
        self._reference_loader = None
        self._reference_hashes = None
        self._reference_ids = None

    def set_references(
        self, rows: Sequence[Mapping[str, Any]], hashes: Sequence[str]
    ) -> None:
        if len(rows) != len(hashes) or not rows:
            raise ValueError(
                "Full reference rows and their fingerprints must be nonempty and aligned"
            )
        if (
            self._reference_hashes is not None
            and list(hashes) != self._reference_hashes
        ):
            raise ValueError("Reference set/order changed within a scoring engine")
        if self._reference_loader is None:
            ref_chat = self.upstream.prepare_chat_format(list(rows))
            self._reference_loader = self.upstream.get_loader(ref_chat, self.tokenizer)
            self._reference_hashes = list(hashes)
            self._reference_ids = [str(row.get("data_id", "")) for row in rows]

    def __call__(
        self,
        candidates: Sequence[Mapping[str, Any]],
        references: Sequence[Mapping[str, Any]],
    ):
        if self._reference_loader is None:
            raise RuntimeError(
                "Call set_references with the complete reference split before scoring"
            )
        if not candidates:
            raise ValueError("Candidate chunk is empty")
        supplied_ids = [str(row.get("data_id", "")) for row in references]
        if supplied_ids != self._reference_ids:
            raise ValueError(
                "Chunk scorer was not given the unchanged complete reference set in original order"
            )
        train_chat = self.upstream.prepare_chat_format(list(candidates))
        train_loader = self.upstream.get_loader(train_chat, self.tokenizer)
        # The pinned cache API receives only this candidate loader. Reuse the
        # attributor/model across calls; pass the unchanged full reference loader.
        self.attributor.cache(train_loader)
        return self.attributor.attribute(train_loader, self._reference_loader)

    def release(self) -> None:
        """Drop all model/loader/attributor references held by this engine."""
        self.attributor = None
        self._reference_loader = None
        self._reference_hashes = None
        self._reference_ids = None
        self.model = None
        self.tokenizer = None
