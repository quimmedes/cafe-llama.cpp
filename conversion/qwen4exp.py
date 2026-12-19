from __future__ import annotations

import json
from typing import Callable, Iterable

import torch
from torch import Tensor

import gguf
import numpy as np

from .base import LazyTorchTensor, ModelBase, MmprojModel, TextModel
from .qwen import _LinearAttentionVReorderBase, _Qwen35MRopeMixin
from .qwen3vl import Qwen3VLVisionModel


def _get_qwen4_vocab_base_pre(model: TextModel, tokenizer) -> str:
    res = TextModel.get_vocab_base_pre(model, tokenizer)
    # Qwen4 hashes like Qwen3.5 but is tiktoken-encoded (ignore_merges)
    tokenizer_json = model.dir_model / "tokenizer.json"
    if res == "qwen35" and tokenizer_json.is_file():
        with open(tokenizer_json, encoding="utf-8") as f:
            if json.load(f).get("model", {}).get("ignore_merges"):
                res = "qwen4"
    return res


@ModelBase.register("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM",
                    "Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                    "Qwen4ForConditionalGeneration", "Qwen4ForCausalLM")
@ModelBase.example("unsloth/Qwen3.8-Flash-Next")
class Qwen4ExpTextModel(_Qwen35MRopeMixin, _LinearAttentionVReorderBase):
    """Qwen3.8-Flash-Next.

    Shares the Qwen3.5 gated delta net and interleaved mrope, and adds three things:
    hyper-connections in place of every layer norm, QSA sparse attention on the full
    attention layers, and PLE n-gram hash embeddings on a single layer.
    """

    model_arch = gguf.MODEL_ARCH.QWEN4EXP

    supports_mtp_export = True
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # shards held only until the row stride is known, normally none
        self._ple_pending: dict[int, Tensor] = {}
        self._ple_shard_rows: dict[int, int] = {}
        self._ple_row_dim: int | None = None
        self._ple_rows_per_shard: int | None = None
        self._ple_map = None
        self._ple_path = None
        self._ple_keep_fp8 = False
        self._ple_scale: float | None = None

    def dequant_model(self):
        # FP8 checkpoints: all n-gram shards share one scale, stored under the parent module name
        # there is no "ngram_embedding.weight", so the generic FP8 pass drops it or cannot map it
        for name in list(self.model_tensors):
            if name.endswith(".ngram_embedding.weight_scale"):
                scale = LazyTorchTensor.to_eager(self.model_tensors.pop(name)()).float().flatten()
                if scale.numel() != 1:
                    raise ValueError(f"PLE scale {name!r} must be a scalar, got {scale.numel()} values")
                self._ple_scale = float(scale[0])
        super().dequant_model()

    # _QwenMtpMixin renames mtp.layers.0.* to the trailing block index, so the head reuses the
    # existing qwen4exp mappings; only the two pieces below differ.
    _MTP_MIXER_PREFIX = "mtp.hyper_connection_mixer."

    def set_vocab(self):
        # no tokenizer.json at the root: load the one in tokenizer-compat/
        compat = self.dir_model / "tokenizer-compat"
        if (self.dir_model / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
            TextModel.set_vocab(self)
            return
        dir_model = self.dir_model
        self.dir_model = compat
        try:
            TextModel.set_vocab(self)
        finally:
            self.dir_model = dir_model

    def get_vocab_base_pre(self, tokenizer) -> str:
        return _get_qwen4_vocab_base_pre(self, tokenizer)

    def _has_fp8_source_scale(self, name: str) -> bool:
        if ".ngram_embedding.shard_" in name:
            prefix = name.split(".ngram_embedding.shard_")[0]
            return prefix + ".ngram_embedding.weight_scale" in self.model_tensors or self._ple_scale is not None
        return super()._has_fp8_source_scale(name)

    @classmethod
    def filter_tensors(cls, item):
        # unindexed in the checkpoint, per-block in the GGUF
        name, gen = item
        if name.startswith("model." + cls._MTP_MIXER_PREFIX):
            name = name.replace("model.", "", 1)
        if name.startswith(cls._MTP_MIXER_PREFIX):
            if cls.no_mtp:
                return None
            assert cls._original_block_count is not None
            return f"model.layers.{cls._original_block_count}.{name[len('mtp.'):]}", gen
        return super().filter_tensors((name, gen))

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        # W_e@e + W_h@h == [W_e|W_h] @ concat(e, h), so fc_embedding and fc_hidden fuse into eh_proj
        tensors = super().index_tensors(remote_hf_model_id=remote_hf_model_id)

        emb = tensors.pop("mtp.fc_embedding.weight", None)
        hid = tensors.pop("mtp.fc_hidden.weight", None)
        if emb is None and hid is None:
            return tensors
        if emb is None or hid is None:
            raise ValueError(
                "the qwen4exp MTP combiner needs both mtp.fc_embedding.weight and "
                "mtp.fc_hidden.weight; pass --no-nextn to convert without the draft head"
            )

        assert self._original_block_count is not None
        # fc_embedding first: the graph concatenates the embedding ahead of the hidden state
        name = f"model.layers.{self._original_block_count}.eh_proj.weight"
        tensors[name] = lambda: torch.cat([emb(), hid()], dim=1)
        return tensors

    def _read_hash_constants(self, suffix: str) -> list[int]:
        """Read an int64 PLE constant straight from the checkpoint.

        prepare_tensors() casts every non-float dtype to float32 before
        modify_tensors() sees it (base.py), which would silently round these
        45-bit multipliers. Reading the lazy tensor here bypasses that.
        """
        for name, gen in self.model_tensors.items():
            if name.endswith(suffix):
                t = gen()
                if t.dtype != torch.int64:
                    t = t.to(torch.int64)
                return [int(x) for x in t.tolist()]
        raise ValueError(f"PLE constant {suffix!r} missing from the checkpoint")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hp = self.hparams

        self.gguf_writer.add_hyper_connection_count(hp["hc_count"])
        self.gguf_writer.add_hyper_connection_low_rank(hp["hc_lowrank"])

        n_layer = hp["num_hidden_layers"]
        self.gguf_writer.add_indexer_head_count(hp["indexer_n_heads"])
        self.gguf_writer.add_indexer_key_length(hp["indexer_head_dim"])
        self.gguf_writer.add_indexer_top_k(hp["indexer_budget"])
        ratio = hp["indexer_compress_ratio"]
        layer_types = hp["layer_types"]
        self.gguf_writer.add_attention_compress_ratios(
            [0 if i >= len(layer_types) or layer_types[i] == "linear_attention" else ratio for i in range(self.block_count)]
        )

        if self.mtp_only:
            return

        # ple_layer_ids is 1-based in the HF config; empty means no n-gram table,
        ple_layers = [i - 1 for i in hp.get("ple_layer_ids") or []]
        if not ple_layers:
            return
        self.gguf_writer.add_ple_layers(ple_layers)
        self.gguf_writer.add_ple_ngram_size(hp["ngram_size"])
        self.gguf_writer.add_ple_heads_per_ngram(hp["heads_per_ngram"])
        self.gguf_writer.add_ple_conv_kernel(hp["ple_conv_kernel_size"])
        self.gguf_writer.add_ple_eos_token_id(self._eos_token_id())
        # The PLE hash runs over token ids, but a multimodal batch arrives as embeddings
        # with the placeholder consumed. Carry it so those positions hash what the
        # reference sees in input_ids instead of being undefined.
        _img = self._image_token_id()
        if _img is not None:
            self.gguf_writer.add_ple_image_token_id(int(_img))
        if self._ple_row_dim is not None:
            self.gguf_writer.add_embedding_length_per_layer_input(self._ple_row_dim)

        self.gguf_writer.add_ple_layer_multipliers(
            self._read_hash_constants("ple_embedding.layer_multipliers"))
        self.gguf_writer.add_ple_head_offsets(
            self._read_hash_constants("ple_embedding.ngram_heads_offsets"))
        self.gguf_writer.add_ple_head_vocab_sizes(
            self._read_hash_constants("ple_embedding.ngram_heads_vocab_sizes"))

    def _image_token_id(self) -> int | None:
        # image_token_id is top-level in config.json, not in self.hparams once that is
        # narrowed to text_config, and the text model has no global_config; read the file
        img = self.hparams.get("image_token_id")
        if img is not None:
            return int(img)
        try:
            with open(self.dir_model / "config.json", "r", encoding="utf-8") as f:
                img = json.load(f).get("image_token_id")
        except Exception:
            return None
        return None if img is None else int(img)

    def _eos_token_id(self) -> int:
        eos = self.hparams.get("eos_token_id")
        if isinstance(eos, list):
            # the PLE hash resets n-grams on the primary EOS
            return int(eos[-1])
        return int(eos)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith("ple_embedding.layer_multipliers"):
            self._ple_multipliers = [int(x) for x in data_torch.tolist()]
            return
        if name.endswith("ple_embedding.ngram_heads_offsets"):
            self._ple_head_offsets = [int(x) for x in data_torch.tolist()]
            return
        if name.endswith("ple_embedding.ngram_heads_vocab_sizes"):
            self._ple_head_vocab_sizes = [int(x) for x in data_torch.tolist()]
            return

        if ".ngram_embedding.shard_" in name:
            yield from self._place_ple_shard(data_torch, name)
            return

        # one projection feeds indexer q and k; split it, as minimax-m3 does
        if ".indexer.index_qk_proj.weight" in name:
            n_q = self.hparams["indexer_n_heads"] * self.hparams["indexer_head_dim"]
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_Q_PROJ, bid, ".weight"), data_torch[:n_q])
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_K_PROJ, bid, ".weight"), data_torch[n_q:])
            return

        # Gemma zero-centred gammas the inherited norm.weight rule misses
        if name.endswith((".ple.norm_key.weight", ".ple.norm_query.weight", ".ple.norm_conv.weight",
                          ".indexer.q_layernorm.weight", ".indexer.k_layernorm.weight")):
            yield (self.map_tensor_name(name), data_torch + 1)
            return

        if name.endswith(".ple.conv1d.weight"):
            yield (self.map_tensor_name(name), data_torch.squeeze())
            return

        yield from super().modify_tensors(data_torch, name, bid)

    # matmuls that read the same input, written as one weight [a | b] so the runtime does one matmul:
    # (merged tensor, (a, b), linear-attention layers only)
    _SHARED_INPUT_MERGES = (
        (gguf.MODEL_TENSOR.HC_ATTN_DOWN_INJECT, (gguf.MODEL_TENSOR.HC_ATTN_DOWN, gguf.MODEL_TENSOR.HC_ATTN_INJECT), False),
        (gguf.MODEL_TENSOR.HC_FFN_DOWN_INJECT,  (gguf.MODEL_TENSOR.HC_FFN_DOWN,  gguf.MODEL_TENSOR.HC_FFN_INJECT),  False),
        (gguf.MODEL_TENSOR.ATTN_QKV_GATE,       (gguf.MODEL_TENSOR.ATTN_QKV,     gguf.MODEL_TENSOR.ATTN_GATE),      True),
        (gguf.MODEL_TENSOR.SSM_BETA_ALPHA_CAT,  (gguf.MODEL_TENSOR.SSM_BETA,     gguf.MODEL_TENSOR.SSM_ALPHA),      True),
    )

    # -- the PLE table ----------------------------------------------------
    #
    # 128 shards concatenate into one enormous tensor. Holding them all and then
    # torch.cat-ing peaks near 300 GB of RSS, which most machines that can
    # otherwise convert this model do not have. Each shard is instead written
    # straight into a memory-mapped file at its final row offset and dropped, so
    # the peak is one shard and the rest is the page cache's problem. The trade
    # is a temporary file beside the output, removed when the write finishes.
    #
    # The file holds float32 because that is what base.py has already cast the
    # shards to by the time modify_tensors sees them, and what it calls .numpy()
    # on afterwards. An FP8 table that is kept as FP8 holds its raw bytes instead.

    def _place_ple_shard(self, data_torch: Tensor, name: str) -> Iterable[tuple[str, Tensor]]:

        idx = int(name.rpartition(".shard_")[2].partition(".")[0])
        n_parts = self.hparams["split_ngram_parts"]
        rows, row_dim = int(data_torch.shape[0]), int(data_torch.shape[-1])

        self._ple_row_dim = row_dim
        self._ple_shard_rows[idx] = rows

        if self._ple_map is None:
            if idx == n_parts - 1 and n_parts > 1:
                # the last shard may be short, so it cannot set the stride. This
                # only happens if the checkpoint yields shards out of order
                self._ple_pending[idx] = data_torch
                return []
            self._ple_rows_per_shard = rows
            # an FP8 table keeps its bytes and gets a scale tensor, any other type has the scale folded in
            self._ple_keep_fp8 = name in self._fp8_e4m3_preserved
            self._ple_path = self.fname_out.parent / f".{self.fname_out.stem}.ple.tmp"
            self._ple_map = np.memmap(
                self._ple_path, dtype=np.uint8 if self._ple_keep_fp8 else np.float32, mode="w+",
                shape=(n_parts * rows, row_dim))

        for i, held in list(self._ple_pending.items()):
            self._ple_pending.pop(i)
            self._write_ple_shard(i, held)
        self._write_ple_shard(idx, data_torch)

        if len(self._ple_shard_rows) < n_parts:
            return []

        total = sum(self._ple_shard_rows.values())
        table = self._finish_ple_table(total)

        gguf_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD]
        out = [(gguf_name + ".weight", table)]
        if self._ple_keep_fp8 and self._ple_scale is not None:
            out.append((gguf_name + ".scale", torch.tensor([self._ple_scale], dtype=torch.float32)))
        return out

    def _write_ple_shard(self, idx: int, shard: Tensor) -> None:

        rows = int(shard.shape[0])
        if idx != self.hparams["split_ngram_parts"] - 1 and rows != self._ple_rows_per_shard:
            raise ValueError(
                f"PLE shard {idx} has {rows} rows, expected {self._ple_rows_per_shard}; "
                "shards other than the last must be uniform for direct placement"
            )

        start = idx * self._ple_rows_per_shard
        # the shard is still lazy here; force it, since the point of this path
        # is that exactly one shard is resident at a time
        eager = LazyTorchTensor.to_eager(shard)
        if self._ple_keep_fp8:
            if eager.dtype != torch.float8_e4m3fn:
                raise ValueError(f"PLE shard {idx} is {eager.dtype}, expected FP8 like the other shards")
            eager = eager.contiguous().view(torch.uint8)
        else:
            eager = eager.to(torch.float32)
            if self._ple_scale is not None:
                eager = eager * self._ple_scale
            eager = eager.contiguous()
        self._ple_map[start:start + rows] = eager.numpy()
        del eager

    def _finish_ple_table(self, total_rows: int):

        self._ple_map.flush()
        del self._ple_map
        self._ple_map = None

        dtype = np.uint8 if self._ple_keep_fp8 else np.float32

        # trim the tail if the last shard came up short of a full stride
        want = total_rows * self._ple_row_dim * np.dtype(dtype).itemsize
        if self._ple_path.stat().st_size != want:
            with open(self._ple_path, "r+b") as f:
                f.truncate(want)

        raw = np.memmap(self._ple_path, dtype=dtype, mode="r+",
                        shape=(total_rows, self._ple_row_dim))
        return torch.from_numpy(np.asarray(raw))

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._ple_pending:
            raise ValueError(
                f"unprocessed PLE embedding shards: {sorted(self._ple_pending)}"
            )

    def write(self):
        try:
            super().write()
        finally:
            if self._ple_path is not None and self._ple_path.exists():
                self._ple_path.unlink()


@ModelBase.register("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration", "Qwen4ForConditionalGeneration")
@ModelBase.example("unsloth/Qwen3.8-Flash-Next")
class Qwen4ExpVisionModel(Qwen3VLVisionModel):
    """The vision tower is an unmodified Qwen3-VL ViT."""
