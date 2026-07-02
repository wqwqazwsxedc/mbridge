# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

from mbridge.utils.hf_config import get_hf_rope_scaling, get_hf_rope_theta

from ..core import LLMBridge, register_model
from ..core.bridge import Bridge, register_model
from megatron.core.activations import XIELU
from megatron.core.transformer.attention import AttnMaskType
import torch
from megatron.core.transformer.enums import AttnBackend


@register_model("apertus")
class ApertusBridge(LLMBridge):
    """
    Bridge implementation for LLaMA2 models.

    This class extends LLMBridge to provide specific configurations and
    optimizations for LLaMA2 models, handling the conversion between
    Hugging Face LLaMA2 format and Megatron-Core.
    """

    _DIRECT_MAPPING = {
        "embedding.word_embeddings.weight": "model.embed_tokens.weight",
        "decoder.final_layernorm.weight": "model.norm.weight",
        "output_layer.weight": "lm_head.weight",
        # "output_layer.weight": "model.embed_tokens.weight",
    }
    _ATTENTION_MAPPING = {
        # "input_layernorm.weight": [
        #     "model.layers.{layer_number}.attention_layernorm.weight"
        # ],

        "self_attention.linear_proj.weight": [
            "model.layers.{layer_number}.self_attn.o_proj.weight"
        ],
        "self_attention.linear_qkv.layer_norm_weight": [
            "model.layers.{layer_number}.attention_layernorm.weight"
        ],
        "self_attention.q_layernorm.weight": [
            "model.layers.{layer_number}.self_attn.q_norm.weight"
        ],
        "self_attention.k_layernorm.weight": [
            "model.layers.{layer_number}.self_attn.k_norm.weight"
        ],
        "self_attention.linear_qkv.weight": [
            "model.layers.{layer_number}.self_attn.q_proj.weight",
            "model.layers.{layer_number}.self_attn.k_proj.weight",
            "model.layers.{layer_number}.self_attn.v_proj.weight",
        ],
        # "self_attention.linear_qkv.bias": [
        #     "model.layers.{layer_number}.self_attn.q_proj.bias",
        #     "model.layers.{layer_number}.self_attn.k_proj.bias",
        #     "model.layers.{layer_number}.self_attn.v_proj.bias",
        # ],
    }
    _MLP_MAPPING = {
        "pre_mlp_layernorm.weight": [
            "model.layers.{layer_number}.feedforward_layernorm.weight"
        ],
        "mlp.linear_fc1.layer_norm_weight": [
            "model.layers.{layer_number}.feedforward_layernorm.weight"
        ],
        "mlp.linear_fc1.weight": [
            "model.layers.{layer_number}.mlp.up_proj.weight",
        ],
        "mlp.linear_fc2.weight": ["model.layers.{layer_number}.mlp.down_proj.weight"],
        "mlp.activation_func.alpha_p": ["model.layers.{layer_number}.mlp.act_fn.alpha_p"],
        "mlp.activation_func.alpha_n": ["model.layers.{layer_number}.mlp.act_fn.alpha_n"],
        "mlp.activation_func.beta": ["model.layers.{layer_number}.mlp.act_fn.beta"],
        "mlp.activation_func.eps": ["model.layers.{layer_number}.mlp.act_fn.eps"]
    }

    
    def _build_base_config(self, text_config_key=None, **kwargs):
        """
        Build the base configuration for the model.

        Args:
            **kwargs: Additional configuration overrides

        Returns:
            TransformerConfig: The constructed transformer configuration
        """
        if text_config_key is None:
            hf_config = self.hf_config
        else:
            assert hasattr(self.hf_config, text_config_key)
            hf_config = getattr(self.hf_config, text_config_key)
        dtype = self.dtype
        overlap_p2p_comm = self.mpu.vpp_size is not None and self.mpu.pp_size > 1
        batch_p2p_comm = False

        base_config = {
            # Activation and normalization
            "activation_func": XIELU,
            "normalization": "RMSNorm",
            "gated_linear_unit": False,
            # norm
            "layernorm_epsilon": hf_config.rms_norm_eps,
            "qk_layernorm": True,
            # Data types
            "pipeline_dtype": dtype,
            "params_dtype": dtype,
            "bf16": dtype is torch.bfloat16,
            # Parallel configuration
            "tensor_model_parallel_size": self.mpu.tp_size,
            "pipeline_model_parallel_size": self.mpu.pp_size,
            "expert_model_parallel_size": self.mpu.ep_size,
            "expert_tensor_parallel_size": self.mpu.etp_size,
            "virtual_pipeline_model_parallel_size": self.mpu.vpp_size,
            "context_parallel_size": self.mpu.cp_size,
            "sequence_parallel": self.mpu.tp_size > 1,
            # Common settings
            "variable_seq_lengths": True,
            "masked_softmax_fusion": True,
            "moe_token_dispatcher_type": "alltoall",
            "add_bias_linear": False,
            "add_qkv_bias": False,
            "use_cpu_initialization": False,
            "overlap_p2p_comm": overlap_p2p_comm,
            "batch_p2p_comm": batch_p2p_comm,
            "num_query_groups": self.hf_config.num_key_value_heads,
            "attention_backend": AttnBackend.flash
        }
        # Model architecture parameters
        config_mapped = {}
        for mcore_key, hf_key in self._CONFIG_MAPPING.items():
            if isinstance(hf_key, tuple):
                hf_key, default_val = hf_key
                config_mapped[mcore_key] = getattr(hf_config, hf_key, default_val)
            else:
                config_mapped[mcore_key] = getattr(hf_config, hf_key)
        base_config.update(config_mapped)

        # Update with any provided overrides
        base_config.update(kwargs)
        base_config.update(self.extra_args)

        if "attention_backend" in base_config:

            if isinstance(base_config["attention_backend"], str):
                base_config["attention_backend"] = AttnBackend[
                    base_config["attention_backend"]
                ]

        result =  self.TransformerConfigClass(**base_config)
        return result


    def _build_config(self):
        """
        Build the configuration for LLaMA2 models.

        Configures LLaMA2-specific parameters such as attention bias settings.

        Returns:
            TransformerConfig: Configuration object for LLaMA2 models
        """
        qkv_bias = getattr(self.hf_config, "attention_bias", False)
        return self._build_base_config(add_qkv_bias=qkv_bias)

    def _get_gptmodel_args(self) -> dict:
        """
        Get GPT model arguments specific to LLaMA2.

        Handles LLaMA2-specific configurations such as RoPE scaling
        for extended context length models.

        Returns:
            dict: Dictionary of arguments for GPTModel initialization
        """
        rope_scaling = get_hf_rope_scaling(self.hf_config)
        ret = dict(
            vocab_size=self.hf_config.vocab_size,
            max_sequence_length=self.hf_config.max_position_embeddings,
            position_embedding_type="rope",
            rotary_base=get_hf_rope_theta(self.hf_config),
            rope_scaling=True,
            rope_scaling_factor=rope_scaling["factor"] if rope_scaling else 8.0, # doesn't really matter if rope scaling is false
            rotary_percent=1.0,
        )
        return ret

