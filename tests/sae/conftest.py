"""Tiny Alpha and Beta backbones shared by the SAE tests."""

import pytest


@pytest.fixture
def tiny_alpha():
    from riboloop.configuration_riboloop import RiboLoopConfig
    from riboloop.modeling_riboloop import RiboLoopModel

    config = RiboLoopConfig(
        hidden_size=16,
        num_attention_heads=2,
        ffn_dim=32,
        time_embed_dim=8,
        gate_mlp_hidden=8,
        max_position_embeddings=64,
        k_min=2,
        k_max=4,
        inference_k=3,
    )
    return RiboLoopModel(config).eval()


@pytest.fixture
def tiny_beta():
    from riboloop.modeling_fixed_sandwich import FixedSandwichConfig, FixedSandwichModel

    config = FixedSandwichConfig(
        hidden_size=16, num_attention_heads=2, ffn_dim=24, num_recurrent_layers=6, max_position_embeddings=64
    )
    return FixedSandwichModel(config).eval()
