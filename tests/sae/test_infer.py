"""The shared backbone reader: SAE sites, loop depths, readout checks and length batches."""

import json

import numpy as np
import pytest
import torch
from riboloop.tokenization_riboloop import RiboLoopTokenizer

from riboloop_sae.infer_sae import activations, length_batches, load_sae, load_saes, site_activations


def test_activations_follow_the_saved_site_and_loop_depth(tiny_alpha, tiny_beta):
    tokenizer = RiboLoopTokenizer()
    sequence = "GGUUGGCGUAGG"
    alpha = {"site": "final", "hook_module": "emb_layer_norm_after", "architecture": "alpha"}
    x, depth = activations(tiny_alpha, tokenizer, alpha, sequence)
    batch = tokenizer(sequence, return_tensors="pt")
    with torch.inference_mode():
        expected = tiny_alpha(batch["input_ids"], batch["attention_mask"], k=3).last_hidden_state[0, 1:-1]
    assert depth == 3 and x.shape == (len(sequence), 16)
    torch.testing.assert_close(x, expected.float(), rtol=0, atol=0)
    shallow, depth = activations(tiny_alpha, tokenizer, alpha, sequence, loop_depth=2)
    assert depth == 2 and not torch.equal(shallow, x)

    coda = {"site": "coda", "hook_module": "final_norm", "architecture": "beta"}
    x, depth = activations(tiny_beta, tokenizer, coda, sequence)
    with torch.inference_mode():
        expected = tiny_beta(batch["input_ids"], batch["attention_mask"]).last_hidden_state[0, 1:-1]
    assert depth is None
    torch.testing.assert_close(x, expected.float(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="only to SAEs trained on Alpha"):
        activations(tiny_beta, tokenizer, {**coda, "site": "core", "hook_module": "core.5"}, sequence, loop_depth=2)


def test_site_activations_read_every_site_in_one_forward(tiny_beta):
    tokenizer = RiboLoopTokenizer()
    sequences = ["GGUUGGCGUAGG", "ACG", "UUUACGAUC"]
    configs = {
        "core": {"site": "core", "hook_module": "core.5", "architecture": "beta"},
        "coda": {"site": "coda", "hook_module": "final_norm", "architecture": "beta"},
    }
    configs["prelude"] = {"site": "prelude", "hook_module": "prelude.0", "architecture": "beta"}
    for i in range(1, 5):
        configs[f"t{i}"] = {"site": f"t{i}", "hook_module": "core.5", "hook_occurrence": i, "architecture": "beta"}
    forward = site_activations(tiny_beta, tokenizer, configs, sequences)
    assert (
        forward.calls == {"core": 5, "coda": 1, "prelude": 1, **dict.fromkeys(("t1", "t2", "t3", "t4"), 5)}
        and forward.loop_depth is None
    )
    assert forward.valid.sum(1).tolist() == [len(sequence) for sequence in sequences]
    for i, sequence in enumerate(sequences):
        alone = site_activations(tiny_beta, tokenizer, configs, [sequence])
        for site in configs:
            torch.testing.assert_close(
                forward.states[site][i, forward.valid[i]], alone.states[site][0, alone.valid[0]], rtol=1e-5, atol=1e-5
            )


def test_site_activations_refuse_a_wrong_readout(tiny_alpha, tiny_beta):
    tokenizer = RiboLoopTokenizer()
    wrong_coda = {"site": "coda", "hook_module": "core.5", "architecture": "beta"}
    with pytest.raises(ValueError, match="expected 1 calls"):
        site_activations(tiny_beta, tokenizer, {"coda": wrong_coda}, ["ACGU"])
    wrong_core = {"site": "core", "hook_module": "final_norm", "architecture": "beta"}
    with pytest.raises(ValueError, match="expected 5 calls"):
        site_activations(tiny_beta, tokenizer, {"core": wrong_core}, ["ACGU"])
    mixed = {
        "final": {"site": "final", "hook_module": "emb_layer_norm_after", "architecture": "alpha"},
        "coda": {"site": "coda", "hook_module": "final_norm", "architecture": "beta"},
    }
    with pytest.raises(ValueError, match="share a backbone"):
        site_activations(tiny_alpha, tokenizer, mixed, ["ACGU"])
    first_call = {"site": "core", "hook_module": "core.5", "hook_occurrence": "first"}
    with pytest.raises(ValueError, match="last call"):
        site_activations(tiny_beta, tokenizer, {"core": first_call}, ["ACGU"])
    with pytest.raises(ValueError, match="site and hook_module"):
        site_activations(tiny_beta, tokenizer, {"coda": {"hook_module": "final_norm"}}, ["ACGU"])
    with pytest.raises(ValueError, match="at least one"):
        site_activations(tiny_beta, tokenizer, {"coda": wrong_coda}, [])


def test_site_activations_remove_their_hooks_when_a_module_is_missing(tiny_beta):
    configs = {
        "coda": {"site": "coda", "hook_module": "final_norm"},
        "core": {"site": "core", "hook_module": "no_such_module"},
    }
    with pytest.raises(AttributeError):
        site_activations(tiny_beta, RiboLoopTokenizer(), configs, ["ACGU"])
    assert not tiny_beta.final_norm._forward_hooks


def test_load_saes_keys_by_site_and_refuses_mixed_backbones(tmp_path):
    from safetensors.torch import save_file

    def export(name, site, backbone):
        directory = tmp_path / name
        directory.mkdir()
        save_file({"W_enc": torch.zeros(2, 4)}, str(directory / "model.safetensors"))
        config = {"site": site, "hook_module": "final_norm", "backbone": {"model": backbone, "revision": "r"}}
        (directory / "config.json").write_text(json.dumps(config))
        return directory

    core, coda = export("core", "core", "fm"), export("coda", "coda", "fm")
    assert list(load_saes([core, coda])) == ["core", "coda"]
    with pytest.raises(ValueError, match="second SAE"):
        load_saes([core, export("core2", "core", "fm")])
    with pytest.raises(ValueError, match="same backbone"):
        load_saes([core, export("other", "coda", "other-fm")])


def test_load_sae_uses_the_same_hub_revision_for_config_and_weights(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    (tmp_path / "config.json").write_text('{"site": "t2"}')
    save_file({"W_enc": torch.ones(2, 4)}, str(tmp_path / "model.safetensors"))
    requests = []

    def download(repo, filename, revision=None):
        requests.append((repo, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr("riboloop_sae.infer_sae.hf_hub_download", download)
    config, weights = load_sae("example/sae", revision="release")
    assert config["site"] == "t2" and torch.equal(weights["W_enc"], torch.ones(2, 4))
    assert requests == [
        ("example/sae", "config.json", "release"),
        ("example/sae", "model.safetensors", "release"),
    ]


def test_length_batches_respect_the_padded_token_budget():
    lengths = np.array([20, 4, 12, 8, 4, 100])
    batches = [batch.tolist() for batch in length_batches(lengths, 48)]
    assert [i for batch in batches for i in batch] == np.argsort(lengths, kind="stable").tolist()
    assert all(len(batch) == 1 or (lengths[batch].max() + 2) * len(batch) <= 48 for batch in batches)
    assert batches[-1] == [5]  # longer than the budget: a batch of its own
    capped = [batch.tolist() for batch in length_batches(lengths, 10_000, order=[1, 4, 3, 2, 0], max_size=2)]
    assert capped == [[1, 4], [3, 2], [0]]


def test_batches_fill_the_padded_budget_in_order():
    lengths = np.array([5, 1, 9, 3, 3, 7])
    order = np.argsort(lengths, kind="stable")  # 1, 3, 4, 0, 5, 2; padded 3, 5, 5, 7, 9, 11
    assert [b.tolist() for b in length_batches(lengths, 20, order)] == [[1, 3, 4], [0, 5], [2]]
    assert [b.tolist() for b in length_batches(np.array([50, 4]), 20, np.array([1, 0]))] == [[1], [0]]
    rng = np.random.default_rng(0)
    for _ in range(20):
        lengths = rng.integers(1, 40, 30)
        order = rng.permutation(30)
        budget = int(rng.integers(10, 120))
        got = list(length_batches(lengths, budget, order))
        assert np.concatenate(got).tolist() == order.tolist()
        start = 0
        for b in got:
            start += len(b)
            padded = (lengths[b].max() + 2) * len(b)
            assert len(b) == 1 or padded <= budget
            if start < len(order):  # maximal: one more window would not fit
                assert (max(lengths[b].max(), lengths[order[start]]) + 2) * (len(b) + 1) > budget
