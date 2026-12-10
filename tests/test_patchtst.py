"""Tests for the patched transformer (deep_lst/models/patchtst, config model=patchtst).

Covered:
  forward
    - output shape and finite values for patch sizes 1, 3, 6 and both attention options, in
      train() and eval(), with gaps in the state window and with a fully missing window
    - the shortest experiment geometry: lookback 24, patch size 6 (4 history tokens)
  equivalence anchor
    - with patch size 1 and the weights of Transformer, PatchTST returns the output of Transformer
  patch layout
    - patch k holds the hours k*P .. k*P + P - 1 in order, the last patch ends at t-1
    - a window that is not a multiple of the patch size is refused
  attention
    - history tokens see the query token only under full attention
  configuration
    - model=patchtst composes, builds a PatchTST and packs like the other backbones
    - its default is pre-norm layers with a final LayerNorm; post-norm has no final norm
    - a lookback that is not a multiple of the patch size fails in validate_config
  objective and inference
    - one RolloutLoss call gives a finite loss and finite gradients
    - every parameter receives a gradient (DDP refuses unused parameters)
    - the inference rollout runs the model over all leads
"""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from test_rollout_loss import HORIZON, LOOKBACK, N_CONTEXT, N_FORCING, _batch, _loss, _StubModule

from deep_lst.dataset.collator import Collator
from deep_lst.inference import Forecast
from deep_lst.models.patchtst.model import PatchTST
from deep_lst.models.patchtst.tokenizer import PatchTokenizer
from deep_lst.models.transformer.model import Transformer
from deep_lst.utils.config import MODEL_CLASSES, build_model, get_model_class, split_views, validate_config

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"

N_INPUT = 8
N_PROGNOSTIC = 1
N_DIAGNOSTIC = 0
N_FORCING_CONTEXT = 4
WINDOW = 12  # divisible by the patch sizes 1, 3 and 6

CONFIG = {
    "d_model": 16,
    "n_heads": 2,
    "n_layers": 2,
    "dim_feedforward": 32,
    "dropout": 0.0,
    "activation": "gelu",
    "static_encoding": "integer",
}

# parameter name in Transformer -> parameter name in PatchTST, where they differ
RENAMED_PARAMETERS = {
    "tokenizer.window_projection.weight": "tokenizer.patch_projection.weight",
    "tokenizer.window_projection.bias": "tokenizer.patch_projection.bias",
    "positional_encoding.embedding.weight": "positional_embedding.weight",
}


def _model(patch_size, attention="causal", lookback=WINDOW, norm_first=False):
    torch.manual_seed(0)
    config = {**CONFIG, "attention": attention, "patch_size": patch_size, "norm_first": norm_first}
    model = PatchTST(N_PROGNOSTIC, N_DIAGNOSTIC, N_INPUT, N_FORCING_CONTEXT, lookback, config)
    return model.eval()


def _inputs(n=3, lookback=WINDOW):
    state = torch.randn(n, lookback, 1, 1, N_PROGNOSTIC)
    context = torch.randn(n, lookback, 1, 1, N_FORCING_CONTEXT)
    step = torch.randn(n, 1, 1, N_INPUT)
    return state, context, step


def _hidden(model, state, context, step):
    """Encoder output (N, K + 1, d_model), computed the way forward() does."""
    tokens = model.tokenizer(state, context, step)
    positions = torch.arange(tokens.shape[1])
    tokens = tokens + model.positional_embedding(positions)
    return model.encoder(tokens, mask=model.causal_mask)


def _compose(overrides):
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base="1.3"):
        composed = compose(config_name="train", overrides=overrides)
    return OmegaConf.to_container(composed, resolve=True)


# ── forward ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("patch_size", [1, 3, 6])
@pytest.mark.parametrize("attention", ["causal", "full"])
@pytest.mark.parametrize("training", [True, False])
def test_forward_is_finite_with_gaps_in_the_state_window(patch_size, attention, training):
    model = _model(patch_size, attention)
    model.train(training)
    generator = torch.Generator().manual_seed(1)
    state, context, step = _inputs(n=4)
    gaps = torch.rand(state.shape, generator=generator) < 0.4
    state[gaps] = float("nan")
    state[0] = float("nan")  # one sample without any observation in its window

    out = model(state, context, step)

    assert out.shape == (4, 1, 1, N_PROGNOSTIC + N_DIAGNOSTIC)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("training", [True, False])
def test_shortest_experiment_geometry(training):
    model = _model(patch_size=6, lookback=24)
    model.train(training)
    state, context, step = _inputs(lookback=24)
    state[1, :6] = float("nan")

    tokens = model.tokenizer(state, context, step)
    out = model(state, context, step)

    assert tokens.shape == (3, 4 + 1, CONFIG["d_model"])
    assert model.positional_embedding.num_embeddings == 5
    assert model.causal_mask.shape == (5, 5)
    assert out.shape == (3, 1, 1, N_PROGNOSTIC + N_DIAGNOSTIC)
    assert torch.isfinite(out).all()


def test_output_keeps_the_spatial_dimensions():
    model = _model(patch_size=3)
    state = torch.randn(2, WINDOW, 2, 3, N_PROGNOSTIC)
    context = torch.randn(2, WINDOW, 2, 3, N_FORCING_CONTEXT)
    step = torch.randn(2, 2, 3, N_INPUT)

    out = model(state, context, step)

    assert out.shape == (2, 2, 3, N_PROGNOSTIC + N_DIAGNOSTIC)


def test_name():
    assert _model(patch_size=6).name() == "patchtst"


# ── equivalence anchor ────────────────────────────────────────────────────────


@pytest.mark.parametrize("attention", ["causal", "full"])
def test_patch_size_one_equals_the_transformer(attention):
    torch.manual_seed(0)
    transformer_config = {**CONFIG, "attention": attention}
    transformer = Transformer(N_PROGNOSTIC, N_DIAGNOSTIC, N_INPUT, N_FORCING_CONTEXT, WINDOW, transformer_config)
    transformer.eval()
    patched = _model(patch_size=1, attention=attention)

    weights = {}
    for name, value in transformer.state_dict().items():
        weights[RENAMED_PARAMETERS.get(name, name)] = value
    patched.load_state_dict(weights, strict=True)

    state, context, step = _inputs(n=5)
    state[0, 2:5] = float("nan")
    with torch.no_grad():
        expected = transformer(state, context, step)
        out = patched(state, context, step)

    assert torch.allclose(out, expected, atol=1e-6)


# ── patch layout ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("patch_size", [1, 3, 6])
def test_patch_holds_consecutive_hours_and_the_last_patch_ends_the_window(patch_size):
    tokenizer = PatchTokenizer(N_FORCING_CONTEXT, N_PROGNOSTIC, N_INPUT, CONFIG["d_model"], patch_size)
    n_channels = 2 * N_PROGNOSTIC + N_FORCING_CONTEXT
    hours = torch.arange(WINDOW, dtype=torch.float32)
    # every channel of hour h holds h + channel / 10, so hour and channel can both be read back
    channel_offsets = torch.arange(n_channels, dtype=torch.float32) / 10
    hourly = hours.reshape(1, WINDOW, 1) + channel_offsets.reshape(1, 1, n_channels)

    patches = tokenizer.to_patches(hourly)

    n_patches = WINDOW // patch_size
    assert patches.shape == (1, n_patches, patch_size * n_channels)
    for k in range(n_patches):
        patch_hours = patches[0, k].reshape(patch_size, n_channels)
        expected_hours = torch.arange(k * patch_size, k * patch_size + patch_size, dtype=torch.float32)
        assert torch.equal(patch_hours[:, 0], expected_hours)
        assert torch.allclose(patch_hours, expected_hours.reshape(-1, 1) + channel_offsets)
    last_hour_of_last_patch = patches[0, -1].reshape(patch_size, n_channels)[-1, 0]
    assert last_hour_of_last_patch == WINDOW - 1  # hour t-1, the newest of the window


def test_hourly_channels_are_values_then_flags_then_forcings():
    tokenizer = PatchTokenizer(N_FORCING_CONTEXT, N_PROGNOSTIC, N_INPUT, CONFIG["d_model"], patch_size=3)
    state, context, _ = _inputs(n=2)
    state[0, 4] = float("nan")
    context[1, 7, 0, 0, 2] = float("nan")

    hourly = tokenizer.hourly_channels(state, context)

    assert hourly.shape == (2, WINDOW, 2 * N_PROGNOSTIC + N_FORCING_CONTEXT)
    assert hourly[0, 4, 0] == 0.0  # missing value
    assert hourly[0, 4, 1] == 0.0  # its flag
    assert hourly[0, 3, 0] == state[0, 3, 0, 0, 0]
    assert hourly[0, 3, 1] == 1.0
    assert torch.equal(hourly[0, :, 2:], context[0, :, 0, 0, :])
    assert hourly[1, 7, 2 + 2] == 0.0  # a missing forcing is filled with zero


def test_window_that_is_no_multiple_of_the_patch_size_is_refused():
    with pytest.raises(ValueError, match="patch_size"):
        _model(patch_size=6, lookback=170)

    model = _model(patch_size=6)
    state, context, step = _inputs(lookback=WINDOW - 1)
    with pytest.raises(ValueError, match="patch_size"):
        model(state, context, step)


# ── attention ─────────────────────────────────────────────────────────────────


def test_default_is_causal_over_the_patch_tokens():
    config = {**CONFIG, "patch_size": 3}
    model = PatchTST(N_PROGNOSTIC, N_DIAGNOSTIC, N_INPUT, N_FORCING_CONTEXT, WINDOW, config)
    n_tokens = WINDOW // 3 + 1
    assert model.causal_mask.shape == (n_tokens, n_tokens)
    assert "causal_mask" in model.state_dict()


def test_full_has_no_mask():
    model = _model(patch_size=3, attention="full")
    assert model.causal_mask is None
    assert "causal_mask" not in model.state_dict()


def test_unknown_attention_rejected():
    with pytest.raises(ValueError):
        _model(patch_size=3, attention="bidirectional")


@pytest.mark.parametrize("attention,history_sees_query", [("causal", False), ("full", True)])
def test_history_tokens_see_the_query_token_only_under_full_attention(attention, history_sees_query):
    """Perturbing the query (last) token changes the first patch token's hidden state under
    full attention and leaves it untouched under the causal mask."""
    model = _model(patch_size=3, attention=attention)
    state, context, step = _inputs()
    with torch.no_grad():
        hidden = _hidden(model, state, context, step)
        hidden_perturbed = _hidden(model, state, context, step + 1.0)
    first_token_changed = not torch.allclose(hidden[:, 0], hidden_perturbed[:, 0])
    assert first_token_changed == history_sees_query


@pytest.mark.parametrize("attention,early_sees_late", [("causal", False), ("full", True)])
def test_a_patch_token_sees_later_patches_only_under_full_attention(attention, early_sees_late):
    model = _model(patch_size=3, attention=attention)
    state, context, step = _inputs()
    later_state = state.clone()
    later_state[:, -3:] += 1.0  # the last patch only
    with torch.no_grad():
        hidden = _hidden(model, state, context, step)
        hidden_perturbed = _hidden(model, later_state, context, step)
    first_token_changed = not torch.allclose(hidden[:, 0], hidden_perturbed[:, 0])
    assert first_token_changed == early_sees_late


# ── configuration ─────────────────────────────────────────────────────────────


def test_model_option_composes_and_builds_a_patchtst():
    config = _compose(["model=patchtst", "objective=rollout", "loss=smoothl1", "horizon=h24", "data=full"])
    validate_config(config)

    train_view = split_views(config)["train"]
    model = build_model(config, train_view, config["window"]["lookback"])

    assert MODEL_CLASSES["patchtst"] == "PatchTST"
    assert get_model_class("patchtst") is PatchTST
    assert isinstance(model, PatchTST)
    assert config["model"]["patch_size"] == 6
    n_tokens = config["window"]["lookback"] // 6 + 1
    assert model.positional_embedding.num_embeddings == n_tokens


def test_model_option_has_the_keys_of_the_transformer_option():
    patched = _compose(["model=patchtst"])["model"]
    transformer = _compose(["model=transformer"])["model"]

    assert set(patched) == set(transformer) | {"patch_size"}
    for key, value in transformer.items():
        if key not in ("name", "norm_first"):
            assert patched[key] == value, key
    assert patched["norm_first"] is True
    assert transformer["norm_first"] is False


def test_pre_norm_layers_end_in_one_layer_norm_and_train():
    config = _compose(["model=patchtst", "objective=rollout", "loss=smoothl1", "horizon=h24", "data=full"])
    train_view = split_views(config)["train"]
    model = build_model(config, train_view, config["window"]["lookback"])
    assert all(layer.norm_first for layer in model.encoder.layers)
    assert isinstance(model.encoder.norm, torch.nn.LayerNorm)

    small = _model(patch_size=6, lookback=24, norm_first=True)
    small.train()
    state, context, step = _inputs(lookback=24)
    state[1, :6] = float("nan")
    out = small(state, context, step)
    out.square().mean().backward()

    assert torch.isfinite(out).all()
    unused = [name for name, parameter in small.named_parameters() if parameter.grad is None]
    assert unused == []


def test_post_norm_has_no_final_norm():
    assert _model(patch_size=6).encoder.norm is None


def test_collator_packs_for_patchtst_like_for_the_other_backbones():
    collator = Collator("patchtst", packing_keys=None)
    assert collator._collate == collator.pack


@pytest.mark.parametrize("lookback", [24, 168, 336, 720])
def test_experiment_lookbacks_pass_the_validation(lookback):
    validate_config(_compose(["model=patchtst", f"window.lookback={lookback}"]))


def test_lookback_that_is_no_multiple_of_the_patch_size_fails_the_validation():
    config = _compose(["model=patchtst", "window.lookback=170", "model.patch_size=6"])
    with pytest.raises(ValueError, match="patch_size"):
        validate_config(config)

    validate_config(_compose(["model=transformer", "window.lookback=170"]))  # no patches, no rule


# ── objective ─────────────────────────────────────────────────────────────────


def _objective_model():
    """A PatchTST with the sizes of the batches of tests/test_rollout_loss.py."""
    torch.manual_seed(0)
    config = {**CONFIG, "attention": "causal", "patch_size": 2}
    return PatchTST(N_PROGNOSTIC, N_DIAGNOSTIC, N_FORCING, N_CONTEXT, LOOKBACK, config)


def test_rollout_loss_is_finite_and_backpropagates():
    model = _objective_model()
    module = _StubModule(model)
    batch = _batch(n_states=1)

    total = _loss(prognostic_keys=[("seviri", "LST")])(module, batch, stage="train")
    total.backward()

    assert total.ndim == 0
    assert torch.isfinite(total)
    assert module.logged["train_loss_rollout"] > 0.0
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter.grad).all(), name
    assert HORIZON == 2  # the rollout ran over more than one lead


def test_every_parameter_receives_a_gradient():
    model = _objective_model()
    module = _StubModule(model)

    total = _loss(prognostic_keys=[("seviri", "LST")])(module, _batch(n_states=1), stage="train")
    total.backward()

    without_gradient = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert without_gradient == []


def test_inference_rollout_runs_over_all_leads():
    model = _objective_model().eval()
    module = _StubModule(model)
    inference_horizon = 5
    tensors = _batch(n_states=1, horizon=inference_horizon)
    tensors["y_prog"][0, LOOKBACK + 1] = 1.0  # the fixture hides this target; the forecast does not need it
    batch = TensorDict(tensors, batch_size=[tensors["y_prog"].shape[0]])
    td_keys = {"prognostic_keys": [("seviri", "LST")], "diagnostic_keys": []}

    rollout = Forecast._predict_rollout(
        module, torch.device("cpu"), [batch], td_keys, lookback=LOOKBACK, horizon=inference_horizon
    )
    predictions, observations, filled = next(rollout)

    assert predictions["LST"].shape == (batch.batch_size[0], inference_horizon + 1)
    assert observations["LST"].shape == predictions["LST"].shape
    assert torch.isfinite(torch.as_tensor(predictions["LST"])).all()
    assert not filled["LST"].any()
