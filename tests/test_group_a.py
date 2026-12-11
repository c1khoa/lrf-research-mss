"""Group-A models other than LRF A3 / A4 (docs/00 section 2): A1 stft_erb_gru, A2 gammatone_gru, A5 lrf_if,
A6 convtasnet_tiny, AB1 lrf_static. Same checks as tests/test_lrf.py: streaming = offline, causal, finite.
Run from the project root: python -m pytest tests -q
"""
import os, sys

import pytest, torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from evaluation.complexity import model_info  # noqa: E402
from models import build, estimates  # noqa: E402
from utils.config import load_run_config  # noqa: E402

GROUP_A = ["stft_erb_gru", "stft_erb_gru_w256", "gammatone_gru", "lrf_fixed", "lrf_static", "lrf", "lrf_if",
           "convtasnet_tiny"]


def make(model, *sets):
    torch.manual_seed(0)
    return build(load_run_config(["musdb", "train", model], list(sets))).eval()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def chunks(m, x, sizes):
    st, ys = None, []
    for c in torch.split(x, [m.hop * s for s in sizes], dim=1):
        y, st = m(c, st)[:2]
        ys.append(y)
    return torch.cat(ys, -1)


@pytest.mark.parametrize("name", GROUP_A)
def test_streaming_causal_and_cost(name):
    m = make(name)
    for p in m.parameters():                             # random weights, so every path matters
        torch.nn.init.normal_(p, std=0.3)
    torch.manual_seed(1)
    x = torch.randn(2, m.hop * 60) * 0.1
    x2 = x.clone()
    x2[:, 30 * m.hop:] += 1.0
    with torch.no_grad():
        y = m(x)[0]
        assert y.shape == (2, 4, x.shape[-1]) and torch.isfinite(y).all()
        assert torch.allclose(chunks(m, x, [7, 1, 30, 22]), y, atol=1e-4)
        assert torch.allclose(m(x2)[0][..., :30 * m.hop], y[..., :30 * m.hop], atol=1e-6)
    info = model_info(m, 16000, torch.device("cpu"))
    assert info["mmac_per_s"] > 0 and info["state_kb"] > 0 and 30_000 < info["params"] < 55_000


@pytest.mark.parametrize("name", GROUP_A)
def test_finite_gradients_on_silence(name):
    m = make(name).train()
    x = torch.zeros(2, m.hop * 16, requires_grad=True)
    estimates(m(x)).square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_latency_matches_lrf():
    """A1 (win 192, hop 96) has LRF's 12 ms latency; the w256 variant has LRF's 8 ms control rate."""
    lrf, a1, w256 = make("lrf"), make("stft_erb_gru"), make("stft_erb_gru_w256")
    assert a1.hop + a1.delay == lrf.hop + lrf.delay == 192
    assert w256.hop == lrf.hop == 128 and w256.delay == 128


def test_stft_sources_sum_to_delayed_input():
    """Window and band gains both partition unity: the sources sum to the input, `delay` samples late."""
    m = make("stft_erb_gru")
    torch.nn.init.normal_(m.mask.weight, std=1.0)
    x = torch.randn(1, m.hop * 50)
    with torch.no_grad():
        y = m(x)[0].sum(1)[0]
    assert torch.allclose(y[m.delay:], x[0, :-m.delay], atol=1e-5)
    assert torch.allclose(m.Wsyn.sum(1), torch.ones(m.nb)) and torch.allclose(m.A.sum(1), torch.ones(m.K))


def test_stft_gru_chunks_equal_one_pass():
    """Long tracks run the GRU block by block (cuDNN limit); the output must not change."""
    m = make("stft_erb_gru")
    torch.nn.init.normal_(m.mask.weight, std=1.0)
    x = torch.randn(1, m.hop * 50)
    with torch.no_grad():
        one = m(x)[0]
        m.GRU_CHUNK = 7                                                 # 50 frames -> 8 blocks, last one short
        assert torch.allclose(m(x)[0], one, atol=1e-6)


def test_stft_trace():
    m = make("stft_erb_gru")
    x = torch.randn(1, m.hop * 20)
    with torch.no_grad():
        y, _, tr = m(x, trace=True)
    assert torch.equal(y, m(x)[0])
    g = tr["gain_vocals"]
    assert g["values"].shape == (1, 20, m.K) and g["freqs"].shape == (m.K,) and g["frame_rate"] == 16000 / m.hop


def test_gammatone_gru_is_lrf_fixed_with_a_gru():
    a2, a3 = make("gammatone_gru"), make("lrf_fixed")
    assert isinstance(a2.ctrl, torch.nn.GRUCell) and not a2.liquid
    assert {k: v.shape for k, v in a2.state_dict().items() if not k.startswith("ctrl.")} == \
           {k: v.shape for k, v in a3.state_dict().items() if not k.startswith("ctrl.")}
    assert abs(n_params(a2) - n_params(a3)) < 100                     # GRU 3 (nin + nh + 2) nh vs CfC


def test_a1_and_a2_share_the_controller():
    """Q1 changes only the front end: same bands, same hidden size and the same GRU + mask head."""
    a1, a2 = make("stft_erb_gru"), make("gammatone_gru")
    assert a1.K == a2.K and a1.nh == a2.nh
    used_a2 = n_params(a2) - n_params(a2.dtau) - a2.g_re.numel() - a2.g_im.numel()   # dtau unused without liquid
    assert n_params(a1) == used_a2


def test_static_tau_is_learned_but_constant():
    m = make("lrf_static").train()
    assert isinstance(m.logtau0, torch.nn.Parameter) and not m.liquid
    x = torch.randn(1, m.hop * 10)
    estimates(m(x)).square().sum().backward()
    assert m.logtau0.grad is not None and m.logtau0.grad.abs().sum() > 0
    with torch.no_grad():
        tau = m(x, trace=True)[2]["tau_ms"]["values"][0]
    assert torch.allclose(tau, tau[:1].expand_as(tau))                # one value per band, the same every block
    assert not isinstance(make("lrf_fixed").logtau0, torch.nn.Parameter)


def test_lrf_if_config_equals_set():
    a, b = make("lrf_if"), make("lrf", "model.ifeat=true")
    assert a.ifeat and n_params(a) == n_params(b)


def test_convtasnet_receptive_field():
    m = make("convtasnet_tiny")
    rf = m.receptive_field()
    assert rf == 16 + 8 * 2 * 2 * 15                                  # L + L/2 R (P-1)(2^X - 1)
    x = torch.randn(1, m.hop * 200)
    x2 = x.clone()
    x2[:, :m.hop * 10] += 1.0                                         # change only the first 10 hops
    with torch.no_grad():
        y, y2 = m(x)[0], m(x2)[0]
    far = 10 * m.hop + rf + m.delay                                   # beyond the receptive field
    # cLN keeps running statistics of the whole past, so far outputs still change a little, but not the convs
    assert (y2 - y)[..., far:].abs().max() < (y2 - y)[..., :far].abs().max()


def test_unknown_options_fail():
    with pytest.raises(ValueError, match="ctrl"):
        make("lrf", "model.ctrl=lstm")
    with pytest.raises(ValueError, match="mask_act"):
        make("convtasnet_tiny", "model.mask_act=tanh")
