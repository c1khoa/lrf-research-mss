"""LRF checks (port of proposal/Newpaper/lrf/test_model.py) + equality with the old implementation.
Run from the project root: python -m pytest tests -q
"""
import importlib.util, os, sys

import pytest, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from models import build  # noqa: E402
from utils.config import load_run_config  # noqa: E402

OLD = os.path.join(ROOT, "..", "proposal", "Newpaper", "lrf", "model.py")


def make(*sets, model="lrf"):
    torch.manual_seed(0)
    return build(load_run_config(["musdb", "train", model], list(sets))).eval()


def chunks(m, x, sizes):
    st, ys = None, []
    for c in torch.split(x, [m.hop * s for s in sizes], dim=1):
        y, st = m(c, st)
        ys.append(y)
    return torch.cat(ys, -1)


@pytest.fixture(scope="module")
def x():
    torch.manual_seed(1)
    return torch.randn(2, 128 * 40) * 0.1


def test_configs_a3_a4():
    a4, a3 = make(), make(model="lrf_fixed")
    assert a4.liquid and not a3.liquid
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(a4) == n(a3)                                  # same size: only the tau update is switched off
    assert a4.S == 4 and a4.hop == 128 and a4.delay == 64
    two = make("dataloader.targets=[vocals, accompaniment]")
    assert n(two) == 37504                                 # the 2-source size reported in docs/00


@pytest.mark.skipif(not os.path.exists(OLD), reason="old implementation not available")
@pytest.mark.parametrize("liquid", [True, False])
def test_matches_old_implementation(x, liquid):
    spec = importlib.util.spec_from_file_location("old_lrf", OLD)
    old_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_mod)
    new = make("dataloader.targets=[vocals, accompaniment]", f"model.liquid={str(liquid).lower()}")
    old = old_mod.LRF(liquid=liquid).eval()
    torch.manual_seed(2)
    for p in new.parameters():                             # random weights, so the controller matters
        torch.nn.init.normal_(p, std=0.3)
    old.load_state_dict(new.state_dict())
    with torch.no_grad():
        assert torch.allclose(new(x)[0], old(x)[0], atol=1e-6)


def test_streaming_equals_offline(x):
    m = make()
    with torch.no_grad():
        assert torch.allclose(chunks(m, x, [3, 7, 1, 29]), m(x)[0], atol=1e-4)


def test_causal(x):
    m = make()
    x2 = x.clone()
    x2[:, 20 * m.hop:] += 1.0
    with torch.no_grad():
        y, y2 = m(x)[0], m(x2)[0]
    assert torch.allclose(y2[..., :20 * m.hop], y[..., :20 * m.hop], atol=1e-6)


def test_stable_with_wild_tau():
    m = make()
    torch.nn.init.normal_(m.dtau.weight, std=3.0)
    with torch.no_grad():
        y, _, tr = m(torch.randn(1, m.hop * 200) * 10, trace=True)
    assert torch.isfinite(y).all()
    tau = tr["tau_ms"]["values"] / 1000
    assert (torch.exp(-1 / (tau * m.fs)) < 1).all()   # poles inside the unit circle


def test_sources_sum_to_bank_output(x):
    m = make()
    with torch.no_grad():
        m.mask.weight.normal_()
        y = m(x)[0]
        m.mask.weight.zero_(); m.mask.bias.zero_()
        uniform = m(x)[0]                                   # each source = bank / S
    assert torch.allclose(y.sum(1), uniform.sum(1), atol=1e-4)


def test_block_recurrence_equals_naive_loop():
    m = make("model.K=8", "model.hop=16", "model.liquid=false", "model.order=3", "model.delay=8")
    xs = torch.randn(1, 16 * 5)
    with torch.no_grad():
        yb = m(xs)[0]
    a = torch.exp(torch.complex(-1 / (m.logtau0.exp() * m.fs), m.omega))
    z, bands = torch.zeros(3, 8, dtype=torch.complex64), []
    for v in xs[0]:
        u = v
        for i in range(3):
            z[i] = a * z[i] + (1 - a.abs()) * u
            u = z[i]
        w = m.ph * u
        bands.append(m.g_re.detach() * w.real - m.g_im.detach() * w.imag)
    bands = torch.stack(bands, 1)
    ref = sum(torch.nn.functional.pad(bands[k], (8 - int(m.idx[k, 0]), 0))[:xs.shape[1]] for k in range(8))
    assert torch.allclose(yb.sum(1)[0], ref, atol=1e-4)


def test_bank_reconstructs_at_init():
    m = make()
    x = torch.randn(1, m.hop * 100)
    with torch.no_grad():
        y = m(x)[0].sum(1)[0, m.delay:]
    ref = x[0, :y.shape[0]]
    sdr = 10 * torch.log10(ref.square().sum() / (ref - y).square().sum())
    assert sdr > 10, f"bank reconstruction {sdr:.1f} dB"


def test_smooth_masks(x):
    m = make("model.smooth=true")
    with torch.no_grad():
        m.mask.weight.normal_()
        yf = m(x)[0]
        assert torch.allclose(chunks(m, x, [3, 7, 1, 29]), yf, atol=1e-4)
        m.smooth = False
        yh = m(x)[0]
    assert torch.allclose(yf.sum(1), yh.sum(1), atol=1e-4) and not torch.allclose(yf, yh, atol=1e-4)


def test_ifeat_streaming_causal_and_finite_on_silence(x):
    m = make("model.ifeat=true")
    x2 = x.clone()
    x2[:, 20 * m.hop:] += 1.0
    with torch.no_grad():
        yf = m(x)[0]
        assert torch.allclose(chunks(m, x, [3, 7, 1, 29]), yf, atol=1e-4)
        assert torch.allclose(m(x2)[0][..., :20 * m.hop], yf[..., :20 * m.hop], atol=1e-6)
    xz = torch.zeros(1, m.hop * 8, requires_grad=True)
    m(xz)[0].square().sum().backward()
    assert torch.isfinite(xz.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_cost_and_trace(x):
    """macs_per_second counts the tau head only with `liquid`; trace gives one tau per block and band."""
    a4, a3 = make(), make("model.liquid=false")
    assert a4.macs_per_second() - a3.macs_per_second() == pytest.approx(a4.fs / a4.hop * a4.nh * a4.K)
    with torch.no_grad():
        y, _, tr = a4(x, trace=True)
    assert torch.equal(y, a4(x)[0])                                  # tracing does not change the output
    tr = tr["tau_ms"]
    assert tr["values"].shape == (x.shape[0], x.shape[-1] // a4.hop, a4.K) and tr["freqs"].shape == (a4.K,)
    assert tr["frame_rate"] == a4.fs / a4.hop and (tr["values"] > 0).all()
    assert torch.allclose(tr["values"][:, 0], tr["base"].expand(x.shape[0], -1))   # block 0 runs at tau0
