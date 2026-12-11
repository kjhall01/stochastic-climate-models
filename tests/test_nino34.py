import numpy as np
import pytest
import torch
import xarray as xr

from asnn.nino34 import fit_nino34_distribution, nino34_weights, observed_index, wasserstein_1d
from asnn.nscm import Field, NSCMConfig, NeuralStochasticClimateModel


def test_wasserstein_unequal_sample_counts_and_gradient():
    x = torch.tensor([4., 1.], requires_grad=True)
    y = torch.tensor([0., 2., 3.])
    # Six equal-mass intervals have absolute differences [1, 1, 1, 2, 1, 1].
    loss = wasserstein_1d(x, y)
    torch.testing.assert_close(loss, torch.tensor(7 / 6))
    loss.backward()
    torch.testing.assert_close(x.grad, torch.tensor([1 / 2, 1 / 6]))
    assert wasserstein_1d(y, y.flip(0)).item() == 0


def monthly_sst():
    time = np.arange("2009-01", "2016-01", dtype="datetime64[M]")
    values = np.random.default_rng(31).normal(size=(len(time), 3, 4)).astype("float32")
    values[:, 0, 0] = np.nan
    return xr.DataArray(values, dims=("time", "latitude", "longitude"),
                        coords={"time": time, "latitude": [-5., 0., 10.],
                                "longitude": [-170., -140., -120., -90.]}, name="sst")


@pytest.mark.parametrize("east", [False, True])
def test_region_mask_and_training_climatology(east):
    sst = monthly_sst()
    if east:
        sst = sst.assign_coords(longitude=sst.longitude % 360)
    model = NeuralStochasticClimateModel(NSCMConfig((Field("sst", "", 5),)))
    model.fit_preprocessing(sst)
    weights = nino34_weights(model.decoders["sst"])
    c = np.cos(np.deg2rad(5.))
    np.testing.assert_allclose(weights.data, [[0, c, c, 0], [1, 1, 1, 0], [0, 0, 0, 0]])
    climatology = model.climatologies["sst"]
    obs = observed_index(sst + 3, climatology, weights)
    assert abs(obs.mean().item() - 3) < 1e-6


def test_360_month_finetuning_and_checkpoint(monkeypatch):
    sst = monthly_sst()
    train_sst, val_sst = sst.isel(time=slice(None, -12)), sst.isel(time=slice(-12, None))
    model = NeuralStochasticClimateModel(NSCMConfig((Field("sst", "", 5),)))
    train = model.fit_preprocessing(train_sst)
    val = model.transform(val_sst)
    model.fit_one_step_pcs(train, val, epochs=1)
    factor = model.kick_factor.clone()
    states, forecasts, one_step = [], [], model.rollout

    def capture(x, steps, **kwargs):
        assert steps == 360 and kwargs["return_fields"] is False
        result = one_step(x, steps, **kwargs)
        index = result["indices"]["nino34"]
        assert index.shape == (3, 361)
        if not torch.is_grad_enabled():
            states.append([p.detach().clone() for p in model.predictor.parameters()])
            forecasts.append(index[:, 1:])
        return result

    monkeypatch.setattr(model, "rollout", capture)
    history = fit_nino34_distribution(model, train, train_sst, val, val_sst,
                                      members=3, epochs=2, lr=1e-4)
    # Fixed validation noise makes the one-step checkpoint comparable to later epochs.
    target = observed_index(val_sst, model.climatologies["sst"], nino34_weights(model.decoders["sst"]))
    target = target.data.to(val)
    scores = [wasserstein_1d(forecast, target).item() for forecast in forecasts]
    assert scores == pytest.approx([history["baseline_val_w1"], *history["val_w1"]])
    best = int(np.argmin(scores))
    assert history["best_epoch"] == best
    assert any(not torch.equal(a, b) for a, b in zip(states[0], states[1]))
    for actual, expected in zip(model.predictor.parameters(), states[best]):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.kick_factor, factor)
