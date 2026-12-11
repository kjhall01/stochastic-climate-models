import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
import xtorch as xt

from scripts.main import nino34_weights, observed_index, wasserstein_1d
from asnn import PCA
from asnn.nscm import FieldDecoder, NeuralStochasticClimateModel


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


@pytest.mark.parametrize("longitude", ["signed", "east", "uint8"])
def test_region_mask_and_training_climatology(longitude):
    sst = monthly_sst()
    if longitude == "east":
        sst = sst.assign_coords(longitude=sst.longitude % 360)
    elif longitude == "uint8":
        sst = sst.assign_coords(longitude=np.array([190, 220, 240, 250], dtype="uint8"))
    sst = xt.DataArray.from_xarray(sst)
    climatology = sst.groupby("time.month").mean("time")
    anom = sst.groupby("time.month") - climatology
    pca = PCA(5).fit(anom)
    weights = nino34_weights(FieldDecoder(pca.transform(anom).rename({"mode": "pc"}), anom))
    c = np.cos(np.deg2rad(5.))
    np.testing.assert_allclose(weights.data, [[0, c, c, 0], [1, 1, 1, 0], [0, 0, 0, 0]])
    obs = observed_index(anom + 3, weights)
    assert abs(obs.mean().item() - 3) < 1e-6


@pytest.mark.parametrize("case", ["outside", "masked"])
def test_index_reports_coverage_before_training(case, tmp_path, monkeypatch, capsys):
    sst = monthly_sst()
    if case == "outside":
        sst = sst.assign_coords(longitude=[130., 140., 150., 160.])
        message = r"No grid-cell centers.*longitude 130\.\.160"
    else:
        # A gap in even one training month removes each affected cell from the decoder.
        sst.values[0, :2, :3] = np.nan
        message = "6 grid-cell centers, but 0 have finite SST"
    path = tmp_path / "pacific.nc"
    sst.to_netcdf(path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "main.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--sst-file", str(path), "--one-step-epochs", "1"])
    with pytest.raises(ValueError, match=message):
        runpy.run_path(str(script), run_name="__main__")
    assert "One-step epoch" not in capsys.readouterr().out


def test_360_month_finetuning_and_checkpoint(tmp_path, monkeypatch):
    path = str(tmp_path / "sst.nc")
    monthly_sst().to_netcdf(path)
    states, forecasts, factors, fixed_starts = [], [], [], []
    rollout = NeuralStochasticClimateModel.rollout

    def capture(model, x, steps, **kwargs):
        assert steps == 360 and kwargs["return_fields"] is False
        assert (x.coords["time"].dt.year.values <= 2014).all()
        result = rollout(model, x, steps, **kwargs)
        index = result["indices"]["nino34"]
        assert index.shape == (3, 361)
        if not torch.is_grad_enabled():
            fixed_starts.append(x.coords["time"].values.copy())
            states.append([p.detach().clone() for p in model.predictor.parameters()])
            forecasts.append(index.isel(lead=slice(1, None)))
            factors.append(model.kick_factor.clone())
        return result

    monkeypatch.setattr(NeuralStochasticClimateModel, "rollout", capture)
    script = Path(__file__).resolve().parents[1] / "scripts" / "main.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--sst-file", path, "--one-step-epochs", "1",
                                     "--rollout-epochs", "2", "--members", "3", "--rollout-lr", "1e-4"])
    run = runpy.run_path(str(script), run_name="__main__")
    model = run["model"]
    assert isinstance(run["pca"], PCA)
    assert len(run["train_losses"]) == 1 and len(run["train_w1"]) == 2
    for starts in fixed_starts[1:]:
        np.testing.assert_array_equal(starts, fixed_starts[0])
    target = run["train_index"]
    np.testing.assert_array_equal(target.coords["time"].values, run["train_sst"].coords["time"].values)
    scores = [wasserstein_1d(forecast, target).item() for forecast in forecasts]
    assert scores == pytest.approx([run["baseline_w1"], *run["calibration_w1"]])
    best = int(np.argmin(scores))
    assert run["best_rollout_epoch"] == best
    assert any(not torch.equal(a, b) for a, b in zip(states[0], states[1]))
    for actual, expected in zip(model.predictor.parameters(), states[best]):
        torch.testing.assert_close(actual, expected)
    for factor in factors:
        torch.testing.assert_close(model.kick_factor, factor)
