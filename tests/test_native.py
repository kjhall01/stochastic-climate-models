import numpy as np
import pytest
import torch
import xtorch as xt

from asnn import NN, PCA
from scripts.main import nino34_weights, observed_index, wasserstein_1d
from asnn.nscm import Field, FieldDecoder, NSCMConfig, NeuralStochasticClimateModel


def climate_field():
    rng = torch.Generator().manual_seed(2026)
    data = torch.randn((84, 4, 5), generator=rng)
    data[:, 0] = torch.nan
    data[3, 2, 2] = torch.nan
    return xt.DataArray(data, ("time", "latitude", "longitude"),
                        {"time": np.arange("2009-01", "2016-01", dtype="datetime64[M]"),
                         "latitude": [12., 5., 0., -5.], "longitude": [179., 190., 210., 240., 250.]},
                        name="sst")


def test_pca_matches_dense_reference_and_backpropagates():
    sst = climate_field()
    pca = PCA(6).fit(sst.transpose("longitude", "time", "latitude"))
    query = sst.isel(time=slice(20, 26)).clone().requires_grad_()
    scores = pca.transform(query)
    decoded = pca.inverse_transform(scores)
    assert scores.dims == ("time", "mode")
    assert decoded.dims == sst.dims
    assert decoded.coords["latitude"].equals(sst.coords["latitude"])
    weights = np.sqrt(np.cos(np.deg2rad(sst.coords["latitude"].values)))[:, None]
    ref = (sst.data.numpy() * weights).reshape(84, -1)
    valid = np.isfinite(ref).all(0)
    ref = ref[:, valid].astype("float32")
    center = ref.mean(0)
    _, _, vh = np.linalg.svd(ref - center, full_matrices=False)
    expected = ((ref[20:26] - center) @ vh[:6].T @ vh[:6] + center)
    actual = (decoded.data.detach().numpy() * weights).reshape(6, -1)
    np.testing.assert_allclose(actual[:, valid], expected, atol=6e-6)
    assert np.isnan(actual[:, ~valid]).all()
    decoded.mean().backward()
    assert query.grad.dims == query.dims
    assert torch.isfinite(query.grad.data).all() and query.grad.data.abs().sum() > 0
    assert torch.count_nonzero(query.grad.data.reshape(6, -1)[:, ~valid]) == 0


def test_joint_pcs_regional_projection_and_rollout_gradients():
    sst = climate_field()
    cfg = NSCMConfig((Field("sst", "", 6), Field("wind", "", 2)))
    model = NeuralStochasticClimateModel(cfg)
    climatology = sst.groupby("time.month").mean("time")
    anom = sst.groupby("time.month") - climatology
    sst_pca, wind_pca = PCA(6).fit(anom), PCA(2).fit(anom * 2)

    def project(anomalies):
        return model.join_pcs({"sst": sst_pca.transform(anomalies),
                               "wind": wind_pca.transform(anomalies * 2)})

    raw = project(anom)
    for name, field in (("sst", anom), ("wind", anom * 2)):
        model.decoders[name] = FieldDecoder(raw.isel(pc=model.pc_slices[name]), field)
    joint = model.fit_pc_scaling(raw)
    assert joint.dims == ("time", "pc")
    assert joint.coords["pc"].values.tolist() == [*(f"sst:{i}" for i in range(1, 7)), "wind:1", "wind:2"]
    torch.testing.assert_close(model.pc_weights[:6].sum(), torch.tensor(0.5))
    torch.testing.assert_close(joint.data.std(0), torch.ones(8))
    months = xt.DataArray(torch.tensor(sst.coords["time"].dt.month.values), "time",
                          {"time": sst.coords["time"]})
    cov = model.fit_error_covariance(joint.transpose("pc", "time"), months)
    assert cov.dims == ("group", "pc", "pc_to") and cov.shape == (12, 8, 8)
    query = sst.isel(time=slice(12, 14)).clone().requires_grad_()
    pcs = model.standardize(project(query.groupby("time.month") - climatology))
    starts = pcs.rename({"time": "member"}).assign_coords(member=["A", "B"])
    weights = nino34_weights(model.decoders["sst"])
    result = model.rollout(starts.transpose("pc", "member"), 360, start_month=6,
                           indices={"nino34": ("sst", weights)}, generator=torch.Generator().manual_seed(7))
    index = result["indices"]["nino34"]
    assert result["pcs"].dims == ("member", "lead", "pc")
    assert result["fields"]["sst"].dims == ("member", "lead", "latitude", "longitude")
    assert index.dims == ("member", "lead") and index.coords["member"].values.tolist() == ["A", "B"]
    full = result["fields"]["sst"].weighted(weights).mean(("longitude", "latitude"))
    torch.testing.assert_close(full.data, index.data.to(full.dtype))
    grad_args = (query.data, next(model.predictor.parameters()))
    g1 = torch.autograd.grad(full.mean().data, grad_args, retain_graph=True)
    g2 = torch.autograd.grad(index.mean().data, grad_args, retain_graph=True)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b)
    obs = observed_index(anom, weights)
    loss = wasserstein_1d(index.isel(lead=slice(1, None)), obs)
    assert loss.dims == ()
    loss.backward()
    assert query.grad.data.abs().sum() > 0 and torch.isfinite(query.grad.data).all()
    assert next(model.predictor.parameters()).grad.abs().sum() > 0
    with pytest.raises(ValueError, match="PC labels"):
        model.rollout(starts.isel(pc=list(reversed(range(8)))), 1)
    with pytest.raises(ValueError, match="mismatch"):
        model.decoders["sst"].regional_mean(starts.isel(pc=slice(0, 6)),
                                            weights.isel(longitude=[4, 3, 2, 1, 0]))


def test_native_and_tensor_forecasts_match_with_identical_noise():
    sst = climate_field()
    model = NeuralStochasticClimateModel(NSCMConfig((Field("sst", "", 5),)))
    pca = PCA(5).fit(sst)
    raw = model.join_pcs({"sst": pca.transform(sst)})
    model.decoders["sst"] = FieldDecoder(raw, sst)
    states = model.fit_pc_scaling(raw)
    model.fit_error_covariance(states)
    state = states.isel(time=7, drop=True)
    weights = nino34_weights(model.decoders["sst"])
    def run(x):
        return model.rollout(x, 8, indices={"nino34": ("sst", weights)},
                             generator=torch.Generator().manual_seed(17))
    a, b = run(state), run(state.data)
    torch.testing.assert_close(a["pcs"].data, b["pcs"])
    torch.testing.assert_close(a["fields"]["sst"].data, b["fields"]["sst"], equal_nan=True)
    torch.testing.assert_close(a["indices"]["nino34"].data, b["indices"]["nino34"])
    scores = pca.transform(sst.to_xarray())
    assert isinstance(scores, torch.Tensor)
    legacy = pca.transform(sst.to_xarray(), return_xr=True)
    assert legacy.dims == ("time", "mode")
    assert pca.inverse_transform(legacy).shape == (84, 14)


def test_predictor_accepts_permuted_pc_axis():
    net = NN(3, (4,), output_features=3)
    x = xt.DataArray(torch.randn(3, 2), ("pc", "member"), {"pc": ["a", "b", "c"]})
    torch.testing.assert_close(net(x).data.T, net(x.data.T))
    out = net.rollout(x, steps=2)
    assert out.dims == ("member", "lead", "pc")
    torch.testing.assert_close(out.isel(lead=2).data, net(net(x.data.T)))


def test_joint_scores_reject_missing_or_mismatched_months():
    sst = climate_field()
    scores = PCA(2).fit(sst).transform(sst)
    model = NeuralStochasticClimateModel(NSCMConfig((Field("sst", "", 2), Field("wind", "", 2))))
    with pytest.raises(ValueError, match="different months"):
        model.join_pcs({"sst": scores, "wind": scores.isel(time=slice(1, None))})
    with pytest.raises(ValueError, match="consecutive"):
        model.join_pcs({"sst": scores.isel(time=slice(None, None, 2)), "wind": scores})
