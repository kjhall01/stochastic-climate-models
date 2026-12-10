from copy import deepcopy
from math import isfinite

import numpy as np
import torch
import xtorch as xt


def wasserstein_1d(sample, reference):
    """Exact W1 between two equally weighted empirical distributions of any sizes."""
    x = sample.flatten().sort().values
    y = reference.flatten().sort().values
    n, m = x.numel(), y.numel()
    if not n or not m:
        raise ValueError("Both distributions need at least one value")

    # Integrate |Qx(u) - Qy(u)| between jumps of the two empirical quantiles.
    # Express the breakpoints in units of 1/(n*m) so coincident jumps are exact.
    edges = torch.cat((torch.arange(n + 1, device=x.device) * m,
                       torch.arange(1, m, device=x.device) * n)).unique(sorted=True)
    left = edges[:-1]
    difference = x[left // m] - y[left // n]
    mass = edges.diff().to(torch.promote_types(x.dtype, torch.float32)) / (n * m)
    return (difference.abs() * mass).sum()


def nino34_weights(decoder):
    """Cosine-latitude weights on valid SST cells in 5°S–5°N, 170°W–120°W."""
    lat = decoder.grid["latitude"]
    lon = decoder.grid["longitude"] % 360
    # Keep the original longitude labels, including on grids labeled in °W.
    weights = (np.cos(np.deg2rad(lat)) * (abs(lat) <= 5) *
               ((lon >= 190) & (lon <= 240))).transpose(*decoder.dims)
    valid = np.zeros(decoder.shape, dtype=bool)
    valid.flat[decoder.cells.cpu().numpy()] = True
    weights = weights.where(valid, 0)
    if not (weights > 0).any().item():
        raise ValueError("No valid SST cells in the Niño3.4 region")
    return weights


def observed_index(sst, climatology, weights):
    """Monthly observed Niño3.4 anomalies relative to the fitted training climatology."""
    box = weights.where(weights > 0, drop=True).fillna(0)
    region = {dim: box[dim] for dim in box.dims}
    regional_sst = xt.DataArray.from_xarray(sst.sel(region))
    clim = xt.DataArray.from_xarray(climatology.sel(region))
    anomalies = regional_sst.groupby("time.month") - clim
    return anomalies.weighted(xt.DataArray.from_xarray(box)).mean(box.dims)


def fit_nino34_distribution(model, train_pcs, train_sst, val_pcs, val_sst, *,
                            steps=360, members=8, epochs=100, lr=1e-5,
                            sst_field="sst", validation_seed=31415):
    """Fine-tune the predictor on pooled monthly Niño3.4 anomalies from free rollouts.

    Supply standardized joint PCs and observed SST from the corresponding periods.
    Change only the predictor, keeping the fitted preprocessing and kicks fixed.
    Validation reuses initial states and noise and can select the one-step baseline.
    """
    if min(steps, members, epochs) < 1 or lr <= 0:
        raise ValueError("steps, members, epochs and lr must be positive")
    if model.kick_factor is None:
        raise RuntimeError("Fit the one-step model and its residual covariance first")

    weights = nino34_weights(model.decoders[sst_field])
    indices = {"nino34": (sst_field, weights)}

    def prepare(pcs, sst):
        if len(pcs) != sst.sizes["time"] or not len(pcs):
            raise ValueError("Pass one initial PC state per observed month")
        obs = observed_index(sst, model.climatologies[sst_field], weights)
        target = obs.data.to(pcs)
        if not torch.isfinite(target).all() or not torch.isfinite(pcs).all():
            raise ValueError("Each month needs finite PCs and an observed Niño3.4 index")
        months = torch.as_tensor(sst.time.dt.month.values, device=pcs.device)
        return pcs.detach(), months, target

    train = prepare(train_pcs, train_sst)
    val = prepare(val_pcs, val_sst)

    def score(period, generator=None):
        pcs, months, target = period

        def draw(high, size):
            return torch.randint(high, size, device=pcs.device, generator=generator)

        # A common start month also supports month-specific kick covariances.
        start_month = months[draw(len(pcs), ())]
        eligible = torch.where(months == start_month)[0]
        starts = pcs[eligible[draw(len(eligible), (members,))]]
        result = model.rollout(starts, steps, start_month=int(start_month),
                               indices=indices, return_fields=False, generator=generator)
        return wasserstein_1d(result["indices"]["nino34"][:, 1:], target)

    @torch.no_grad()
    def validate():
        model.eval()
        rng = torch.Generator(device=val_pcs.device).manual_seed(validation_seed)
        return score(val, rng).item()

    optimizer = torch.optim.Adam(model.predictor.parameters(), lr=lr)
    best = validate()
    if not isfinite(best):
        raise RuntimeError("The one-step checkpoint produced a nonfinite rollout")
    best_state = deepcopy(model.predictor.state_dict())
    history = {"baseline_val_w1": best, "train_w1": [], "val_w1": [], "best_epoch": 0}
    print(f"One-step checkpoint | validation Niño3.4 W1 {best:.4f}")
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            loss = score(train)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite Niño3.4 training loss at rollout epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            val_loss = validate()
            history["train_w1"].append(loss.item())
            history["val_w1"].append(val_loss)
            if val_loss < best:
                best = val_loss
                best_state = deepcopy(model.predictor.state_dict())
                history["best_epoch"] = epoch
            print(f"Rollout epoch {epoch} | train Niño3.4 W1 {loss.item():.4f} | val {val_loss:.4f}")
    finally:
        model.predictor.load_state_dict(best_state)
        model.eval()
    print(f"Restored rollout epoch {history['best_epoch']} | validation Niño3.4 W1 {best:.5f}")
    return history
