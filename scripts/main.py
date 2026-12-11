"""One-off ERA5 SST experiment. Edit the settings below and run this file."""
import argparse
from copy import deepcopy
from math import isfinite

import torch
from torch.utils.data import DataLoader
import xtorch as xt

from asnn import PCA, TimeWindowDataset
from asnn.arrays import tensor
from asnn.nscm import Field, FieldDecoder, NSCMConfig, NeuralStochasticClimateModel

SST_FILE = "/Users/kylehall/Desktop/Data/era5/era5.sst.pacific.1x1.1940-2023.nc"
TRAIN_END = "2014-12-31"
VAL_START = "2015-01-01"
N_PCS = 5
ONE_STEP_EPOCHS = 3000
ONE_STEP_LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 16
ROLLOUT_MONTHS = 30 * 12
ROLLOUT_EPOCHS = 100
ROLLOUT_MEMBERS = 8
ROLLOUT_LR = 1e-5
CALIBRATION_SEED = 31415


def wasserstein_1d(sample, reference):
    """Exact W1 between two equally weighted empirical distributions of any sizes."""
    x = tensor(sample).flatten().sort().values
    y = tensor(reference).flatten().sort().values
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
    loss = (difference.abs() * mass).sum()
    return xt.DataArray(loss, (), name="nino34_w1") if isinstance(sample, xt.DataArray) else loss


def nino34_weights(decoder):
    """Cosine-latitude weights on valid SST cells in 5°S–5°N, 170°W–120°W."""
    valid = decoder.valid_mask()
    # Geographic coordinates are static. Build the small mask on CPU, then move it once.
    lat_coord, lon_coord = valid.coords["latitude"], valid.coords["longitude"]
    lat = xt.DataArray.from_xarray(lat_coord, dtype=torch.float64)
    # Convert before taking the remainder: 360 overflows an 8-bit coordinate.
    lon = xt.DataArray.from_xarray(lon_coord, dtype=torch.float64)
    east = lon % 360
    box = (abs(lat) <= 5) & (east >= 190) & (east <= 240)
    candidates = int(box.data.sum())
    if candidates == 0:
        raise ValueError(
            "No grid-cell centers in Niño3.4 (5°S–5°N, 170°W–120°W / 190°E–240°E). "
            f"File latitude {lat.data.min().item():g}..{lat.data.max().item():g} "
            f"({lat_coord.attrs.get('units', 'units unspecified')}), "
            f"longitude {lon.data.min().item():g}..{lon.data.max().item():g} "
            f"({lon_coord.attrs.get('units', 'units unspecified')})."
        )
    area = torch.cos(torch.deg2rad(lat)).where(box, 0).to(decoder.basis)
    weights = area.where(valid, 0).transpose(*decoder.dims)
    if not (weights.data > 0).any():
        raise ValueError(
            f"Niño3.4 contains {candidates} grid-cell centers, but 0 have finite SST "
            "anomalies in every training month. Check missing values in the training SST."
        )
    return weights


def observed_index(anomalies, weights):
    """Regional anomaly relative to the training climatology, in observed SST units."""
    # Reduce only the part of the grid that contributes to the index.
    box = weights.isel(latitude=weights.sum("longitude") > 0,
                       longitude=weights.sum("latitude") > 0)
    region = {d: box.coords[d].to_index() for d in box.dims}
    return anomalies.sel(region).weighted(box.to(anomalies.device)).mean(box.dims).rename("nino34")


def one_step_epoch(model, loader, optimizer=None):
    """One optimizer update using the mean MSE over all training pairs."""
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad()
    epoch_mse = 0.0
    with torch.set_grad_enabled(training):
        for t0, t1 in loader:
            mse = torch.nn.functional.mse_loss(model(t0), t1)
            fraction = len(t0) / len(loader.dataset)
            if training:
                (fraction * mse).backward()
            epoch_mse += fraction * mse.item()
    if training:
        optimizer.step()
    return epoch_mse


def rollout_w1(model, pcs, observed, weights, steps, members, generator=None):
    """Compare the pooled forecast months to the observed monthly Niño3.4 distribution."""
    months = torch.as_tensor(pcs.coords["time"].dt.month.values, device=pcs.device)

    def draw(high, size):
        return torch.randint(high, size, device=pcs.device, generator=generator)

    start_month = months[draw(len(months), ())]
    eligible = torch.where(months == start_month)[0]
    starts = pcs.isel(time=xt.DataArray(eligible[draw(len(eligible), (members,))], "member"))
    out = model.rollout(starts, steps, start_month=int(start_month), return_fields=False,
                        indices={"nino34": ("sst", weights)}, generator=generator)
    forecast = out["indices"]["nino34"].isel(lead=slice(1, None))
    return wasserstein_1d(forecast, observed)


if __name__ == "__main__":
    # Optional command-line overrides for the editable settings above.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sst-file", default=SST_FILE)
    parser.add_argument("--one-step-epochs", type=int, default=ONE_STEP_EPOCHS)
    parser.add_argument("--rollout-epochs", type=int, default=ROLLOUT_EPOCHS)
    parser.add_argument("--members", type=int, default=ROLLOUT_MEMBERS)
    parser.add_argument("--rollout-lr", type=float, default=ROLLOUT_LR)
    args = parser.parse_args()
    if min(args.one_step_epochs, args.rollout_epochs, args.members, ROLLOUT_MONTHS) < 1 or args.rollout_lr <= 0:
        parser.error("Epochs, rollout length, members, and learning rate must be positive")

    # Load the two periods and remove the training monthly climatology from both.
    with xt.open_dataset(args.sst_file) as ds:
        with ds.sel(time=slice(None, TRAIN_END)) as subset:
            train_sst = subset.sst
        with ds.sel(time=slice(VAL_START, None)) as subset:
            val_sst = subset.sst
    if min(train_sst.sizes["time"], val_sst.sizes["time"]) < 2:
        raise ValueError("Each period needs at least two months")
    climatology = train_sst.groupby("time.month").mean("time")
    train_anom = train_sst.groupby("time.month") - climatology
    val_anom = val_sst.groupby("time.month") - climatology

    # Fit one SST PCA, then use the same EOFs and training scale for validation.
    config = NSCMConfig(fields=(Field("sst", n_pcs=N_PCS),))
    model = NeuralStochasticClimateModel(config)
    pca = PCA(N_PCS).fit(train_anom)
    train_raw = model.join_pcs({"sst": pca.transform(train_anom)})
    val_raw = model.join_pcs({"sst": pca.transform(val_anom)})
    model.decoders["sst"] = FieldDecoder(train_raw, train_anom)
    train_pcs = model.fit_pc_scaling(train_raw)
    val_pcs = model.standardize(val_raw)

    # Check the index coverage before spending time on one-step training.
    weights = nino34_weights(model.decoders["sst"])
    train_index = observed_index(train_anom, weights).to(train_pcs.data)
    if not torch.isfinite(train_index.data).all():
        raise ValueError("Each training month needs an observed Niño3.4 index")
    if not (torch.isfinite(train_pcs.data).all() and torch.isfinite(val_pcs.data).all()):
        raise ValueError("Each month needs finite PCs for one-step training and validation")

    # Stage 1. Fit the one-month predictor and keep its best validation weights in memory.
    train_loader = DataLoader(TimeWindowDataset(train_pcs, 1), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TimeWindowDataset(val_pcs, 1), batch_size=BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=ONE_STEP_LR, weight_decay=WEIGHT_DECAY)
    train_losses, val_losses = [], []
    best_mse, best_one_step_state = float("inf"), None
    for epoch in range(1, args.one_step_epochs + 1):
        train_mse = one_step_epoch(model, train_loader, optimizer)
        val_mse = one_step_epoch(model, val_loader)
        train_losses.append(train_mse)
        val_losses.append(val_mse)
        if val_mse < best_mse:
            best_mse, best_one_step_state = val_mse, deepcopy(model.predictor.state_dict())
        print(f"One-step epoch {epoch} | train MSE {train_mse:.4f} | val {val_mse:.4f}")
    if best_one_step_state is None:
        raise RuntimeError("No finite one-step validation checkpoint")
    model.predictor.load_state_dict(best_one_step_state)
    model.fit_error_covariance(train_pcs)

    # Stage 2. Keep the kicks fixed and fine-tune the predictor on 30-year Niño3.4 distributions.
    @torch.no_grad()
    def fixed_ensemble_w1():
        """Score each checkpoint on the same training starts, kicks, and observed distribution."""
        model.eval()
        rng = torch.Generator(device=train_pcs.device).manual_seed(CALIBRATION_SEED)
        return rollout_w1(model, train_pcs, train_index, weights, ROLLOUT_MONTHS, args.members, rng).item()

    optimizer = torch.optim.Adam(model.predictor.parameters(), lr=args.rollout_lr)
    baseline_w1 = best_w1 = fixed_ensemble_w1()
    if not isfinite(best_w1):
        raise RuntimeError("The one-step checkpoint produced a nonfinite rollout")
    best_rollout_epoch, best_rollout_state = 0, best_one_step_state
    train_w1, calibration_w1 = [], []
    print(f"One-step checkpoint | fixed-ensemble calibration W1 {baseline_w1:.5f}")
    try:
        for epoch in range(1, args.rollout_epochs + 1):
            model.train()
            optimizer.zero_grad()
            loss = rollout_w1(model, train_pcs, train_index, weights, ROLLOUT_MONTHS, args.members)
            if not isfinite(loss.item()):
                raise RuntimeError(f"Nonfinite Niño3.4 training loss at rollout epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            score = fixed_ensemble_w1()
            train_w1.append(loss.item())
            calibration_w1.append(score)
            if score < best_w1:
                best_w1, best_rollout_epoch = score, epoch
                best_rollout_state = deepcopy(model.predictor.state_dict())
            print(f"Rollout epoch {epoch} | sampled Niño3.4 W1 {loss.item():.4f} | fixed-ensemble calibration W1 {score:.4f}")
    finally:
        model.predictor.load_state_dict(best_rollout_state)
        model.eval()
    print(f"Restored rollout epoch {best_rollout_epoch} | fixed-ensemble calibration W1 {best_w1:.5f}")
