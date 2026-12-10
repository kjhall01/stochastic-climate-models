from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
import xarray as xr 
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .data import TimeWindowDataset
from .nn import NN
from .pca import PCA


@dataclass(frozen=True)
class Field:
    name: str
    path: str
    n_pcs: int


@dataclass
class NSCMConfig:
    fields: tuple[Field, ...]
    train_end: str = "2014-12-31"
    val_start: str = "2015-01-01"

    def __post_init__(self):
        if not self.fields:
            raise ValueError("Configure at least one Field")


class FieldDecoder(nn.Module):
    def __init__(self, pcs, anomalies):
        super().__init__()

        # pcs are the raw, unstandardized training scores for this field.
        self.dims = tuple(d for d in anomalies.dims if d != "time")
        anomalies = anomalies.transpose("time", *self.dims)
        self.shape = anomalies.shape[1:]
        self.grid = anomalies.isel(time=0, drop=True).coords.to_dataset().load()

        # Fit anomaly = offset + pcs @ basis, using only consistently valid cells.
        x = pcs.detach().to(device="cpu", dtype=torch.float64)
        y = torch.as_tensor(anomalies.to_numpy(), dtype=torch.float64).reshape(len(x), -1)
        cells = torch.where(torch.isfinite(y).all(dim=0))[0]
        if cells.numel() == 0:
            raise ValueError("No spatial cells are finite throughout the training period")

        design = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
        coef = torch.linalg.pinv(design) @ y[:, cells]

        self.register_buffer("cells", cells.to(pcs.device))
        self.register_buffer("offset", coef[0].to(pcs))
        self.register_buffer("basis", coef[1:].to(pcs))

    def forward(self, pcs):
        """[..., pc] -> [..., *spatial_dims], with NaN outside the valid mask."""
        valid_values = pcs @ self.basis + self.offset
        flat = pcs.new_full((*pcs.shape[:-1], int(np.prod(self.shape))), float("nan"))
        flat = flat.index_copy(-1, self.cells, valid_values)
        return flat.reshape(*pcs.shape[:-1], *self.shape)

    def regional_mean(self, pcs, weights):
        """Area-weighted mean anomaly from raw PCs. weights is a spatial DataArray."""
        weights, _ = xr.align(weights, self.grid, join="exact")
        weights = weights.transpose(*self.dims)
        if weights.shape != self.shape:
            raise ValueError("Index weights must cover the field's spatial grid")

        w = torch.as_tensor(
            weights.to_numpy().copy(), dtype=pcs.dtype, device=pcs.device
        ).flatten()[self.cells]
        if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("Use finite, nonnegative area weights with positive valid area")
        w = w / w.sum()

        # Equivalent to decoding every grid cell and then taking the weighted mean.
        return pcs @ (self.basis @ w) + self.offset @ w
    

class NeuralStochasticClimateModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = NSCMConfig() if config is None else config
        cfg = self.config
        self.fields = cfg.fields
        names = [field.name for field in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("Each field must have a unique name")
        if any(field.n_pcs < 1 for field in self.fields):
            raise ValueError("Each field must retain at least one PC")

        pcas = {field.name: PCA() for field in self.fields}
        self.pcas = nn.ModuleDict(pcas) if isinstance(pcas[names[0]], nn.Module) else pcas
        self.climatologies = {}

        self.pc_slices = {}
        start = 0
        for field in self.fields:
            stop = start + field.n_pcs
            self.pc_slices[field.name] = slice(start, stop)
            start = stop

        self.predictor = NN(input_features=start, output_features=start)

        self.register_buffer("pc_mean", None)
        self.register_buffer("pc_std", None)
        self.register_buffer("pc_weights", None)
        self.register_buffer("error_cov", None)
        self.register_buffer("kick_factor", None)

        self.decoders = nn.ModuleDict()

    def forward(self, pcs):
        """Advance the joint standardized PC state by one month."""
        return self.predictor(pcs)

    def _project(self, data, *, fit=False):
        """Project each field onto its own EOFs and concatenate its PC scores."""
        if isinstance(data, xr.DataArray):
            if len(self.fields) != 1:
                raise ValueError("For multiple fields, pass a dict or Dataset keyed by name")
            data = {self.fields[0].name: data}

        blocks = []
        reference_months = None
        param = next(self.predictor.parameters())

        for field in self.fields:
            da = data[field.name]
            months = (12 * da.time.dt.year + da.time.dt.month).values

            if reference_months is None:
                reference_months = months
                if (np.diff(months) != 1).any():
                    raise ValueError("Expected one observation per consecutive calendar month")
            elif not np.array_equal(months, reference_months):
                raise ValueError(f"{field.name} covers different months from {self.fields[0].name}")

            pca = self.pcas[field.name]
            if fit:
                self.climatologies[field.name] = da.groupby("time.month").mean("time").load()

            anomalies = da.groupby("time.month") - self.climatologies[field.name]
            if fit:
                pca.fit(anomalies)

            pcs = pca.transform(anomalies)
            if pcs.shape[1] < field.n_pcs:
                raise ValueError(
                    f"{field.name}: requested {field.n_pcs} PCs, PCA returned {pcs.shape[1]}"
                )

            block = pcs[:, :field.n_pcs].detach().to(param)
            if fit:
                self.decoders[field.name] = FieldDecoder(block, anomalies)
            blocks.append(block)
        return torch.cat(blocks, dim=1)

    def _fit_pc_weights(self):
        """Give each field equal total weight and each retained PC its variance share."""
        blocks = []

        for field in self.fields:
            pca = self.pcas[field.name]
            spectrum = getattr(pca, "explained_variance_ratio_", None)
            if spectrum is None:
                spectrum = getattr(pca, "explained_variance_", None)

            if spectrum is None:
                # For unwhitened PC scores, the sample variances are the PCA eigenvalues.
                if getattr(pca, "whiten", False):
                    raise ValueError(f"{field.name}: whitened PCA must expose its explained variance")
                variance = self.pc_std[0, self.pc_slices[field.name]].square()
            else:
                if isinstance(spectrum, xr.DataArray):
                    spectrum = spectrum.values
                variance = torch.as_tensor(
                    spectrum, device=self.pc_std.device, dtype=self.pc_std.dtype
                ).detach().flatten()[:field.n_pcs]

            if (
                variance.numel() != field.n_pcs
                or not torch.isfinite(variance).all()
                or (variance < 0).any()
                or variance.sum() <= 0
            ):
                raise ValueError(f"{field.name}: invalid explained variance for retained PCs")

            blocks.append(variance / variance.sum())

        return torch.cat(blocks) / len(self.fields)

    def fit_preprocessing(self, train):
        """Fit climatologies, PCAs, scaling, and loss weights on the training period."""
        pcs = self._project(train, fit=True)
        self.pc_mean = pcs.mean(dim=0, keepdim=True)
        self.pc_std = pcs.std(dim=0, keepdim=True)

        if not (torch.isfinite(self.pc_std) & (self.pc_std > 0)).all():
            raise ValueError("Each retained training PC needs a finite, positive standard deviation")

        self.pc_weights = self._fit_pc_weights()
        self.error_cov = self.kick_factor = None
        return (pcs - self.pc_mean) / self.pc_std

    def transform(self, data):
        """Apply the training climatologies, PCAs, and scaling to another period."""
        if self.pc_std is None:
            raise RuntimeError("Call fit_preprocessing or fit_one_step first")
        return (self._project(data) - self.pc_mean) / self.pc_std

    def weighted_mse(self, prediction, target):
        """Sum weighted squared errors over PCs, then average over samples."""
        return ((prediction - target).square() * self.pc_weights).sum(dim=-1).mean()

    def _epoch(self, loader, optimizer=None, loss_fn=None):
        training = optimizer is not None
        self.train(training)

        if training:
            optimizer.zero_grad()

        loss_fn = self.weighted_mse if loss_fn is None else loss_fn
        epoch_mse = 0.0
        with torch.set_grad_enabled(training):
            for t0, t1 in loader:
                mse = loss_fn(self(t0), t1)
                batch_fraction = len(t0) / len(loader.dataset)

                if training:
                    (batch_fraction * mse).backward()

                epoch_mse += batch_fraction * mse.item()

        if training:
            optimizer.step()

        return epoch_mse

    def fit_one_step(self, epochs=3000, lr=1e-4, wd=1e-4, batch_size=16):
        """Fit the one-month predictor and restore the best validation checkpoint."""
        if epochs < 1:
            raise ValueError("epochs must be at least 1")

        with ExitStack() as stack:
            datasets = {
                path: stack.enter_context(xr.open_dataset(path))
                for path in {field.path for field in self.fields}
            }
            train_data, val_data = {}, {}
            for field in self.fields:
                da = datasets[field.path][field.name]
                train_data[field.name] = da.sel(time=slice(None, self.config.train_end))
                val_data[field.name] = da.sel(time=slice(self.config.val_start, None))

            if any(
                da.sizes["time"] < 2
                for period in (train_data, val_data)
                for da in period.values()
            ):
                raise ValueError("Each field needs at least two months in each period")

            train = self.fit_preprocessing(train_data)
            val = self.transform(val_data)

        return self.fit_one_step_pcs(train, val, epochs=epochs, lr=lr, wd=wd, batch_size=batch_size)

    def fit_one_step_pcs(self, train, val, *, epochs=3000, lr=1e-4, wd=1e-4,
                         batch_size=16, loss_fn=None):
        """Fit on preprocessed PCs, select on validation, and fit the stochastic kicks."""
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        train_loader = DataLoader(TimeWindowDataset(train, 1), batch_size, shuffle=True)
        val_loader = DataLoader(TimeWindowDataset(val, 1), batch_size)
        optimizer = AdamW(self.predictor.parameters(), lr=lr, weight_decay=wd)

        self.train_losses, self.val_losses = [], []
        self.best_val_loss, self.best_epoch = float("inf"), None
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss = self._epoch(train_loader, optimizer, loss_fn)
            val_loss = self._epoch(val_loader, loss_fn=loss_fn)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss, self.best_epoch = val_loss, epoch
                best_state = deepcopy(self.predictor.state_dict())

            print(
                f"{datetime.now()} | Epoch {epoch} | "
                f"train mse: {train_loss:.4f} | val mse: {val_loss:.4f}"
            )

        if best_state is None:
            raise RuntimeError("Training finished without a validation checkpoint")

        self.predictor.load_state_dict(best_state)
        self.fit_error_covariance(train)
        return self

    @torch.no_grad()
    def fit_error_covariance(self, pcs, months=None):
        """Fit joint residual covariance in standardized PC coordinates."""
        self.eval()
        errors = (pcs[1:] - self(pcs[:-1])).cpu().double()

        if months is None:
            groups = [errors]
        else:
            if isinstance(months, xr.DataArray):
                months = months.values
            months = torch.as_tensor(months, device="cpu")
            if months.shape != (len(pcs),) or not ((months >= 1) & (months <= 12)).all():
                raise ValueError("Pass one calendar month (1–12) per PC state")
            target_months = months[1:]
            groups = [errors[target_months == m] for m in range(1, 13)]

        covs = []
        for residuals in groups:
            if len(residuals) < 2:
                raise ValueError("Each covariance estimate needs at least two residuals")
            centered = residuals - residuals.mean(dim=0)
            covs.append(centered.T @ centered / (len(centered) - 1))

        cov = torch.stack(covs)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        factor = eigvecs * eigvals.clamp_min(0).sqrt().unsqueeze(-2)

        self.error_cov = cov.to(pcs)
        self.kick_factor = factor.to(pcs)
        return self.error_cov

    def sample_kick(self, pcs, target_month=None, *, generator=None):
        """Draw an independent joint Gaussian kick for each row of pcs."""
        if self.kick_factor is None:
            raise RuntimeError("Call fit_error_covariance first")

        if len(self.kick_factor) == 1:
            factor = self.kick_factor[0]
        else:
            if target_month not in range(1, 13):
                raise ValueError("Pass the forecast target month as an integer from 1 to 12")
            factor = self.kick_factor[target_month - 1]

        noise = torch.randn(pcs.shape, dtype=pcs.dtype, device=pcs.device, generator=generator)
        return noise @ factor.T


    def rollout(
        self,
        x0,
        steps,
        *,
        stochastic=True,
        start_month=None,
        return_fields=True,
        indices=None,
        generator=None,
    ):
        """
        x0: standardized PC state [pc] or batch of states [member, pc].
        steps: number of monthly transitions. Output includes lead 0.
        start_month: calendar month of x0, needed for month-specific kicks.
        indices: dict mapping index name to (field name, spatial weight DataArray).

        With batched x0, output shapes are:
            pcs:                 [member, lead, pc]
            fields[field_name]:  [member, lead, *spatial_dims]
            indices[index_name]: [member, lead]
        """
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if self.pc_std is None:
            raise RuntimeError("Fit the model before calling rollout")
        if x0.ndim not in (1, 2) or x0.shape[-1] != self.pc_std.shape[-1]:
            raise ValueError("x0 must have shape [pc] or [member, pc]")
        if start_month is not None and start_month not in range(1, 13):
            raise ValueError("start_month must be an integer from 1 to 12")

        states = [x0]
        x = x0

        for lead in range(1, steps + 1):
            x = self(x)
            if stochastic:
                target_month = None
                if start_month is not None:
                    target_month = (start_month - 1 + lead) % 12 + 1
                x = x + self.sample_kick(x, target_month=target_month, generator=generator)
            states.append(x)

        pcs = torch.stack(states, dim=-2)
        fields = {}
        index_values = {}

        if return_fields or indices:
            raw_pcs = pcs * self.pc_std[0] + self.pc_mean[0]

            if return_fields:
                for name, sl in self.pc_slices.items():
                    fields[name] = self.decoders[name](raw_pcs[..., sl])

            for index_name, (name, weights) in (indices or {}).items():
                block = raw_pcs[..., self.pc_slices[name]]
                index_values[index_name] = self.decoders[name].regional_mean(block, weights)

        return {"pcs": pcs, "fields": fields, "indices": index_values}