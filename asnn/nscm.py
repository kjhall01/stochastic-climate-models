from dataclasses import dataclass

import numpy as np
import torch
import xtorch as xt
from torch import nn

from .arrays import as_field, tensor
from .nn import NN


@dataclass(frozen=True)
class Field:
    name: str
    path: str = ""
    n_pcs: int = 5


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

        anomalies = as_field(anomalies)
        self.dims = tuple(d for d in anomalies.dims if d != "time")
        anomalies = anomalies.transpose("time", *self.dims)
        self.shape = anomalies.shape[1:]
        self.grid = anomalies.isel(time=0, drop=True).coords.to_dataset()
        self.pc_labels = pcs.coords["pc"] if isinstance(pcs, xt.DataArray) else range(pcs.shape[-1])
        pcs = tensor(pcs)
        # Fit the decoder in double precision, including on hosts without GPU float64.
        x = pcs.detach().to(device="cpu", dtype=torch.float64)
        y = anomalies.data.detach().to(device="cpu", dtype=torch.float64).reshape(len(x), -1)
        cells = torch.where(torch.isfinite(y).all(dim=0))[0]
        if cells.numel() == 0:
            raise ValueError("No spatial cells are finite throughout the training period")
        design = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
        coef = torch.linalg.pinv(design) @ y[:, cells]
        self.register_buffer("cells", cells.to(pcs.device))
        self.register_buffer("offset", coef[0].to(pcs))
        self.register_buffer("basis", coef[1:].to(pcs))

    def valid_mask(self):
        valid = torch.zeros(self.shape, device=self.cells.device, dtype=torch.bool)
        valid.view(-1)[self.cells] = True
        return xt.DataArray(valid, self.dims, self.grid.coords)

    def _basis(self):
        return xt.DataArray(self.basis, ("pc", "cell"), {"pc": self.pc_labels})

    def forward(self, pcs):
        """Decode raw PCs to gridded anomalies with NaN outside the training mask."""
        if isinstance(pcs, xt.DataArray):
            valid = xt.dot(pcs, self._basis(), dim="pc")
        else:
            valid = pcs @ self.basis
        values = tensor(valid) + self.offset
        flat = values.new_full((*values.shape[:-1], int(np.prod(self.shape))), float("nan"))
        field = flat.index_copy(-1, self.cells, values).reshape(*values.shape[:-1], *self.shape)
        if isinstance(valid, xt.DataArray):
            coords = {k: v for k, v in valid.coords.items() if "cell" not in v.dims}
            return xt.DataArray(field, (*valid.dims[:-1], *self.dims), {**coords, **self.grid.coords})
        return field

    def regional_mean(self, pcs, weights):
        """Project directly to the weighted regional mean without expanding forecast maps."""
        weights = as_field(weights).transpose(*self.dims)
        for dim in self.dims:
            if not weights.coords[dim].to_index().equals(self.grid.indexes[dim]):
                raise ValueError(f"Index weights have a coordinate mismatch on {dim}")
        w = weights.data.to(self.basis).flatten()[self.cells]
        if not torch.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("Use finite, nonnegative area weights with positive valid area")
        w = w / w.sum()
        coeff = self.basis @ w
        if isinstance(pcs, xt.DataArray):
            coeff = xt.DataArray(coeff, "pc", {"pc": self.pc_labels})
            return xt.dot(pcs, coeff, dim="pc") + self.offset @ w
        return pcs @ coeff + self.offset @ w


class NeuralStochasticClimateModel(nn.Module):
    def __init__(self, config: NSCMConfig):
        super().__init__()
        self.config = config
        self.fields = config.fields
        names = [field.name for field in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("Each field must have a unique name")
        if any(field.n_pcs < 1 for field in self.fields):
            raise ValueError("Each field must retain at least one PC")

        self.pc_slices = {}
        start = 0
        for field in self.fields:
            stop = start + field.n_pcs
            self.pc_slices[field.name] = slice(start, stop)
            start = stop

        self.pc_labels = [f"{f.name}:{i + 1}" for f in self.fields for i in range(f.n_pcs)]
        self.predictor = NN(input_features=start, output_features=start)

        self.register_buffer("pc_mean", None)
        self.register_buffer("pc_std", None)
        self.register_buffer("pc_weights", None)
        self.register_buffer("error_cov", None)
        self.register_buffer("kick_factor", None)

        self.decoders = nn.ModuleDict()

    def forward(self, pcs):
        """Advance the joint standardized PC state by one month."""
        if isinstance(pcs, xt.DataArray):
            ordered = self._order_pcs(pcs)
            return ordered.with_data(self.predictor(ordered.data)).transpose(*pcs.dims)
        return self.predictor(pcs)

    def _order_pcs(self, pcs):
        if "pc" not in pcs.dims or pcs.coords["pc"].values.tolist() != self.pc_labels:
            raise ValueError("PC labels or their order differ from the configured fields")
        return pcs.transpose(*(d for d in pcs.dims if d != "pc"), "pc")

    def _pc_vector(self, values):
        return xt.DataArray(values.reshape(-1), "pc", {"pc": self.pc_labels})

    def join_pcs(self, scores):
        """Join externally projected [time, mode] fields into the configured [time, pc] state."""
        blocks = []
        for field in self.fields:
            block = as_field(scores[field.name]).transpose("time", "mode")
            if block.coords["mode"].values.tolist() != list(range(1, field.n_pcs + 1)):
                raise ValueError(f"{field.name}: expected ordered modes 1 through {field.n_pcs}")
            time = block.coords["time"]
            months = (12 * time.dt.year + time.dt.month).values
            if not blocks:
                if (np.diff(months) != 1).any():
                    raise ValueError("Expected one observation per consecutive calendar month")
                reference_months, reference_time = months, time
            elif not np.array_equal(months, reference_months):
                raise ValueError(f"{field.name} covers different months from {self.fields[0].name}")
            blocks.append(xt.DataArray(
                block.data.to(next(self.predictor.parameters())), ("time", "pc"),
                {"time": reference_time, "pc": self.pc_labels[self.pc_slices[field.name]]},
            ))
        return blocks[0] if len(blocks) == 1 else xt.concat(blocks, dim="pc")

    @torch.no_grad()
    def fit_pc_scaling(self, train_pcs):
        """Fit scaling and field weights on joint training scores, then standardize them."""
        if isinstance(train_pcs, xt.DataArray):
            train_pcs = self._order_pcs(train_pcs).transpose("time", "pc")
        values = tensor(train_pcs)
        if values.ndim != 2 or values.shape[1] != len(self.pc_labels) or len(values) < 2:
            raise ValueError("Expected at least two months of joint training PCs")
        if isinstance(train_pcs, xt.DataArray):
            mean = train_pcs.mean("time", skipna=False).data.unsqueeze(0)
            std = train_pcs.std("time", ddof=1, skipna=False).data.unsqueeze(0)
        else:
            mean = values.mean(dim=0, keepdim=True)
            std = values.std(dim=0, keepdim=True)
        if not (torch.isfinite(std) & (std > 0)).all():
            raise ValueError("Each retained training PC needs a finite, positive standard deviation")
        self.pc_mean, self.pc_std = mean, std
        blocks = []
        for field in self.fields:
            variance = std[0, self.pc_slices[field.name]].square()
            blocks.append(variance / variance.sum())
        self.pc_weights = torch.cat(blocks) / len(blocks)
        self.error_cov = self.kick_factor = None
        return self.standardize(train_pcs)

    def standardize(self, pcs):
        """Apply the fitted training scale to externally projected joint PCs."""
        if self.pc_std is None:
            raise RuntimeError("Call fit_pc_scaling with training scores first")
        if isinstance(pcs, xt.DataArray):
            return (pcs - self._pc_vector(self.pc_mean)) / self._pc_vector(self.pc_std)
        return (pcs - self.pc_mean[0]) / self.pc_std[0]

    def weighted_mse(self, prediction, target):
        if isinstance(prediction, xt.DataArray):
            return ((prediction - target).square() * self._pc_vector(self.pc_weights)).sum(
                "pc", skipna=False).mean(skipna=False)
        return ((prediction - target).square() * self.pc_weights).sum(dim=-1).mean()

    @torch.no_grad()
    def fit_error_covariance(self, pcs, months=None):
        """Fit joint residual covariance in standardized PC coordinates."""
        self.eval()
        labeled = isinstance(pcs, xt.DataArray)
        if labeled:
            pcs = self._order_pcs(pcs).transpose("time", "pc")
            if hasattr(months, "coords") and not months.coords["time"].to_index().equals(
                    pcs.coords["time"].to_index()):
                raise ValueError("Covariance month labels must match the PC times")
            pcs = pcs.data
        errors = (pcs[1:] - self(pcs[:-1])).cpu().double()

        if months is None:
            groups = [errors]
        else:
            if hasattr(months, "coords"):
                months = as_field(months).data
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
        if labeled:
            return xt.DataArray(self.error_cov, ("group", "pc", "pc_to"),
                                {"group": [0] if months is None else range(1, 13),
                                 "pc": self.pc_labels, "pc_to": self.pc_labels})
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

        ordered = self._order_pcs(pcs) if isinstance(pcs, xt.DataArray) else pcs
        noise = torch.randn(ordered.shape, dtype=pcs.dtype, device=pcs.device, generator=generator)
        kick = noise @ factor.T
        return ordered.with_data(kick).transpose(*pcs.dims) if isinstance(pcs, xt.DataArray) else kick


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
            raise RuntimeError("Call fit_pc_scaling before calling rollout")
        labeled = isinstance(x0, xt.DataArray)
        if labeled:
            x0 = self._order_pcs(x0)
            if "lead" in x0.dims:
                raise ValueError("Initial states must not already have a lead dimension")
        if x0.ndim not in (1, 2) or x0.shape[-1] != self.pc_std.shape[-1]:
            raise ValueError("x0 must have shape [pc] or [member, pc]")
        if start_month is not None and start_month not in range(1, 13):
            raise ValueError("start_month must be an integer from 1 to 12")

        # Run the monthly recurrence on the underlying tensors. Its axes never change.
        x = tensor(x0)
        states = [x]

        for lead in range(1, steps + 1):
            x = self(x)
            if stochastic:
                target_month = None
                if start_month is not None:
                    target_month = (start_month - 1 + lead) % 12 + 1
                x = x + self.sample_kick(x, target_month=target_month, generator=generator)
            states.append(x)

        pcs = torch.stack(states, dim=-2)
        if labeled:
            dims = (*x0.dims[:-1], "lead", "pc")
            pcs = xt.DataArray(pcs, dims, {**x0.coords, "lead": range(steps + 1)}, name="pcs")
        fields, index_values = {}, {}
        if return_fields or indices:
            if labeled:
                raw = pcs * self._pc_vector(self.pc_std) + self._pc_vector(self.pc_mean)
            else:
                raw = pcs * self.pc_std[0] + self.pc_mean[0]
            if return_fields:
                for name, decoder in self.decoders.items():
                    sl = self.pc_slices[name]
                    block = raw.isel(pc=sl) if labeled else raw[..., sl]
                    fields[name] = decoder(block)
            for index_name, (name, weights) in (indices or {}).items():
                sl = self.pc_slices[name]
                block = raw.isel(pc=sl) if labeled else raw[..., sl]
                index_values[index_name] = self.decoders[name].regional_mean(block, weights)

        return {"pcs": pcs, "fields": fields, "indices": index_values}
