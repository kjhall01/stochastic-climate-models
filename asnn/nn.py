import torch
from torch import nn
import xtorch as xt

from .arrays import tensor


class NN(nn.Module):
    """Apply a dense network along the named pc axis or the last tensor axis."""

    def __init__(self, input_features=36, hidden_layer_widths=(128,),
                 activation=nn.SiLU, output_features=36):
        super().__init__()
        widths = (input_features, *hidden_layer_widths, output_features)
        layers = []
        for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            if i:
                layers.append(activation())
            layers.append(nn.Linear(n_in, n_out))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        if not isinstance(x, xt.DataArray):
            return self.network(x)
        array = x.transpose(*(d for d in x.dims if d != "pc"), "pc")
        y = self.network(array.data)
        if y.shape == array.shape:
            return array.with_data(y).transpose(*x.dims)
        coords = {k: v for k, v in array.coords.items() if "pc" not in v.dims}
        return xt.DataArray(y, array.dims, coords).transpose(*x.dims)

    def rollout(self, ic, steps=3600):
        """Iterate a same-width network, including the initial state at lead zero."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if isinstance(ic, xt.DataArray):
            ic = ic.transpose(*(d for d in ic.dims if d != "pc"), "pc")
        x = tensor(ic)
        states = [x]
        for _ in range(steps):
            x = self.network(x)
            states.append(x)
        trajectory = torch.stack(states, dim=-2)
        if isinstance(ic, xt.DataArray):
            return xt.DataArray(trajectory, (*ic.dims[:-1], "lead", "pc"),
                                {**ic.coords, "lead": range(steps + 1)})
        return trajectory
