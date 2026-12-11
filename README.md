# Neural stochastic climate model

Install the package and run the two-stage monthly SST experiment.

```bash
python -m pip install -e .
python scripts/main.py --sst-file /path/to/monthly_sst.nc
```

The script fits a one-month predictor in standardized PC space, estimates its residual covariance, and fine-tunes it with eight 30-year stochastic rollouts per epoch. The rollout loss is the empirical Wasserstein-1 distance between the observed and simulated monthly Niño3.4 SST anomalies. The validation score uses fixed initial states and kicks and can select the original one-step checkpoint.

## Working with labeled fields

The fitted model accepts `xtorch.DataArray` inputs. PCs carry a `time` dimension and a `pc` dimension with labels such as `sst:1`. A multi-field model accepts a mapping of field names to arrays on their own grids, with one sample per common calendar month.

```python
import xtorch as xt
from asnn.nino34 import nino34_weights
from scripts.main import train

path = "/path/to/monthly_sst.nc"
model = train(path)
with xt.open_dataset(path) as ds:
    pcs = model.transform(ds["sst"])

x0 = pcs.isel(time=-1, drop=True).detach().requires_grad_()
weights = nino34_weights(model.decoders["sst"])
out = model.rollout(x0, 360, indices={"nino34": ("sst", weights)}, return_fields=False)
index = out["indices"]["nino34"]        # (lead,), including the initial state at lead 0
index.isel(lead=6).backward()
sensitivity = x0.grad                  # (pc,), with the original field and mode labels
```

With a `member` dimension on the initial state, the index has dimensions `(member, lead)`. Set `return_fields=True` to also decode gridded physical anomalies. The direct regional projection and the weighted mean of decoded maps give the same index and gradients.

NetCDF reading, climatologies, EOF projections and diagnostics use xtorch. PyTorch handles dense linear algebra, minibatch collation, the neural network and its optimizer. The monthly recurrence stacks tensors and attaches coordinates once per trajectory. Existing xarray inputs to PCA and NSCM preprocessing still produce tensor PC scores, and tensor initial states still produce tensor rollouts.
