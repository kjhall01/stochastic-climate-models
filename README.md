# Neural stochastic climate model

Edit the SST path, split dates, and hyperparameters at the top of `scripts/main.py`, then run the experiment.

```bash
python -m pip install -e .
python scripts/main.py
```

You can also override the data path and epoch counts from the command line. Use `python -i` to inspect the fitted PCA, the final model, and the loss histories after training.

```bash
python -i scripts/main.py --sst-file /path/to/monthly_sst.nc
```

The script fits the monthly climatology and an independent `asnn.PCA` on training SST. It projects both periods onto those EOFs and uses the training PC scale throughout. The first training loop fits the one-month predictor by MSE and restores the best validation weights before estimating residual kick covariance. The second loop fine-tunes the predictor using the empirical Wasserstein-1 distance between the 1940–2014 training distribution of monthly Niño3.4 anomalies (with the default split) and eight 30-year stochastic rollouts. Each update samples new starts and kicks. To select a checkpoint, the script scores the same training target using fixed training-period initial states and noise. This in-sample calibration score also covers the original one-step checkpoint. The later period is used for one-step forecast validation.

## Working with the fitted model

In the interactive session, `pca`, `climatology`, `model`, `val_pcs`, and `weights` are available directly. To project another period, use the fitted PCA and pass its scores to the NSCM.

```python
anomalies = val_sst.groupby("time.month") - climatology
scores = pca.transform(anomalies)
pcs = model.standardize(model.join_pcs({"sst": scores}))

x0 = pcs.isel(time=-1, drop=True).detach().requires_grad_()
out = model.rollout(x0, 360, indices={"nino34": ("sst", weights)}, return_fields=False)
index = out["indices"]["nino34"]        # (lead,), including the initial state at lead 0
index.isel(lead=6).backward()
sensitivity = x0.grad                  # (pc,), with field and mode labels
```

For multiple fields, fit a separate PCA per field and pass the dictionary of labeled score arrays to `model.join_pcs(...)`. Each field can have its own spatial grid and number of modes. Call `model.fit_pc_scaling(...)` on the joint training scores. To decode physical maps or regional means, attach a `FieldDecoder` for each desired field using its raw training PC block and gridded anomalies, as in the SST script.

With a `member` dimension on the initial state, the index has dimensions `(member, lead)`. Set `return_fields=True` to also decode gridded anomalies. The direct regional projection and the weighted mean of decoded maps give the same index and gradients.
