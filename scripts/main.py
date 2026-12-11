import argparse

import torch
import xtorch as xt

from asnn.nino34 import fit_nino34_distribution
from asnn.nscm import Field, NSCMConfig, NeuralStochasticClimateModel


DEFAULT_SST = "/Users/kylehall/Desktop/Data/era5/era5.sst.pacific.1x1.1940-2023.nc"


def train(sst_file=DEFAULT_SST, *, one_step_epochs=3000, rollout_epochs=100,
          members=8, rollout_lr=1e-5):
    cfg = NSCMConfig(fields=(Field("sst", sst_file, 5),))
    model = NeuralStochasticClimateModel(cfg)
    with xt.open_dataset(sst_file) as ds:
        with ds.sel(time=slice(None, cfg.train_end)) as subset:
            train_sst = subset.sst
        with ds.sel(time=slice(cfg.val_start, None)) as subset:
            val_sst = subset.sst
        train_pcs = model.fit_preprocessing(train_sst)
        val_pcs = model.transform(val_sst)

        # Preserve the original script's equal-PC one-step MSE.
        model.fit_one_step_pcs(train_pcs, val_pcs, epochs=one_step_epochs,
                               loss_fn=torch.nn.functional.mse_loss)
        model.rollout_history = fit_nino34_distribution(
            model, train_pcs, train_sst, val_pcs, val_sst,
            steps=30 * 12, members=members, epochs=rollout_epochs, lr=rollout_lr,
        )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the one-step NSCM, then match the Niño3.4 distribution.")
    parser.add_argument("--sst-file", default=DEFAULT_SST)
    parser.add_argument("--one-step-epochs", type=int, default=3000)
    parser.add_argument("--rollout-epochs", type=int, default=100)
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--rollout-lr", type=float, default=1e-5)
    train(**vars(parser.parse_args()))
