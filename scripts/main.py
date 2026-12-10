import asnn 
import xarray as xr 
from torch.optim import AdamW 
from torch.utils.data import DataLoader
import torch 
import pandas as pd 
from copy import deepcopy

EPOCHS = 3000
LR = 1e-4 
WD = 1e-4 
BATCH_SIZE = 16


da = xr.open_dataset("/Users/kylehall/Desktop/Data/era5/era5.sst.pacific.1x1.1940-2023.nc").sst
train_da = da.sel(time=slice(None, "2014-12-31"))
val_da = da.sel(time=slice("2015-01-01", None))

train_clim = train_da.groupby('time.month').mean()
train_anom = train_da.groupby('time.month') - train_clim
val_anom = val_da.groupby('time.month') - train_clim 

pca = asnn.PCA()
pca.fit(train_anom)

train_pcs = pca.transform(train_anom)
val_pcs = pca.transform(val_anom)

train_pcs_mean, train_pcs_std = train_pcs.mean(dim=0, keepdim=True), train_pcs.std(dim=0, keepdim=True)
train_pcs_scaled = (train_pcs - train_pcs_mean) / train_pcs_std 
val_pcs_scaled = (val_pcs - train_pcs_mean) / train_pcs_std 

train_dataset = asnn.TimeWindowDataset(train_pcs_scaled, 1)
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

val_dataset = asnn.TimeWindowDataset(val_pcs_scaled, 1)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)


nn = asnn.NN(input_features=5, output_features=5)


optimizer = AdamW(nn.parameters(), lr=LR, weight_decay=WD)

## Start with one-step training 
best_loss = float("inf")
train_losses, val_losses = [], []
for epoch in range(EPOCHS):
    nn.train() 
    train_loss, train_samples = 0.0, 0
    for t0, t1 in train_dataloader:
        t1_hat = nn.forward(t0)
        mse = (t1_hat - t1).square().mean()
        mse.backward()
        train_loss += ( mse.detach().cpu().numpy() * t0.shape[0] )
        train_samples += t0.shape[0]

    optimizer.step() 
    train_loss = train_loss / train_samples 
    train_losses.append(train_loss)

    nn.eval()
    val_loss, val_samples = 0.0, 0
    with torch.no_grad():
        for t0, t1 in val_dataloader:
            t1_hat = nn.forward(t0)
            mse = (t1_hat - t1).square().mean()
            val_loss += ( mse.detach().cpu().numpy() * t0.shape[0] )
            val_samples += t0.shape[0]
    val_loss = val_loss / val_samples 
    val_losses.append(val_loss)

    if val_loss < best_loss:
        best_loss, best_state = val_loss, deepcopy(nn.state_dict())

    print(f"{pd.Timestamp.now()} | Epoch {epoch+1:>02f} | train mse: {train_loss:>0.02f} | val mse: {val_loss:>0.02f}")

# restore best checkpoint
print("Best Val Loss: ", best_loss)
nn.load_state_dict(best_state)



