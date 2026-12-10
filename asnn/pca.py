import xarray as xr 
from torch.linalg import svd 
import torch
import numpy as np

class PCA(torch.nn.Module):
    def __init__(
        self,
        n_components: int = 5,
        deterministic: bool = True
    ):
        super().__init__()
        self.n_components = n_components 
        self.deterministic = deterministic

    def fit(
        self,
        da: xr.DataArray, 
        lat: str  = 'latitude', 
        lon: str = 'longitude', 
        time: str = 'time' 
    ):
        if self.deterministic:
            torch.manual_seed(12345) 

        self.lat_name = lat
        self.lon_name = lon
        self.time_name = time
        self.grid_coords = {lat: da[lat], lon: da[lon]}

        lat_rad = np.deg2rad(da[lat])
        weights = np.sqrt(np.cos(lat_rad).clip(min=0))
        self.weights = weights 
        
        weighted_da = da * weights
        stacked = weighted_da.stack(point=(lat, lon))

        cleaned = stacked.dropna('point', how='any').transpose(time, 'point')
        self.valid_points = cleaned.point

        torch_data = torch.tensor(cleaned.values, dtype=torch.float32)
        self.register_buffer("means", torch_data.mean(dim=0, keepdim=True))
        centered = torch_data - self.means 
        U, S, Vh = svd(centered, full_matrices=False)

        eigenvalues = ((S ** 2) / (centered.shape[0] - 1))        # Variance per mode
        self.register_buffer("explained_var_ratio", (eigenvalues / eigenvalues.sum())[:self.n_components] )
        self.register_buffer("eigenvalues", eigenvalues[:self.n_components])

        self.register_buffer("weighted_eofs", Vh.T[:, :self.n_components])           # Spatial patterns: (n_space, k)
        self.register_buffer("pcs", (U * S)[:, :self.n_components])           # Temporal amplitudes: (n_time, k)


        self.eofs = xr.DataArray(
            self.weighted_eofs[:, :self.n_components].cpu().numpy(),
            coords={'point': cleaned.point, 'mode': torch.arange(1, self.n_components + 1)},
            dims=['point', 'mode']
        ).unstack('point').reindex_like(da) / weights 


    def transform(self, da: xr.DataArray, return_xr: bool = False):
        """Project new data onto the fitted EOFs to get Principal Components (PCs)."""
        # Apply training weights and select the exact same valid spatial points
        weighted_da = da * self.weights
        stacked = weighted_da.stack(point=(self.lat_name, self.lon_name))
        cleaned = stacked.sel(point=self.valid_points).transpose(self.time_name, 'point')

        # Center using the training mean and project onto orthonormal weighted EOFs
        x = torch.as_tensor(
            cleaned.values, dtype=self.means.dtype, device=self.means.device
        )
        centered = x - self.means
        pcs = centered @ self.weighted_eofs  # Shape: (new_time, n_components)

        return xr.DataArray(
            pcs.cpu().numpy(),
            coords={
                self.time_name: da[self.time_name],
                'mode': np.arange(1, self.n_components + 1),
            },
            dims=[self.time_name, 'mode'],
        ) if return_xr else pcs 
    

    def inverse_transform(self, pcs: xr.DataArray, return_xr: bool = False):
        """Reconstruct the spatial field from Principal Components (PCs)."""
        pcs_ordered = pcs.transpose(self.time_name, 'mode')
        pcs_tensor = torch.as_tensor(
            pcs_ordered.values, dtype=self.means.dtype, device=self.means.device
        )

        # Reconstruct weighted field and add back the weighted training mean
        reconstructed_weighted = (pcs_tensor @ self.weighted_eofs.T) + self.means

        # Unstack back to (time, lat, lon), restore borders, and remove area weights
        safe_weights = self.weights.where(self.weights > 0)
        reconstructed_da = (
            xr.DataArray(
                reconstructed_weighted.cpu().numpy(),
                coords={
                    self.time_name: pcs_ordered[self.time_name],
                    'point': self.valid_points,
                },
                dims=[self.time_name, 'point'],
            )
            .unstack('point')
            .reindex(self.grid_coords)
            / safe_weights
        )

        return reconstructed_da.transpose(
            self.time_name, self.lat_name, self.lon_name
        ) if return_xr else torch.as_tensor(
            reconstructed_da.stack(point=(self.lat_name, self.lon_name))
            .sel(point=self.valid_points).transpose(self.time_name, 'point').values,
            dtype=self.means.dtype, device=self.means.device
        )



if __name__ == "__main__":
    import matplotlib.pyplot as plt 
    import cartopy.crs as ccrs 
    import xarray as xr 

    da = xr.open_dataset("/Users/kylehall/Desktop/Data/era5/era5.sst.pacific.1x1.1940-2023.nc").sst 
    da = da.groupby('time.month') - da.groupby('time.month').mean()


    pca = PCA(n_components=5)
    pca.fit(da)

    p = pca.eofs.plot(col='mode', col_wrap=2, subplot_kws={'projection': ccrs.PlateCarree(central_longitude=180)})
    for ax in p.axes.flat:
        ax.coastlines() 
    plt.show() 