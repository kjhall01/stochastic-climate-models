import torch
import xtorch as xt

from .arrays import as_field


class PCA(torch.nn.Module):
    """Latitude-weighted EOFs on a fixed rectilinear grid and training ocean mask."""

    def __init__(self, n_components=5, deterministic=True):
        super().__init__()
        self.n_components = n_components
        self.deterministic = deterministic
        for key in ("means", "weighted_eofs", "pcs", "eigenvalues", "explained_var_ratio"):
            self.register_buffer(key, None)

    @torch.no_grad()
    def fit(self, da, lat="latitude", lon="longitude", time="time"):
        self._native = isinstance(da, xt.DataArray)
        da = as_field(da).transpose(time, lat, lon)
        if self.deterministic:
            torch.manual_seed(12345)
        self.lat_name, self.lon_name, self.time_name = lat, lon, time
        self.grid_coords = {d: da.coords[d] for d in (lat, lon)}
        latitude = xt.DataArray.from_xarray(da.coords[lat], device=da.device,
                                            dtype=torch.float32 if da.device.type == "mps" else torch.float64)
        self._weights = torch.sqrt(torch.clamp(torch.cos(torch.deg2rad(latitude)), min=0))
        stacked = (da * self._weights).stack(point=(lat, lon))
        clean = stacked.dropna("point").to(torch.float32)
        if clean.sizes[time] < 2 or not 1 <= self.n_components <= min(clean.shape):
            raise ValueError("PCA needs two times and enough times and valid cells for n_components")
        self.valid_points = clean.coords["point"]
        x = clean.data
        self.means = x.mean(dim=0, keepdim=True)
        u, s, vh = torch.linalg.svd(x - self.means, full_matrices=False)
        variances = s.square() / (x.shape[0] - 1)
        self.eigenvalues = variances[:self.n_components]
        self.explained_var_ratio = self.eigenvalues / variances.sum()
        self.weighted_eofs = vh[:self.n_components].T.contiguous()
        self.pcs = u[:, :self.n_components] * s[:self.n_components]
        return self

    @property
    def weights(self):
        return self._weights if self._native else self._weights.to_xarray()

    def _basis(self):
        coords = dict(self.valid_points.coords)
        coords["mode"] = range(1, self.n_components + 1)
        return xt.DataArray(self.weighted_eofs, ("point", "mode"), coords)

    def _mean(self):
        return xt.DataArray(self.means[0], ("point",), self.valid_points.coords)

    def _latitude_weights(self, device):
        dtype = torch.float32 if device.type == "mps" else self._weights.dtype
        return self._weights.to(device=device, dtype=dtype)

    def _unweight(self, field):
        weights = self._latitude_weights(field.device)
        return field.unstack("point").reindex(self.grid_coords) / weights.where(weights > 0)

    @property
    def eofs(self):
        field = self._unweight(self._basis()).transpose("mode", self.lat_name, self.lon_name)
        return field if self._native else field.to_xarray()

    def transform(self, da, return_xr=False):
        native = isinstance(da, xt.DataArray)
        da = as_field(da).transpose(self.time_name, self.lat_name, self.lon_name)
        stacked = (da * self._latitude_weights(da.device)).stack(point=(self.lat_name, self.lon_name))
        clean = stacked.sel(point=self.valid_points.to_index()).to(self.means)
        scores = xt.dot(clean - self._mean(), self._basis(), dim="point")
        if return_xr:
            return scores.to_xarray(detach=True)
        return scores if native else scores.data

    def inverse_transform(self, pcs, return_xr=False):
        """Decode labeled modes; arbitrary leading dimensions and gradients are retained."""
        native = isinstance(pcs, xt.DataArray)
        pcs = as_field(pcs).to(self.means)
        values = xt.dot(pcs, self._basis(), dim="mode") + self._mean()
        field = self._unweight(values)
        if return_xr:
            return field.to_xarray(detach=True)
        if native:
            return field
        return field.stack(point=(self.lat_name, self.lon_name)).sel(
            point=self.valid_points.to_index()).transpose(self.time_name, "point").data.to(self.means)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs

    path = "/Users/kylehall/Desktop/Data/era5/era5.sst.pacific.1x1.1940-2023.nc"
    with xt.open_dataset(path) as ds:
        groups = ds.sst.groupby("time.month")
        pca = PCA().fit(groups - groups.mean("time"))
    p = pca.eofs.to_xarray().plot(col="mode", col_wrap=2,
                                  subplot_kws={"projection": ccrs.PlateCarree(central_longitude=180)})
    for ax in p.axes.flat:
        ax.coastlines()
    plt.show()
