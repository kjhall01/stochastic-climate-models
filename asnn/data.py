from torch.utils.data import TensorDataset
import xtorch as xt


class TimeWindowDataset(TensorDataset):
    """Views of consecutive times. Tensor batches use standard PyTorch collation."""
    def __init__(self, x, n):
        if isinstance(x, xt.DataArray):
            x = x.transpose("time", *(d for d in x.dims if d != "time")).data
        if not 0 <= n < len(x):
            raise ValueError("n must satisfy 0 <= n < len(x)")
        count = len(x) - n
        super().__init__(*(x[k:k + count] for k in range(n + 1)))
