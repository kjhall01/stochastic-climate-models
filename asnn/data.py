from torch.utils.data import DataLoader, TensorDataset


class TimeWindowDataset(TensorDataset):
    def __init__(self, x, n):
        if not 0 <= n < len(x):
            raise ValueError("n must satisfy 0 <= n < len(x)")
        count = len(x) - n
        super().__init__(*(x[k : k + count] for k in range(n + 1)))