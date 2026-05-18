import numpy as np


def seed_everything(seed=42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


RAW_INPUT_COLUMNS = [
    "Fe", "Cr", "C", "N", "O", "S", "P", "Nb", "Al", "Si", "Ni", "Cu", "Mo", "Mn",
    "Zr", "Y", "Co", "V", "La", "Annealing_TEMP", "Annealing_TIME", "Aging_TEMP", "Aging_TIME",
]


TARGET_COLUMN_ALIASES = {
    "YS": ["YS", "屈服强度/Mpa"],
    "TS": ["TS", "抗拉强度/Mpa"],
    "EL": ["EL", "延伸率/%"],
    "IP": ["IP", "-40℃冲击功/J"],
    "JS": ["JS", "饱和磁感应强度Bs/T"],
    "Hc": ["Hc", "矫顽力Hc/(A/m)"],
}


DEFAULT_TARGET_CONFIGS = {
    "YS": {"sheet": "YS_TS_EL", "x_slice": ("raw_columns",), "y_col": "YS"},
    "TS": {"sheet": "YS_TS_EL", "x_slice": ("raw_columns",), "y_col": "TS"},
    "EL": {"sheet": "YS_TS_EL", "x_slice": ("raw_columns",), "y_col": "EL"},
    "IP": {"sheet": "IP", "x_slice": ("raw_columns",), "y_col": "IP"},
    "JS": {"sheet": "JS", "x_slice": ("raw_columns",), "y_col": "JS"},
    "Hc": {"sheet": "JS", "x_slice": ("raw_columns",), "y_col": "Hc"},
}
