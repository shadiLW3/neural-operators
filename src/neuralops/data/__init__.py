from neuralops.data.burgers import BurgersConfig, generate_burgers, solve_burgers
from neuralops.data.darcy import DarcyConfig, generate_darcy, solve_darcy
from neuralops.data.grf import grf_neumann_2d, grf_periodic_1d
from neuralops.data.io import load_dataset, save_dataset

__all__ = [
    "BurgersConfig",
    "DarcyConfig",
    "generate_burgers",
    "generate_darcy",
    "grf_neumann_2d",
    "grf_periodic_1d",
    "load_dataset",
    "save_dataset",
    "solve_burgers",
    "solve_darcy",
]
