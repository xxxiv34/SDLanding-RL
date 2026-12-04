import sys
import torch
import numpy as np

from importlib.metadata import version
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple

print("Python:", sys.version)
print("Python Path:", sys.executable)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("ML-Agents Envs:", version("mlagents-envs"))
print("CUDA Available:", torch.cuda.is_available())

print("Environment OK!")