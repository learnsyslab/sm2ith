# Minor modification based on original implementation by Adam Heins
# ref: https://github.com/utiasDSL/dsl__projects__tray_balance/blob/master/upright_core/src/upright_core/logging.py

import numpy as np
import yaml

class DataLogger:
    """Log data for later saving and viewing."""

    def __init__(self, config):
        self.config = config
        self.data = {}

    def add(self, key, value):
        """Add a single value named `key`."""
        if key in self.data:
            raise ValueError(f"Key {key} already in the data log.")
        self.data[key] = value

    def append(self, key, value):
        """Append a values to the list named `key`."""
        # copy to an array (also copies if value is already an array, which is
        # what we want)
        a = np.array(value)

        # append to list or start a new list if this is the first value under
        # `key`
        if key in self.data:
            if a.shape != self.data[key][-1].shape:
                raise ValueError("Data must all be the same shape.")
            self.data[key].append(a)
        else:
            self.data[key] = [a]

    def _convert_numpy_to_list(self, obj):
        """Recursively convert numpy arrays to lists for YAML serialization."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_to_list(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_to_list(item) for item in obj]
        else:
            return obj

    def save(self, dir_path, name="data"):
        """Save the data and configuration to a timestamped directory."""
        if not dir_path.exists():
            dir_path.mkdir(parents=True)

        data_path = dir_path / "data.npz"
        config_path = dir_path / "config.yaml"

        self.data["dir_path"] = str(dir_path)

        # save the recorded data
        np.savez_compressed(data_path, **self.data)

        # save the configuration used for this run
        with open(config_path, "w") as f:
            config_serializable = self._convert_numpy_to_list(self.config)
            yaml.safe_dump(config_serializable, stream=f, default_flow_style=False)# Convert numpy arrays to lists for YAML serialization
           

        print(f"Saved data to {dir_path}.")










