# src/data_loader.py
import pandas as pd
import os
import pickle
import logging


class SpatialDataLoader:
    def __init__(self, config, dataset_type='TDrive'):
        self.config = config
        self.dataset_type = dataset_type
        self.df = None
        self.context_maps = {}
        self.rounds_data_map = {}
        self.available_rounds = []
        self._load_data()
        logging.info(f"Successfully loaded {len(self.available_rounds)} rounds from {dataset_type} dataset.")

    def _load_data(self):
        # Select files based on dataset type
        if self.dataset_type.upper() == 'NYC':
            data_file = self.config.NYC_DATA_FILENAME
            maps_file = self.config.NYC_CONTEXT_FILENAME
        else:  # Default: TDrive
            data_file = self.config.PROCESSED_DATA_FILENAME
            maps_file = self.config.CONTEXT_MAPS_FILENAME

        processed_file_path = os.path.join(self.config.DATA_DIR, data_file)
        context_maps_path = os.path.join(self.config.DATA_DIR, maps_file)

        if os.path.exists(processed_file_path) and os.path.exists(context_maps_path):
            logging.info(f"Loading {self.dataset_type} data from {processed_file_path}")
            self.df = pd.read_parquet(processed_file_path)
            with open(context_maps_path, 'rb') as f:
                self.context_maps = pickle.load(f)
            # Pre-group by round_id for fast lookup
            self.rounds_data_map = {round_id: group for round_id, group in self.df.groupby('round_id')}
            self.available_rounds = sorted(self.rounds_data_map.keys())
        else:
            logging.error(f"Missing files for {self.dataset_type} at {self.config.DATA_DIR}")
            raise FileNotFoundError(f"Required files for {self.dataset_type} not found.")

    def get_round_data(self, round_id):
        """Return all records for a given round_id."""
        return self.rounds_data_map.get(round_id, pd.DataFrame())

    def get_context_info(self, grid_cell_id, timestamp):
        """
        Look up precomputed spatial importance and worker density for (grid_cell_id, hour).
        """
        if hasattr(timestamp, 'hour'):
            hour = timestamp.hour
        elif hasattr(timestamp, 'dt'):
            hour = timestamp.dt.hour.iloc[0] if not timestamp.empty else 0
        else:
            try:
                dt_obj = pd.to_datetime(timestamp)
                hour = dt_obj.hour
            except:
                hour = 0

        if hasattr(grid_cell_id, 'iloc'):
            grid_cell_id = grid_cell_id.iloc[0] if not grid_cell_id.empty else -1

        grid_cell_id = int(grid_cell_id)
        hour = int(hour)

        # Look up precomputed context statistics
        importance = self.context_maps.get((grid_cell_id, hour, 'importance'), 1.0)
        density = self.context_maps.get((grid_cell_id, hour, 'density'), 1.0)

        return importance, density


# --- Factory Helper ---
def get_dataloader(config, dataset_type='TDrive'):
    """
    Create a SpatialDataLoader instance for 'TDrive' or 'NYC'.
    """
    return SpatialDataLoader(config, dataset_type=dataset_type)