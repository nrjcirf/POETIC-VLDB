# src/preprocess_tdrive.py
import pandas as pd
import numpy as np
import glob
import os
import pickle
from tqdm import tqdm


class PreprocessingConfig:
    # Default raw T-Drive trajectory folder (override via TDRIVE_RAW_DIR env var)
    INPUT_FOLDER = os.environ.get('TDRIVE_RAW_DIR', os.path.join('data', 'raw_tdrive'))

    # Processed outputs saved under ./data for spatial data loader
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data')
    OUTPUT_DATA_FILE = os.path.join(OUTPUT_DIR, 'processed_tdrive.parquet')
    OUTPUT_CONTEXT_FILE = os.path.join(OUTPUT_DIR, 'context_maps.pkl')

    BEIJING_BOUNDS = {
        'min_lon': 116.0, 'max_lon': 116.8,
        'min_lat': 39.7, 'max_lat': 40.2
    }
    GRID_CELL_SIZE_METERS = 500


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371
    lat1_rad, lon1_rad = np.radians(lat1), np.radians(lon1)
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def gps_to_grid_id(lat, lon, bounds, cell_size_m):
    lat_degree_per_cell = (cell_size_m / 1000) / 111.0
    lon_degree_per_cell = (cell_size_m / 1000) / (
            111.0 * np.cos(np.radians(bounds['min_lat'])))
    row = int((lat - bounds['min_lat']) / lat_degree_per_cell)
    col = int((lon - bounds['min_lon']) / lon_degree_per_cell)
    return row, col


def preprocess_tdrive(config):
    print("--- Starting T-Drive Preprocessing ---")
    print(f"Input directory: {config.INPUT_FOLDER}")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Step 1: Merge trajectory text files
    all_files = glob.glob(os.path.join(config.INPUT_FOLDER, '*.txt'))
    if not all_files:
        print(f"Error: No .txt files found in {config.INPUT_FOLDER}")
        return

    df_list = []
    for filename in tqdm(all_files, desc="Merging files"):
        try:
            df_single = pd.read_csv(
                filename, header=None,
                names=['worker_id', 'timestamp', 'longitude', 'latitude'],
                dtype={'worker_id': str}
            )
            df_list.append(df_single)
        except Exception as e:
            print(f"Failed to read {filename}: {e}")

    df = pd.concat(df_list, ignore_index=True)

    # Step 2: Clean & filter bounding box
    print("[Step 2/5] Cleaning trajectories...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    bounds = config.BEIJING_BOUNDS
    df = df[(df['latitude'].between(bounds['min_lat'], bounds['max_lat'])) & (
        df['longitude'].between(bounds['min_lon'], bounds['max_lon']))]
    df = df.sort_values(by=['worker_id', 'timestamp']).reset_index(drop=True)

    # Step 3: Feature engineering
    print("[Step 3/5] Computing kinematic features...")
    df['lat_prev'] = df.groupby('worker_id')['latitude'].shift(1)
    df['lon_prev'] = df.groupby('worker_id')['longitude'].shift(1)
    df['time_prev'] = df.groupby('worker_id')['timestamp'].shift(1)
    same_worker = df['worker_id'] == df['worker_id'].shift(1)

    df.loc[same_worker, 'distance_km'] = haversine_distance(
        df.loc[same_worker, 'lat_prev'], df.loc[same_worker, 'lon_prev'],
        df.loc[same_worker, 'latitude'], df.loc[same_worker, 'longitude']
    )
    df['distance_km'] = df['distance_km'].fillna(0)
    df.loc[same_worker, 'time_diff_s'] = (
                df.loc[same_worker, 'timestamp'] - df.loc[same_worker, 'time_prev']).dt.total_seconds()
    df['time_diff_s'] = df['time_diff_s'].fillna(0)
    df['speed'] = np.where(df['time_diff_s'] > 0, df['distance_km'] / (df['time_diff_s'] / 3600), 0)
    df['speed'] = np.clip(df['speed'], 0, 150)

    # Compute round_id (5-min intervals)
    df['round_id'] = (df['timestamp'].astype(np.int64) // 10 ** 9 // 300).astype(int)

    # Spatial grid mapping with collision-safe index
    grid_coords = df.apply(
        lambda row: gps_to_grid_id(row['latitude'], row['longitude'], bounds, config.GRID_CELL_SIZE_METERS), axis=1)
    df['grid_row'] = grid_coords.apply(lambda x: x[0])
    df['grid_col'] = grid_coords.apply(lambda x: x[1])
    df['grid_cell_id'] = df['grid_row'] * 10000 + df['grid_col']

    # Step 4: Build context maps (grid_cell_id, hour, metric)
    print("[Step 4/5] Building spatial-temporal context maps...")
    df['hour'] = df['timestamp'].dt.hour
    importance_series = df.groupby(['grid_cell_id', 'hour']).size()
    density_series = df.groupby(['grid_cell_id', 'hour'])['worker_id'].nunique()

    context_maps = {}
    for (gid, hr), val in importance_series.items():
        context_maps[(int(gid), int(hr), 'importance')] = float(val)

    for (gid, hr), val in density_series.items():
        context_maps[(int(gid), int(hr), 'density')] = float(val)

    # Step 5: Save processed dataset & context maps
    print(f"[Step 5/5] Saving outputs to {config.OUTPUT_DIR}...")
    final_df = df[['round_id', 'worker_id', 'timestamp', 'latitude', 'longitude', 'speed', 'grid_cell_id']].copy()
    final_df.to_parquet(config.OUTPUT_DATA_FILE, index=False)
    with open(config.OUTPUT_CONTEXT_FILE, 'wb') as f:
        pickle.dump(context_maps, f)

    print(f"Preprocessing complete. Output written to: {config.OUTPUT_DATA_FILE}")


if __name__ == '__main__':
    config = PreprocessingConfig()
    preprocess_tdrive(config)