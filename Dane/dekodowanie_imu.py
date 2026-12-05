import numpy as np
import pandas as pd
from pathlib import Path

def decode_file(file_path):
    raw_bytes = file_path.read_bytes()

    bytes_per_record = 68
    if len(raw_bytes) % bytes_per_record:
        raise ValueError(
            f'Rozmiar pliku ({len(raw_bytes)} bajtów) nie jest wielokrotnością '
            f'długości rekordu ({bytes_per_record} bajtów).'
        )

    records = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, bytes_per_record)
    words = np.frombuffer(raw_bytes, dtype='>i2').reshape(-1, bytes_per_record // 2)

    columns = {}
    sensor_names = ('A', 'B', 'C', 'D')
    axis_names = ('ax', 'ay', 'az', 'gx', 'gy', 'gz')

    # Każdy moduł GY-91 zapisuje 6 osi, 2 bajty temperatury i kolejne 6 bajtów osi.
    for sensor_index, sensor_name in enumerate(sensor_names):
        word_offset = sensor_index * 7
        for axis_index, axis_name in enumerate(axis_names):
            word_index = axis_index if axis_index < 3 else axis_index + 1
            columns[f'{sensor_name}_{axis_name}'] = words[:, word_offset + word_index]
        columns[f'{sensor_name}_temp_raw'] = words[:, word_offset + 3]

    # Trzy bajty barometru dla każdego modułu są zapisane na końcu rekordu.
    barometer_offset = 4 * 14
    for sensor_index, sensor_name in enumerate(sensor_names):
        for byte_index, register_name in enumerate(('H', 'L', 'X')):
            columns[f'{sensor_name}_bar_{register_name}'] = records[
                :, barometer_offset + sensor_index * 3 + byte_index
            ]

    return pd.DataFrame(columns)


data_dir = Path(__file__).parent / 'Raw_data'
input_files = sorted(data_dir.glob('Solo_IMU_*.csv'))
if not input_files:
    raise FileNotFoundError(f'Nie znaleziono plików IMU w katalogu: {data_dir}')

output_dir = Path(__file__).parent / 'Raw_data_decoded'
output_dir.mkdir(exist_ok=True)

for file_path in input_files:
    df = decode_file(file_path)
    output_path = output_dir / f'{file_path.stem}_decoded.csv'
    df.to_csv(output_path, index=False)
    print(f'Zapisano {len(df)} rekordów do: {output_path}')