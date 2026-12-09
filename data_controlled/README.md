# Controlled PEM electrolysis dataset (not included)

The dataset is not distributed with this repository; it is available from the
authors on reasonable request. The code expects these files here:

| File | Content |
|---|---|
| `Electrolyzer1_data.csv` ... `Electrolyzer4_data.csv` | node datasets E1-E4 (stack-voltage bands) |
| `Electrolyzer_global_test_data.csv` | global test set T (500 records, 125 per band) |
| `Electrolyzer_global_val_data.csv` | shared calibration set C (200 records, 50 per band) |

Each file has the columns `Oxygen Flow Rate`, `Voltage`, `Oxygen Pressure`,
`Hydrogen Pressure` and the target `Hydrogen Flow Rate` (see `pdfl/config.py`);
`create_global_scaler.py` then writes `global_scaler.pkl`.
