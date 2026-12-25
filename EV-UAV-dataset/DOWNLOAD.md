# EV-UAV dataset

Use the Dataset section of the [official EV-UAV repository](https://github.com/ChenYichen9527/EV-UAV) to download the files.
Extract the original `train/`, `val/` and `test/` splits into this directory,
with the `.npz` files directly inside each split. If the splits are already
stored elsewhere, pass `--data-root /path/to/EV-UAV-dataset` when running
`train.py` or `test.py`. The path should point to the directory containing
the splits.
