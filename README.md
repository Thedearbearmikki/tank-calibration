# Tank calibration by laser scanning

Software for processing laser scan point clouds of vertical steel tanks
and generating calibration tables according to:

- GOST 8.570-2000
- GOST R 8.996-2020

## Project goals
- Processing point clouds from laser scanning
- Reconstruction of a 3D geometric model of the tank
- Calculation of geometric parameters
- Volume calculation and calibration table generation

## Input data
- Point cloud (XYZ)

## Output data
- Calibration table (volume vs level)
- Geometric parameters of the tank

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q
python -m scripts.process_scan data/scan.csv
```

## Processing pipeline (current)
1. `io.read_scan` - read `label,x,y,z`, drop service points (letter labels)
2. `filtering.filter_tank_points` - iterative separation of wall points
   from outliers (stairs, roof, nearby objects); real wall deviations up
   to `min_tolerance` (5 cm by default) are kept
3. `geometry` - tank axis, tank frame, tilt, cylinder fit, radius profile

## Project status
🚧 Work in progress
