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
- Tachymeter survey (Topcon GT-503, robotic scanning mode): `label,x,y,z`,
  one or several tanks in a closed coordinate system. Point naming:
  [docs/naming.md](docs/naming.md)
- Real surveys for development and tests: `data/scans/<site>/<date>_tank-<numbers>.txt`
  (`data/scans/mapping.csv` maps them to the original file names)

## Output data
- Calibration table (volume vs level)
- Geometric parameters of the tank

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q
python -m scripts.process_scan data/scan.csv
python -m scripts.process_survey data/scans
python -m scripts.gost_belts data/scans            # belts, circumference, tilt by GOST
python -m scripts.gost_belts <survey.txt> --tables  # CSV tables into out/
python -m scripts.check_coverage <survey.txt>        # GOST sections without points + aiming points (docs/field_coverage.md)
python -m scripts.tank_params new <survey.txt>      # parameter file to fill in (docs/params.md)
python -m scripts.tank_params check <params.json>   # check it against GOST
python -m scripts.calibration_table <params.json>   # capacity by GOST R 8.996 app. D, level-capacity xlsx (docs/calculation.md); dead cavity from a bottom survey: docs/bottom_survey.md; uncertainty by appendix I: docs/uncertainty.md; --docs writes the protocol, table, journal and act by the GOST R 8.996 forms: docs/documents.md; --model3d cross-checks the table with a 3D model by appendix E and writes an OBJ: docs/model3d.md
```

## Processing pipeline (current)
1. `io.survey.read_survey` - classify labels (current and old naming),
   group wall points by scan areas, find tank walls in plan (RANSAC circles),
   assign areas to tanks, attach belts, hatch, base height, pipe points
   (`io.read_scan` - simple reader for a single-tank file)
2. `filtering.filter_tank_points` - iterative separation of wall points
   from outliers (stairs, roof, nearby objects); real wall deviations up
   to `min_tolerance` (5 cm by default) are kept
3. `geometry` - tank axis, tank frame, tilt, cylinder fit, radius profile
4. `gost.analyse_tank` - what GOST R 8.996 section 13 measures by hand,
   derived from the scan: belt heights from seam points, generatrices by
   table 7 from plane A (hatch), radii at the GOST sections, belt 1
   circumference, tilt and equivalent chime heights from the axis
   (see docs/requirements.md)

## Project status
🚧 Work in progress
