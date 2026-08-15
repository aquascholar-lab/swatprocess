# SWAT BMP & Scenario Analyzer

A reusable Streamlit app for processing SWAT scenario outputs and comparing BMP effects for discharge, sediment, and other numeric SWAT variables.

## Main workflow

1. Upload individual scenario CSVs or a ZIP containing scenario CSVs.
2. Select the spatial field (`SUB`, `REACH`, `HRU`, etc.), spatial ID, and output variable.
3. The app compiles all scenarios into one date-sorted wide CSV.
4. A scenario containing **CNminus2 / CN−2** is automatically selected as the default baseline when found.
5. Select BMP/scenario files to compare with the baseline.
6. Analyze seasonal/year-wise hydrographs, annual peak reduction, event/POT reduction, and duration curves.
7. Optionally enable observed-data calibration/validation.
8. Download CSV tables, interactive HTML plots, year-wise plot ZIPs, and the complete analysis package.

## Key changes in v2

- Fixed Streamlit Cloud `st.metric()` date `TypeError` by converting displayed dates to strings.
- Calibration/validation is **optional and disabled by default**.
- CN−2 is automatically used as the preferred baseline when detected.
- Other calibration/base scenarios are not preselected as BMPs.
- Redesigned interface with a cleaner dashboard layout.
- Year-wise BMP plots are previewed one at a time to keep the app responsive.
- A batch ZIP can generate every selected BMP × year plot without rendering hundreds of charts on the page.
- Added peak-reduction heatmap and improved combined reduction dashboard.
- Works with flow, sediment, and any common numeric output column.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Required packages

- streamlit
- pandas
- numpy
- scipy
- plotly
- openpyxl
- xlrd

## Notes

- The event/POT peak-separation setting assumes daily SWAT records when interpreted as days.
- Calibration/validation statistics are optional and should be interpreted together with hydrographs and model-process plausibility.
- Interactive plots are downloaded as HTML so they retain zoom, hover, and legend controls.
