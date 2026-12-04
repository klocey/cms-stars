"""Loads the compiled star-ratings data and the what-if input data, and derives
the lists used by the app's controls. Paths are relative to the repository root."""

import numpy as np
import pandas as pd

################################# LOAD DATA ##################################
month = 'Nov'
year = '2026'
main_df = pd.read_pickle('dataframe_data/hosp_stars_dat_from_'+month+'_'+year+'.pkl')
beds_max = np.nanmax(main_df['Beds'])

what_if_df_2026 = pd.read_pickle('dataframe_data/2026_data_for_whatifs.pkl')
what_if_df_2027 = pd.read_pickle('dataframe_data/2027_data_for_whatifs.pkl')

HOSPITALS = main_df['Name and Num'].tolist()

beds = main_df['Beds'].tolist()
states = main_df['State'].tolist()
htypes = main_df['Hospital Type'].tolist()
ctypes = main_df['Hospital Ownership'].tolist()

main_df['Release year'] = main_df['Release year'].astype(int)

latest_yr = np.max(main_df['Release year'])
latest_release_yr = latest_yr - 1

# The latest year in the data holds the app's predictions for the next CMS release
PREDICTED_YEAR = latest_yr


def year_label(yr):
    """Dropdown label for a release year. The predicted year is marked as such."""
    return str(yr) + (" (predicted)" if yr == PREDICTED_YEAR else "")

states = ['NaN' if x is np.nan else x for x in states]
htypes = ['NaN' if x is np.nan else x for x in htypes]
ctypes = ['NaN' if x is np.nan else x for x in ctypes]

domains = ['Patient Experience', 'Readmission', 'Mortality', 
           'Safety of Care', 'Timely and Effective Care']


############################ MEASUREMENT PERIODS ##############################
# Start and end dates of the data behind each measure, by star-rating year. Each year's
# ratings use one Care Compare refresh: 2025 Stars the October 2024 refresh; 2026 Stars
# the October 2025 refresh (published November 2025); 2027 (predicted) the October 2026
# refresh (published November 2026).
MEASURE_DATE_FILES = {
    2025: 'dataframe_data/measure_dates/2024_10_measure_dates.csv',
    2026: 'dataframe_data/measure_dates/2025_11_measure_dates.csv',
    2027: 'dataframe_data/measure_dates/2026_11_measure_dates.csv',
}

# Measure IDs in those files that differ from the app's column names
_DATE_ID_FIX = {'PSI_04': 'PSI_4_SURG_COMP', 'PSI_90': 'PSI_90_SAFETY', 'OP_18b': 'OP_18B',
                'OP-8': 'OP_8', 'OP-10': 'OP_10', 'OP-13': 'OP_13',
                **{f'HAI_{k}_SIR': f'HAI_{k}' for k in range(1, 7)}}

# (release year, measure column) -> period, e.g. (2027, 'MORT_30_HF') -> 'Jul 2022 – Jun 2025'
MEASURE_PERIODS = {}
for _yr, _path in MEASURE_DATE_FILES.items():
    _d = pd.read_csv(_path, dtype=str)
    for _mid, _start, _end in zip(_d['Measure ID'], _d['Start Date'], _d['End Date']):
        _start = pd.to_datetime(_start, format='%m/%d/%Y', errors='coerce')
        _end = pd.to_datetime(_end, format='%m/%d/%Y', errors='coerce')
        if pd.isna(_start) or pd.isna(_end):
            continue
        _mid = str(_mid).strip()
        MEASURE_PERIODS[(_yr, _DATE_ID_FIX.get(_mid, _mid))] = f"{_start:%b %Y} – {_end:%b %Y}"
