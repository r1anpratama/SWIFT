"""Fixed settings shared by training and evaluation."""

import math

SAMPLING_RATE = 100  # Hz, all accelerograms
WINDOW_SAMPLES = 3000  # 30 s windows starting 5 s before the first P arrival of the event
MAX_STATIONS = 100  # stations per event, in file order

TAIWAN, INDONESIA = 0, 1  # domain labels (TSMIP, BMKG)
TEST_YEAR = {TAIWAN: 2016, INDONESIA: 2022}
# Test events left out: the PGA labels of eew_783153 come from a second M5.1 earthquake 29 s later (eew_470984)
EXCLUDED_TEST_EVENTS = ('eew_783153',)

HORIZONS = (3.0, 5.0, 7.0, 10.0, 13.0, 15.0)  # observation horizons t_warn (s after the first P pick)

# Worden et al. (2012) PGA at the lower bound of MMI IV, V and VI, in m/s^2; targets are log10 PGA in m/s^2
MMI_PGA = {'IV': 0.1287, 'V': 0.4453, 'VI': 0.8297}
MMI_LOG_PGA = {k: math.log10(v) for k, v in MMI_PGA.items()}

VS30_IMPUTED = 296.0  # median Vs30 of the BMKG stations, used where Vs30 is missing (stored as 0)

# Station feature columns of the model input
META_COLUMNS = ('lat', 'lon', 'elev', 'vs30', 'log_pd', 'log_cvav', 'tp', 'log_peak', 'domain')
VS30_COLUMN = META_COLUMNS.index('vs30')  # Vs30 == 0 marks padded stations
PEAK_COLUMN = META_COLUMNS.index('log_peak')
