'''the purpose of this file is to create a new dataset that keep useful comluns and eject unnecessary columns '''
import pandas as pd
 
df  = pd.read_csv('/root/trunglm8/BA_midterm_capstone/data/flight_data_2024.csv')

useful_columns = [
#Time_features
# --- Time features ---
    'year', 'month', 'day_of_month', 'day_of_week',
    'crs_dep_time', 'crs_arr_time', 'crs_elapsed_time',

    # --- Carrier info ---
    'op_unique_carrier', 'op_carrier_fl_num',

    # --- Route & distance ---
    'origin', 'dest', 'distance',

    # --- Flight status ---
    'cancelled', 'diverted',

    # --- Delay target ---
    'dep_delay',

    # --- For cost analysis / downstream impact ---
    'arr_delay', 'actual_elapsed_time', 'air_time',
    'carrier_delay', 'weather_delay', 'nas_delay',
    'security_delay', 'late_aircraft_delay'
]

new_df = df[useful_columns].copy()
save_path = '/root/trunglm8/BA_midterm_capstone/data/2024.csv'
new_df.to_csv(save_path, index=False, encoding='utf-8-sig')
