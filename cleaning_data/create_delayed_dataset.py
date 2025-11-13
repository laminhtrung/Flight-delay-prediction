import pandas as pd

file_path = "/root/trunglm8/BA_midterm_capstone/data/2024.csv"
df = pd.read_csv(file_path)\
    
df = df[(df["cancelled"]==0) & (df["diverted"]==0)]

keep = [
 'month', 'day_of_month', 'day_of_week',
 'op_unique_carrier','op_carrier_fl_num', 'origin', 'dest', 
 'crs_dep_time', 'crs_arr_time', 'crs_elapsed_time',
 'distance','dep_delay'
]

df_new = df[keep].copy()
save_path = "/root/trunglm8/BA_midterm_capstone/data/delayed_2024.csv"
df_new.to_csv(save_path, index=False, encoding='utf-8-sig')