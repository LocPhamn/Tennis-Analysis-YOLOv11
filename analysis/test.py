import pickle
import pandas as pd
import matplotlib.pyplot as plt
from pprint import pprint

with open(r'D:\Python plus\AI_For_CV\script\tennis_analyzer\tracker_stubs\ball_detections.pkl', 'rb') as f:
    ball_positions = pickle.load(f)
# Nội suy vị trí bóng
ball_positions = [x.get(1,[]) for x in ball_positions]
df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
df_ball_positions = df_ball_positions.interpolate()
df_ball_positions.iloc[0] = 2 * df_ball_positions.iloc[1] - df_ball_positions.iloc[2]

df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(window=5, min_periods=1).mean() # xử lý frame có y giảm đột ngột bằng cách giá trị frame đó sẽ bằng trung bình 5 frame trước đó và gias trị xung quanh thay đổi
# ví dụ : [700   680   660   640   660   680   700] - > [700, 690, 680, 670, 664, 664, 672]

df_ball_positions['delta_y'] = df_ball_positions['mid_y_rolling_mean'].diff() # tính toán độ thay đổi của y giữa các frame
df_ball_positions['ball_hit'] = 0

minimum_change = 25
for i in range(1,len(df_ball_positions) - int(minimum_change * 1.2)):
    negative_position_change = df_ball_positions['delta_y'].iloc[i] > 0 and df_ball_positions['delta_y'].iloc[i+1] < 0
    positive_position_change = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[i+1] > 0

    if negative_position_change or positive_position_change:
        change_count = 0
        for change_frame in range(i + 1, i + int(minimum_change * 1.2) + 1):
            negative_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] > 0 and  df_ball_positions['delta_y'].iloc[change_frame] < 0
            positive_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[change_frame] > 0

            if negative_position_change and negative_position_change_following_frame:
                change_count += 1
            elif positive_position_change and positive_position_change_following_frame:
                change_count += 1

        if change_count > minimum_change - 1:
            df_ball_positions.loc[i, 'ball_hit'] = 1


    frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()