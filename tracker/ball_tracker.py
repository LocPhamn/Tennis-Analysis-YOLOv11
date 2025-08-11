import cv2
import pandas as pd
import torch
from ultralytics import YOLO
import pickle
import os
class BallTracker:
    def __init__(self, model_path, device=None):
        self.model = YOLO(model_path)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

    def interpolate_ball_positions(self, ball_positions):
        #Ball positions have the item format {1: [x1, y1, x2, y2]} if ball is detected or {} if not detected
        ball_positions = [x.get(1,[]) for x in ball_positions] # output : [[x1, y1, x2, y2], [], [x1, y1, x2, y2], ...]

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        df_ball_positions.iloc[0] = 2 * df_ball_positions.iloc[1] - df_ball_positions.iloc[2] # first row have nah values, we can use the forward interpolation to fill it

        ball_positions = [{1:x} for x in df_ball_positions.to_numpy().tolist()]
        return ball_positions

    def get_ball_shot_frame(self,ball_positions):

        ball_positions = [x.get(1, []) for x in ball_positions]  # output : [[x1, y1, x2, y2], [], [x1, y1, x2, y2], ...]

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
        df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(window=5,min_periods=1).mean()

        df_ball_positions['delta_y'] = df_ball_positions[
            'mid_y_rolling_mean'].diff()  # tính toán độ thay đổi của y giữa các frame
        df_ball_positions['ball_hit'] = 0

        minimum_change = 25
        for i in range(1, len(df_ball_positions) - int(minimum_change * 1.2)):
            negative_position_change = df_ball_positions['delta_y'].iloc[i] > 0 and df_ball_positions['delta_y'].iloc[i + 1] < 0
            positive_position_change = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[i + 1] > 0

            if negative_position_change or positive_position_change:
                change_count = 0
                for change_frame in range(i + 1, i + int(minimum_change * 1.2) + 1):
                    negative_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] > 0 and df_ball_positions['delta_y'].iloc[change_frame] < 0
                    positive_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] < 0 and df_ball_positions['delta_y'].iloc[change_frame] > 0

                    if negative_position_change and negative_position_change_following_frame:
                        change_count += 1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count += 1

                if change_count > minimum_change - 1:
                    df_ball_positions.loc[i, 'ball_hit'] = 1
        frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()
        return frame_nums_with_ball_hits

    def detect_frames(self,frames, read_from_stub=False, stub_path=None):
        ball_detection = []

        if read_from_stub and stub_path is not None:
            with open(stub_path, 'rb') as f:
                player_detection = pickle.load(f)
            return player_detection

        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detection.append(ball_dict)
        if stub_path is not None:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(ball_detection, f)
        return ball_detection


    def detect_frame(self, frame):
        results = self.model.predict(frame, device=self.device,conf= 0.15 )[0]

        ball_dict = {}
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1] = result

        return ball_dict

    def draw_bboxes(self,video_frames, player_detections):
        output_frames = []
        for frame , player_dict in zip(video_frames, player_detections):
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f'Ball ID: {track_id}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            output_frames.append(frame)
        return output_frames