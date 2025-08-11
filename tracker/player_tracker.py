from collections import defaultdict

import cv2
import torch
from ultralytics import YOLO
import pickle
import os
from utils import get_center_of_bbox, measure_distance
class PlayerTracker:
    def __init__(self, model_path, device=None):
        self.model = YOLO(model_path)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.distance_history = defaultdict(list)  # key: track_id, value: list of min_distances

    def choose_and_filter_players(self, court_keypoints, player_detections):
        player_detections_first_frame = player_detections[0]
        chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)
        filtered_player_detections = []
        for player_dict in player_detections:
            filtered_player_dict = {track_id: bbox for track_id, bbox in player_dict.items() if track_id in chosen_player}
            filtered_player_detections.append(filtered_player_dict)

        return filtered_player_detections


    def choose_players(self, court_keypoints, player_dict):
        #TODO: Tạo varience min_distance cho từng player tránh việc chọn player không ổn định
        distances = []
        for track_id, bbox in player_dict.items():
            player_center = get_center_of_bbox(bbox)
            min_distance = float('inf')
            for i in range(0, len(court_keypoints), 2):
                court_point = (court_keypoints[i], court_keypoints[i + 1])
                distance = measure_distance(player_center, court_point)
                if distance < min_distance:
                    min_distance = distance
            distances.append((track_id, min_distance))

        # Sort by distance and choose the closest player
        distances.sort(key=lambda x: x[1])
        # Choose the top 2 closest players
        chosen_player = [distances[0][0], distances[1][0]]
        print(f"Chosen players based on court keypoints: {chosen_player}")
        return chosen_player



    def detect_frames(self,frames, read_from_stub=False, stub_path=None):
        player_detection = []

        if read_from_stub and stub_path is not None:
            with open(stub_path, 'rb') as f:
                player_detection = pickle.load(f)
            return player_detection

        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detection.append(player_dict)
        if stub_path is not None:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(player_detection, f)
        return player_detection


    def detect_frame(self, frame):
        results = self.model.track(frame, device=self.device,persist=True)[0]
        id_name_dict = results.names

        player_dict = {}
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            object_cls_id = box.cls.tolist()[0]
            object_name = id_name_dict[object_cls_id]
            if object_name == "person":
                player_dict[track_id] = result
        
        return player_dict

    def draw_bboxes(self,video_frames, player_detections):
        output_frames = []
        for frame , player_dict in zip(video_frames, player_detections):
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f'Player ID: {track_id}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            output_frames.append(frame)
        return output_frames