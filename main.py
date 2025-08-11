from tracker import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from utils import save_video, read_video
from mini_court import MiniCourt
def main():
    input_video_path = "videos/input_video.mp4"
    video_frames = read_video(input_video_path)
    player_tracker = PlayerTracker("checkpoint/yolo11m.pt")
    ball_tracker = BallTracker("checkpoint/best.pt")

    player_detections = player_tracker.detect_frames(video_frames, read_from_stub=True, stub_path="tracker_stubs/player_detections.pkl") # player's bbox and player's id for each frame
    ball_detections = ball_tracker.detect_frames(video_frames, read_from_stub=True, stub_path="tracker_stubs/ball_detections.pkl") # ball's bbox for each frame
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)

    court_model_path = "checkpoint/keypoints_model.pth"
    court_line_detector = CourtLineDetector(court_model_path)
    court_keypoints = court_line_detector.predict(video_frames[0])

    # MiniCourrt
    mini_court = MiniCourt(video_frames[0])


    # Choose players based on court keypoints
    player_detections = player_tracker.choose_and_filter_players(court_keypoints, player_detections)

    # Convert player and ball to mini court coordinates
    player_mini_court_detections, ball_mini_court_detections = mini_court.convert_bounding_boxes_to_mini_court_coordinates(player_detections, ball_detections,court_keypoints)

    # Draw bounding boxes on the frames
    output_video_frames =player_tracker.draw_bboxes(video_frames, player_detections)
    output_video_frames =ball_tracker.draw_bboxes(output_video_frames, ball_detections)

    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames,player_mini_court_detections)
    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames, ball_mini_court_detections, color=(0, 255, 255))

    # Draw court lines on the frames
    output_video_frames = court_line_detector.draw_keypoints_on_video(output_video_frames, court_keypoints)
    output_video_frames = mini_court.draw_mini_court(output_video_frames)
    save_video(output_video_frames, "videos/output_video.mp4")
if __name__ == '__main__':
    main()