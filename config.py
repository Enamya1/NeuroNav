# Configuration file for Hand Tracking Application

# MediaPipe Hand Detection Settings
MEDIAPIPE_CONFIG = {
    'static_image_mode': False,
    'max_num_hands': 2,
    'min_detection_confidence': 0.7,
    'min_tracking_confidence': 0.5
}

# YOLO Model Settings
YOLO_CONFIG = {
    'model_path': 'yolov8n.pt',  # You can change this to a custom hand detection model
    'confidence_threshold': 0.5,
    'classes': [0],  # Person class, can be modified for hand-specific models
    'device': 'cpu'  # Change to 'cuda' if you have GPU support
}

# Camera Settings
CAMERA_CONFIG = {
    'camera_index': 0,
    'frame_width': 1280,
    'frame_height': 720,
    'flip_horizontal': True  # Mirror effect
}

# Display Settings
DISPLAY_CONFIG = {
    'window_name': 'MediaPipe + YOLO Hand Tracking',
    'show_fps': True,
    'show_hand_count': True,
    'show_finger_labels': True,
    'landmark_color': (0, 255, 0),
    'connection_color': (0, 0, 255),
    'extended_finger_color': (0, 255, 0),
    'folded_finger_color': (0, 0, 255),
    'hand_center_color': (255, 0, 0)
}

# Finger Detection Settings
FINGER_CONFIG = {
    'finger_names': ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'],
    'finger_tips': [4, 8, 12, 16, 20],  # MediaPipe landmark indices
    'finger_pips': [3, 6, 10, 14, 18],  # PIP joint indices
    'finger_mcps': [2, 5, 9, 13, 17]   # MCP joint indices
}

# Gesture Recognition Thresholds
GESTURE_CONFIG = {
    'thumb_extension_threshold': 0.1,
    'finger_extension_threshold': 0.05,
    'pinch_distance_threshold': 30,
    'fist_threshold': 0.8
}

# Output Settings
OUTPUT_CONFIG = {
    'save_video': False,
    'output_video_path': 'hand_tracking_output.mp4',
    'save_coordinates': False,
    'coordinates_file': 'hand_coordinates.csv',
    'print_coordinates': False
}

# Performance Settings
PERFORMANCE_CONFIG = {
    'use_yolo': True,  # Set to False to use MediaPipe only
    'yolo_frame_skip': 5,  # Process YOLO every N frames for performance
    'max_fps': 30
}