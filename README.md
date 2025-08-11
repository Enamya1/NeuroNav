# NeuroNav Hand Tracking Application

A comprehensive hand tracking application that combines MediaPipe and YOLO for robust hand detection and gesture recognition. This application provides real-time hand and finger position tracking with advanced gesture recognition capabilities.

## Features

### Core Functionality
- **Real-time Hand Tracking**: Track up to 2 hands simultaneously
- **Finger Position Detection**: Get precise coordinates for all finger tips and joints
- **Hand Orientation**: Calculate hand rotation and orientation angles
- **MediaPipe + YOLO Hybrid**: Enhanced accuracy through dual detection systems

### Gesture Recognition
- **Pinch Detection**: Thumb and index finger proximity
- **Fist Recognition**: All fingers closed
- **Open Palm**: All fingers extended
- **Peace Sign**: Index and middle fingers extended
- **Thumbs Up**: Only thumb extended
- **Pointing**: Only index finger extended
- **Finger Counting**: Count extended fingers

### Data Logging & Analysis
- **CSV Export**: Save hand coordinates and gesture data
- **Session Management**: Organized data storage by session
- **Movement Analysis**: Track hand movement patterns
- **Gesture Frequency**: Analyze gesture usage statistics

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam or camera device
- Windows/Linux/macOS

### Setup Virtual Environment

```bash
# Activate your virtual environment
.\venv\Scripts\Activate.ps1  # Windows PowerShell
# or
source venv/bin/activate     # Linux/macOS
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages
- `opencv-python==4.8.1.78` - Computer vision library
- `mediapipe==0.10.7` - Google's hand tracking solution
- `numpy==1.24.3` - Numerical computing
- `ultralytics==8.0.196` - YOLO implementation
- `torch==2.0.1` - PyTorch for YOLO
- `torchvision==0.15.2` - PyTorch vision utilities
- `Pillow==10.0.1` - Image processing
- `matplotlib==3.7.2` - Plotting and visualization

## Usage

### Basic Hand Tracking

```bash
python main_app.py
```

### Hand Tracking Only (No Gestures)

```bash
python main_app.py --no-gestures
```

### Enable Data Logging

```bash
python main_app.py --enable-logging
```

### Use Different Camera

```bash
python main_app.py --camera 1
```

### Run Individual Components

```bash
# Basic hand tracking
python hand_tracker.py

# Gesture recognition
python gesture_recognizer.py

# Data analysis
python data_logger.py
```

## Controls

### Keyboard Shortcuts
- **Q**: Quit application
- **H**: Toggle help overlay
- **P**: Print detailed hand data to console
- **Space**: Pause/Resume tracking
- **S**: Save screenshot
- **R**: Reset tracking data

### Mouse Interaction
- The application displays real-time video with overlaid hand landmarks
- Green circles indicate extended fingers
- Red circles indicate folded fingers
- Blue circle shows hand center point

## Configuration

Edit `config.py` to customize:

### MediaPipe Settings
```python
MEDIAPIPE_CONFIG = {
    'max_num_hands': 2,
    'min_detection_confidence': 0.7,
    'min_tracking_confidence': 0.5
}
```

### Camera Settings
```python
CAMERA_CONFIG = {
    'frame_width': 1280,
    'frame_height': 720,
    'flip_horizontal': True
}
```

### Display Options
```python
DISPLAY_CONFIG = {
    'show_fps': True,
    'show_hand_count': True,
    'show_finger_labels': True
}
```

## Data Output

### CSV Files (when logging enabled)

#### hand_coordinates.csv
Contains frame-by-frame hand and finger positions:
- Frame number and timestamp
- Hand label (Left/Right) and confidence
- Hand center coordinates and orientation
- All finger tip and joint positions
- Finger extension status

#### gestures.csv
Contains gesture recognition data:
- Active gestures per frame
- Gesture confidence scores
- Finger count and extension patterns
- Pinch distances and fist ratios

#### session_info.json
Session metadata:
- Session duration and frame count
- Average FPS and performance metrics
- Configuration settings used

### Data Analysis

```bash
# Analyze existing session
python main_app.py --analyze tracking_data/session_20241108_143022
```

## API Reference

### HandTracker Class

```python
from hand_tracker import HandTracker

tracker = HandTracker()
processed_frame, hand_data = tracker.process_frame(frame)
```

### GestureRecognizer Class

```python
from gesture_recognizer import GestureRecognizer

recognizer = GestureRecognizer()
processed_frame, hand_data = recognizer.process_frame_with_gestures(frame)
```

### Hand Data Structure

```python
hand_data = {
    'label': 'Left',  # or 'Right'
    'confidence': 0.95,
    'center': (640, 360),
    'orientation': 45.0,
    'fingers': {
        'Thumb': {
            'tip': (100, 200),
            'pip': (110, 220),
            'extended': True,
            'tip_3d': (0.1, 0.2, 0.05)
        },
        # ... other fingers
    },
    'gestures': {  # if gesture recognition enabled
        'pinch': {'active': False, 'distance': 45.2},
        'fist': {'active': True, 'ratio': 0.8},
        # ... other gestures
    },
    'active_gestures': ['fist'],
    'stable_gestures': ['fist']
}
```

## Troubleshooting

### Common Issues

1. **Camera not detected**
   ```bash
   # Try different camera indices
   python main_app.py --camera 1
   python main_app.py --camera 2
   ```

2. **Poor tracking performance**
   - Ensure good lighting conditions
   - Keep hands clearly visible
   - Adjust `min_detection_confidence` in config.py

3. **YOLO model not found**
   - The app will automatically fall back to MediaPipe-only mode
   - Download YOLOv8 models manually if needed

4. **Low FPS**
   - Reduce camera resolution in config.py
   - Disable gesture recognition with `--no-gestures`
   - Set `use_yolo: False` in config.py

### Performance Optimization

- **GPU Acceleration**: Install CUDA-enabled PyTorch for faster YOLO inference
- **Resolution**: Lower camera resolution for better performance
- **Frame Skipping**: Increase `yolo_frame_skip` in config.py
- **Single Hand**: Set `max_num_hands: 1` for better performance

## Examples

### Basic Integration

```python
import cv2
from hand_tracker import HandTracker

tracker = HandTracker()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    processed_frame, hand_data = tracker.process_frame(frame)
    
    # Use hand_data for your application
    for hand in hand_data:
        print(f"Hand center: {hand['center']}")
        for finger_name, finger_data in hand['fingers'].items():
            print(f"{finger_name} tip: {finger_data['tip']}")
    
    cv2.imshow('Hand Tracking', processed_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Gesture-Based Control

```python
from gesture_recognizer import GestureRecognizer

recognizer = GestureRecognizer()

# In your main loop
processed_frame, hand_data = recognizer.process_frame_with_gestures(frame)

for hand in hand_data:
    if 'pinch' in hand.get('stable_gestures', []):
        print("Pinch detected - trigger action")
    
    if 'fist' in hand.get('stable_gestures', []):
        print("Fist detected - stop action")
    
    finger_count = hand.get('gestures', {}).get('finger_count', {}).get('count', 0)
    print(f"Showing {finger_count} fingers")
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Google MediaPipe team for the hand tracking solution
- Ultralytics for the YOLO implementation
- OpenCV community for computer vision tools

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing issues
3. Create a new issue with detailed description

---

**Happy Hand Tracking!** 🖐️