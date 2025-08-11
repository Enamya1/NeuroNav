# NeuroNav Hand Tracking Application - Usage Guide

## Overview
This project provides two hand tracking applications that work with OpenCV-based computer vision techniques, designed to work without MediaPipe (which isn't compatible with Python 3.13 yet).

## Applications Available

### 1. Simple Hand Tracker (`simple_hand_tracker.py`)
- Basic hand detection using skin color detection
- Fingertip detection using convex hull analysis
- Basic gesture recognition (fist, pointing, peace sign, etc.)
- Real-time FPS display

### 2. Advanced Hand Tracker (`advanced_hand_tracker.py`)
- Enhanced skin detection with multiple color spaces
- Advanced fingertip detection and finger identification
- Background calibration for better accuracy
- Data logging to JSON files
- More sophisticated gesture recognition
- Individual finger tracking (thumb, index, middle, ring, pinky)

## Getting Started

### Prerequisites
- Python 3.13.5 (installed)
- Virtual environment activated
- Required packages: opencv-python, numpy, matplotlib

### Running the Applications

#### Simple Hand Tracker
```bash
python simple_hand_tracker.py
```

#### Advanced Hand Tracker
```bash
python advanced_hand_tracker.py
```

## Controls

### Common Controls (Both Applications)
- **q** - Quit application
- **s** - Show/hide skin detection mask
- **h** - Print help information
- **p** - Print current hand data to console

### Advanced Hand Tracker Additional Controls
- **l** - Toggle data logging on/off
- **r** - Save logged data to JSON file
- **c** - Recalibrate background

## Features

### Hand Detection
- **Real-time hand tracking** from webcam feed
- **Multiple hand support** (up to 2 hands simultaneously)
- **Skin color detection** using HSV and YCrCb color spaces
- **Contour analysis** for hand shape recognition

### Finger Position Tracking
- **Fingertip detection** using convex hull analysis
- **Finger identification** (thumb, index, middle, ring, pinky)
- **Finger angle calculation** relative to hand center
- **Distance measurements** from hand center

### Gesture Recognition
- **Fist** - Closed hand
- **Pointing** - Single finger extended
- **Peace Sign** - Two fingers (index and middle)
- **Open Palm** - All fingers extended
- **Thumbs Up** - Thumb pointing upward
- **OK Sign** - Thumb and index forming circle
- **Finger Counting** - 1-5 fingers

### Data Output

#### Console Output
Press 'p' to print current hand data:
```
Current hand data:
Hands detected: 1
Current gestures: ['open_palm']

Hand 1:
  Center: (640, 360)
  Area: 15420
  Fingertips detected: 5
  Fingertip positions: [(580, 280), (620, 260), (660, 250), (700, 270), (740, 300)]
  Identified fingers:
    thumb: (580, 280) (angle: 225.0°)
    index: (620, 260) (angle: 285.0°)
    middle: (660, 250) (angle: 270.0°)
    ring: (700, 270) (angle: 255.0°)
    pinky: (740, 300) (angle: 225.0°)
```

#### JSON Data Logging (Advanced Tracker)
When logging is enabled, data is saved to timestamped JSON files:
```json
{
  "timestamp": "2024-01-15T10:30:45.123456",
  "hand_count": 1,
  "gestures": ["open_palm"],
  "hands": [
    {
      "hand_id": 0,
      "center": [640, 360],
      "area": 15420,
      "fingertip_count": 5,
      "fingertips": [[580, 280], [620, 260], [660, 250], [700, 270], [740, 300]],
      "finger_map": {
        "thumb": {
          "position": [580, 280],
          "angle": 225.0,
          "distance_from_center": 89.4
        }
      }
    }
  ]
}
```

## Visual Interface

### Main Window Display
- **Green contours** - Hand boundaries
- **Blue rectangles** - Hand bounding boxes
- **Blue circles** - Hand centers
- **Red lines** - Convex hull
- **Yellow circles** - Fingertips
- **Yellow lines** - Lines from center to fingertips
- **Text labels** - Finger names, hand info, gestures

### Status Information
- **FPS** - Current frames per second
- **Hand Count** - Number of hands detected
- **Gestures** - Currently recognized gestures
- **Logging Status** - Data logging indicator (advanced tracker)

## Tips for Best Results

### Lighting Conditions
- Use good, even lighting
- Avoid strong backlighting
- Natural daylight works best

### Hand Position
- Keep hands in front of camera
- Maintain reasonable distance (arm's length)
- Avoid cluttered backgrounds
- For advanced tracker: keep hands out of view during initial calibration

### Camera Setup
- Use a good quality webcam
- Ensure camera is stable
- Position camera at eye level or slightly above

## Troubleshooting

### Common Issues

1. **No hands detected**
   - Check lighting conditions
   - Adjust skin color thresholds in code if needed
   - Try different hand positions

2. **Inaccurate fingertip detection**
   - Ensure fingers are clearly separated
   - Check hand is fully visible
   - Recalibrate background (advanced tracker)

3. **Poor gesture recognition**
   - Make gestures more distinct
   - Hold gestures steady for a few frames
   - Check finger positioning

4. **Camera not working**
   - Verify camera permissions
   - Try different camera index (change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`)
   - Check if camera is being used by another application

### Performance Optimization
- Lower camera resolution for better FPS
- Reduce processing area if needed
- Close other applications using camera

## Technical Details

### Algorithms Used
- **Skin Detection**: HSV and YCrCb color space filtering
- **Hand Segmentation**: Contour detection with area filtering
- **Fingertip Detection**: Convex hull analysis and distance-based detection
- **Gesture Recognition**: Geometric analysis of hand shape and finger positions
- **Smoothing**: Temporal filtering for stable gesture detection

### Coordinate System
- Origin (0,0) at top-left corner of image
- X-axis increases rightward
- Y-axis increases downward
- All positions in pixels

## Future Enhancements

When MediaPipe becomes available for Python 3.13:
- Integration with MediaPipe for more accurate hand landmarks
- YOLO integration for improved hand detection
- 3D hand pose estimation
- More complex gesture recognition
- Hand tracking in 3D space

## Data Analysis

The logged JSON data can be used for:
- Hand movement pattern analysis
- Gesture frequency statistics
- Performance metrics calculation
- Training data for machine learning models
- Biomechanical studies

## Support

For issues or questions:
1. Check this usage guide
2. Review console output for error messages
3. Verify camera and lighting setup
4. Check Python and package versions

---

**Note**: This implementation uses computer vision techniques as an alternative to MediaPipe, which is not yet available for Python 3.13. While it may not be as accurate as MediaPipe, it provides a solid foundation for hand tracking applications and demonstrates the core concepts of hand detection and gesture recognition.