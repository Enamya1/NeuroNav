import cv2
import time
import argparse
import sys
from gesture_recognizer import GestureRecognizer
from data_logger import HandTrackingLogger
from config import *

class HandTrackingApp:
    def __init__(self, enable_logging=False, enable_gestures=True, camera_index=0):
        # Initialize components
        if enable_gestures:
            self.tracker = GestureRecognizer()
        else:
            from hand_tracker import HandTracker
            self.tracker = HandTracker()
        
        self.enable_logging = enable_logging
        self.enable_gestures = enable_gestures
        
        # Initialize logger if enabled
        if enable_logging:
            self.logger = HandTrackingLogger()
            print(f"Logging enabled. Session ID: {self.logger.session_id}")
        
        # Initialize camera
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CONFIG['frame_width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CONFIG['frame_height'])
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # UI state
        self.show_help = False
        self.paused = False
        
    def draw_ui_elements(self, frame, hand_data):
        """Draw UI elements on frame"""
        h, w = frame.shape[:2]
        
        # Draw FPS
        if DISPLAY_CONFIG['show_fps']:
            cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw hand count
        if DISPLAY_CONFIG['show_hand_count']:
            cv2.putText(frame, f"Hands: {len(hand_data)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw logging status
        if self.enable_logging:
            status_text = f"Recording: {self.logger.frame_count} frames"
            cv2.putText(frame, status_text, 
                       (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw pause indicator
        if self.paused:
            cv2.putText(frame, "PAUSED", 
                       (w//2 - 60, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        
        # Draw help text
        if self.show_help:
            self.draw_help_text(frame)
        
        return frame
    
    def draw_help_text(self, frame):
        """Draw help text overlay"""
        help_text = [
            "HAND TRACKING CONTROLS:",
            "q - Quit application",
            "h - Toggle this help",
            "p - Print hand data",
            "space - Pause/Resume",
            "s - Save screenshot",
            "r - Reset tracking"
        ]
        
        if self.enable_gestures:
            help_text.extend([
                "",
                "SUPPORTED GESTURES:",
                "- Pinch (thumb + index)",
                "- Fist (all fingers closed)",
                "- Open Palm (all fingers open)",
                "- Peace Sign (index + middle)",
                "- Thumbs Up",
                "- Pointing (index only)"
            ])
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, len(help_text) * 25 + 20), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw text
        for i, text in enumerate(help_text):
            color = (0, 255, 255) if text.startswith("HAND") or text.startswith("SUPPORTED") else (255, 255, 255)
            cv2.putText(frame, text, (20, 35 + i * 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def update_fps(self):
        """Update FPS calculation"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def save_screenshot(self, frame):
        """Save current frame as screenshot"""
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")
    
    def print_detailed_hand_data(self, hand_data):
        """Print detailed hand tracking information"""
        print("\n" + "="*50)
        print(f"HAND TRACKING DATA - {time.strftime('%H:%M:%S')}")
        print("="*50)
        
        for i, hand in enumerate(hand_data):
            print(f"\n--- {hand['label']} Hand {i+1} ---")
            print(f"Confidence: {hand['confidence']:.3f}")
            print(f"Center: {hand['center']}")
            print(f"Orientation: {hand['orientation']:.1f}°")
            
            print("\nFinger Positions:")
            for finger_name, finger_data in hand['fingers'].items():
                status = "Extended" if finger_data['extended'] else "Folded"
                print(f"  {finger_name:7}: Tip{finger_data['tip']} PIP{finger_data['pip']} [{status}]")
            
            if self.enable_gestures and 'active_gestures' in hand:
                print(f"\nActive Gestures: {hand['active_gestures']}")
                print(f"Stable Gestures: {hand.get('stable_gestures', [])}")
                
                if 'gestures' in hand:
                    gestures = hand['gestures']
                    if 'finger_count' in gestures:
                        print(f"Finger Count: {gestures['finger_count']['count']}")
                    
                    if 'pinch' in gestures and gestures['pinch']:
                        pinch = gestures['pinch']
                        print(f"Pinch Distance: {pinch['distance']:.1f}px")
    
    def run(self):
        """Main application loop"""
        print(f"\n{DISPLAY_CONFIG['window_name']} Started!")
        print("Press 'h' for help, 'q' to quit")
        
        if self.enable_gestures:
            print("Gesture recognition enabled")
        if self.enable_logging:
            print(f"Data logging enabled - Session: {self.logger.session_id}")
        
        try:
            while True:
                if not self.paused:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("Failed to read from camera")
                        break
                    
                    # Flip frame if configured
                    if CAMERA_CONFIG['flip_horizontal']:
                        frame = cv2.flip(frame, 1)
                    
                    # Process frame
                    if self.enable_gestures:
                        processed_frame, hand_data = self.tracker.process_frame_with_gestures(frame)
                    else:
                        processed_frame, hand_data = self.tracker.process_frame(frame)
                    
                    # Log data if enabled
                    if self.enable_logging and hand_data:
                        self.logger.log_hand_data(hand_data)
                    
                    # Update FPS
                    self.update_fps()
                    
                    # Draw UI elements
                    processed_frame = self.draw_ui_elements(processed_frame, hand_data)
                    
                    # Display frame
                    cv2.imshow(DISPLAY_CONFIG['window_name'], processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('h'):
                    self.show_help = not self.show_help
                elif key == ord('p') and hand_data:
                    self.print_detailed_hand_data(hand_data)
                elif key == ord(' '):  # Space bar
                    self.paused = not self.paused
                    print(f"{'Paused' if self.paused else 'Resumed'}")
                elif key == ord('s'):
                    if not self.paused and 'processed_frame' in locals():
                        self.save_screenshot(processed_frame)
                elif key == ord('r'):
                    print("Tracking reset")
                    if hasattr(self.tracker, 'gesture_history'):
                        self.tracker.gesture_history.clear()
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        print("\nCleaning up...")
        
        # Save session info if logging was enabled
        if self.enable_logging:
            session_info = self.logger.save_session_info({
                'enable_gestures': self.enable_gestures,
                'final_fps': self.current_fps
            })
            print(f"Session data saved: {self.logger.session_dir}")
            print(f"Total frames logged: {session_info['total_frames']}")
            print(f"Average FPS: {session_info['average_fps']:.1f}")
        
        # Release resources
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed successfully")

def main():
    parser = argparse.ArgumentParser(description='Hand Tracking Application with MediaPipe + YOLO')
    parser.add_argument('--no-gestures', action='store_true', 
                       help='Disable gesture recognition (hand tracking only)')
    parser.add_argument('--enable-logging', action='store_true',
                       help='Enable data logging to CSV files')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    parser.add_argument('--analyze', type=str,
                       help='Analyze existing session data (provide session directory)')
    
    args = parser.parse_args()
    
    # If analyze mode, run data analysis
    if args.analyze:
        from data_logger import DataAnalyzer
        import json
        
        print(f"Analyzing session: {args.analyze}")
        analyzer = DataAnalyzer(args.analyze)
        report = analyzer.generate_report()
        
        print("\nAnalysis Report:")
        print(json.dumps(report, indent=2))
        return
    
    # Check camera availability
    test_cap = cv2.VideoCapture(args.camera)
    if not test_cap.isOpened():
        print(f"Error: Cannot open camera {args.camera}")
        sys.exit(1)
    test_cap.release()
    
    # Create and run application
    app = HandTrackingApp(
        enable_logging=args.enable_logging,
        enable_gestures=not args.no_gestures,
        camera_index=args.camera
    )
    
    app.run()

if __name__ == "__main__":
    main()