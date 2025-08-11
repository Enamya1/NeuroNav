import csv
import json
import time
import os
from datetime import datetime

class HandTrackingLogger:
    def __init__(self, base_dir="tracking_data"):
        self.base_dir = base_dir
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(base_dir, f"session_{self.session_id}")
        
        # Create directories
        os.makedirs(self.session_dir, exist_ok=True)
        
        # Initialize CSV files
        self.coordinates_file = os.path.join(self.session_dir, "hand_coordinates.csv")
        self.gestures_file = os.path.join(self.session_dir, "gestures.csv")
        self.session_info_file = os.path.join(self.session_dir, "session_info.json")
        
        self.init_csv_files()
        self.frame_count = 0
        self.start_time = time.time()
        
    def init_csv_files(self):
        """Initialize CSV files with headers"""
        # Coordinates CSV header
        coord_headers = [
            'frame', 'timestamp', 'hand_id', 'hand_label', 'confidence',
            'center_x', 'center_y', 'orientation',
            'thumb_tip_x', 'thumb_tip_y', 'thumb_pip_x', 'thumb_pip_y', 'thumb_extended',
            'index_tip_x', 'index_tip_y', 'index_pip_x', 'index_pip_y', 'index_extended',
            'middle_tip_x', 'middle_tip_y', 'middle_pip_x', 'middle_pip_y', 'middle_extended',
            'ring_tip_x', 'ring_tip_y', 'ring_pip_x', 'ring_pip_y', 'ring_extended',
            'pinky_tip_x', 'pinky_tip_y', 'pinky_pip_x', 'pinky_pip_y', 'pinky_extended'
        ]
        
        with open(self.coordinates_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(coord_headers)
        
        # Gestures CSV header
        gesture_headers = [
            'frame', 'timestamp', 'hand_id', 'hand_label',
            'pinch_active', 'pinch_distance',
            'fist_active', 'fist_ratio',
            'open_palm_active', 'peace_sign_active',
            'thumbs_up_active', 'pointing_active',
            'finger_count', 'active_gestures', 'stable_gestures'
        ]
        
        with open(self.gestures_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(gesture_headers)
    
    def log_hand_data(self, hand_data):
        """Log hand tracking data to CSV files"""
        current_time = time.time()
        timestamp = current_time - self.start_time
        
        # Log coordinates
        with open(self.coordinates_file, 'a', newline='') as f:
            writer = csv.writer(f)
            
            for hand_id, hand in enumerate(hand_data):
                # Prepare coordinate row
                coord_row = [
                    self.frame_count, timestamp, hand_id, hand['label'], hand['confidence'],
                    hand['center'][0], hand['center'][1], hand['orientation']
                ]
                
                # Add finger data
                finger_order = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
                for finger_name in finger_order:
                    if finger_name in hand['fingers']:
                        finger_data = hand['fingers'][finger_name]
                        coord_row.extend([
                            finger_data['tip'][0], finger_data['tip'][1],
                            finger_data['pip'][0], finger_data['pip'][1],
                            finger_data['extended']
                        ])
                    else:
                        coord_row.extend([0, 0, 0, 0, False])
                
                writer.writerow(coord_row)
        
        # Log gestures if available
        if 'gestures' in hand_data[0] if hand_data else False:
            with open(self.gestures_file, 'a', newline='') as f:
                writer = csv.writer(f)
                
                for hand_id, hand in enumerate(hand_data):
                    gestures = hand.get('gestures', {})
                    
                    gesture_row = [
                        self.frame_count, timestamp, hand_id, hand['label'],
                        gestures.get('pinch', {}).get('active', False),
                        gestures.get('pinch', {}).get('distance', 0),
                        gestures.get('fist', {}).get('active', False),
                        gestures.get('fist', {}).get('ratio', 0),
                        gestures.get('open_palm', {}).get('active', False),
                        gestures.get('peace_sign', {}).get('active', False),
                        gestures.get('thumbs_up', {}).get('active', False),
                        gestures.get('pointing', {}).get('active', False),
                        gestures.get('finger_count', {}).get('count', 0),
                        '|'.join(hand.get('active_gestures', [])),
                        '|'.join(hand.get('stable_gestures', []))
                    ]
                    
                    writer.writerow(gesture_row)
        
        self.frame_count += 1
    
    def save_session_info(self, additional_info=None):
        """Save session information to JSON file"""
        session_info = {
            'session_id': self.session_id,
            'start_time': datetime.fromtimestamp(self.start_time).isoformat(),
            'end_time': datetime.now().isoformat(),
            'duration_seconds': time.time() - self.start_time,
            'total_frames': self.frame_count,
            'average_fps': self.frame_count / (time.time() - self.start_time) if time.time() - self.start_time > 0 else 0,
            'files': {
                'coordinates': os.path.basename(self.coordinates_file),
                'gestures': os.path.basename(self.gestures_file)
            }
        }
        
        if additional_info:
            session_info.update(additional_info)
        
        with open(self.session_info_file, 'w') as f:
            json.dump(session_info, f, indent=2)
        
        return session_info
    
    def get_session_stats(self):
        """Get current session statistics"""
        current_time = time.time()
        duration = current_time - self.start_time
        
        return {
            'session_id': self.session_id,
            'duration': duration,
            'frames': self.frame_count,
            'fps': self.frame_count / duration if duration > 0 else 0,
            'session_dir': self.session_dir
        }

class DataAnalyzer:
    """Analyze logged hand tracking data"""
    
    def __init__(self, session_dir):
        self.session_dir = session_dir
        self.coordinates_file = os.path.join(session_dir, "hand_coordinates.csv")
        self.gestures_file = os.path.join(session_dir, "gestures.csv")
    
    def load_coordinates(self):
        """Load coordinate data from CSV"""
        coordinates = []
        try:
            with open(self.coordinates_file, 'r') as f:
                reader = csv.DictReader(f)
                coordinates = list(reader)
        except FileNotFoundError:
            print(f"Coordinates file not found: {self.coordinates_file}")
        
        return coordinates
    
    def load_gestures(self):
        """Load gesture data from CSV"""
        gestures = []
        try:
            with open(self.gestures_file, 'r') as f:
                reader = csv.DictReader(f)
                gestures = list(reader)
        except FileNotFoundError:
            print(f"Gestures file not found: {self.gestures_file}")
        
        return gestures
    
    def analyze_hand_movement(self):
        """Analyze hand movement patterns"""
        coordinates = self.load_coordinates()
        
        if not coordinates:
            return None
        
        # Calculate movement statistics
        movements = []
        prev_center = None
        
        for row in coordinates:
            center = (float(row['center_x']), float(row['center_y']))
            
            if prev_center:
                distance = ((center[0] - prev_center[0])**2 + (center[1] - prev_center[1])**2)**0.5
                movements.append(distance)
            
            prev_center = center
        
        if movements:
            return {
                'total_movement': sum(movements),
                'average_movement': sum(movements) / len(movements),
                'max_movement': max(movements),
                'min_movement': min(movements)
            }
        
        return None
    
    def analyze_gesture_frequency(self):
        """Analyze gesture frequency"""
        gestures = self.load_gestures()
        
        if not gestures:
            return None
        
        gesture_counts = {
            'pinch': 0,
            'fist': 0,
            'open_palm': 0,
            'peace_sign': 0,
            'thumbs_up': 0,
            'pointing': 0
        }
        
        total_frames = len(gestures)
        
        for row in gestures:
            for gesture in gesture_counts.keys():
                if row.get(f'{gesture}_active', 'False').lower() == 'true':
                    gesture_counts[gesture] += 1
        
        # Calculate percentages
        gesture_percentages = {}
        for gesture, count in gesture_counts.items():
            gesture_percentages[gesture] = (count / total_frames) * 100 if total_frames > 0 else 0
        
        return {
            'counts': gesture_counts,
            'percentages': gesture_percentages,
            'total_frames': total_frames
        }
    
    def generate_report(self):
        """Generate analysis report"""
        movement_analysis = self.analyze_hand_movement()
        gesture_analysis = self.analyze_gesture_frequency()
        
        report = {
            'session_dir': self.session_dir,
            'movement_analysis': movement_analysis,
            'gesture_analysis': gesture_analysis
        }
        
        # Save report
        report_file = os.path.join(self.session_dir, "analysis_report.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        return report

def main():
    """Example usage of data logger and analyzer"""
    # Example of analyzing existing session
    import glob
    
    # Find latest session
    session_dirs = glob.glob("tracking_data/session_*")
    if session_dirs:
        latest_session = max(session_dirs)
        print(f"Analyzing session: {latest_session}")
        
        analyzer = DataAnalyzer(latest_session)
        report = analyzer.generate_report()
        
        print("\nAnalysis Report:")
        print(json.dumps(report, indent=2))
    else:
        print("No session data found. Run the hand tracker first to generate data.")

if __name__ == "__main__":
    main()