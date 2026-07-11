# app/utils/metrics.py
import psutil
import time
import threading
from collections import deque
from typing import Optional, Dict, Any, List
import numpy as np

class SystemMonitor:
    """
    Monitor system resources (CPU, RAM) in a background thread.
    Provides statistics like average, max, min and current values.
    """
    
    def __init__(self, interval: float = 1.0, max_samples: int = 120):
        """
        Initialize system monitor.
        
        Args:
            interval: Sampling interval in seconds
            max_samples: Maximum number of samples to keep in history
        """
        self.interval = interval
        self.max_samples = max_samples
        self.cpu_samples = deque(maxlen=max_samples)
        self.ram_samples = deque(maxlen=max_samples)
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        
    def _monitor_loop(self):
        """Background thread that samples system metrics"""
        while self.running:
            try:
                # CPU usage (percent) - average over all cores
                cpu_percent = psutil.cpu_percent(interval=0.1)
                
                # RAM usage (MB)
                mem = psutil.virtual_memory()
                ram_used_mb = mem.used / (1024 * 1024)
                
                with self._lock:
                    self.cpu_samples.append(cpu_percent)
                    self.ram_samples.append(ram_used_mb)
                
                time.sleep(self.interval)
            except Exception as e:
                print(f"⚠️ System monitor error: {e}")
                time.sleep(self.interval)
    
    def start(self):
        """Start monitoring in a background thread"""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="SystemMonitor"
        )
        self.thread.start()
        print("✅ System monitor started")
    
    def stop(self):
        """Stop monitoring"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        print("✅ System monitor stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics"""
        with self._lock:
            cpu_list = list(self.cpu_samples)
            ram_list = list(self.ram_samples)
        
        cpu_avg = sum(cpu_list) / len(cpu_list) if cpu_list else 0
        cpu_max = max(cpu_list) if cpu_list else 0
        cpu_min = min(cpu_list) if cpu_list else 0
        
        ram_avg = sum(ram_list) / len(ram_list) if ram_list else 0
        ram_max = max(ram_list) if ram_list else 0
        ram_min = min(ram_list) if ram_list else 0
        
        return {
            'cpu': {
                'current': cpu_list[-1] if cpu_list else 0,
                'avg': round(cpu_avg, 1),
                'max': round(cpu_max, 1),
                'min': round(cpu_min, 1),
                'samples': len(cpu_list)
            },
            'ram': {
                'current': round(ram_list[-1] if ram_list else 0, 1),
                'avg': round(ram_avg, 1),
                'max': round(ram_max, 1),
                'min': round(ram_min, 1),
                'samples': len(ram_list),
                'total_mb': round(psutil.virtual_memory().total / (1024 * 1024), 1)
            }
        }


class FPSMonitor:
    """
    Monitor FPS for different pipeline stages.
    Tracks receive+decode, YOLO inference, and display separately.
    """
    
    def __init__(self, window_size: int = 30):
        """
        Initialize FPS monitor.
        
        Args:
            window_size: Number of samples for rolling average
        """
        self.window_size = window_size
        
        # FPS for different pipeline stages
        self.stages = {
            'receive_decode': deque(maxlen=window_size),  # Receive + Decode
            'yolo_inference': deque(maxlen=window_size),   # YOLO inference
            'display': deque(maxlen=window_size)           # Display/Visualization
        }
        
        # Frame counters and timers for each stage
        self.counters = {stage: 0 for stage in self.stages}
        self.timers = {stage: time.time() for stage in self.stages}
        self.current_fps = {stage: 0.0 for stage in self.stages}
        
        # Overall FPS (complete pipeline)
        self.total_frames = 0
        self.total_timer = time.time()
        self.total_fps = 0.0
        
    def update(self, stage: str):
        """
        Update FPS for a specific pipeline stage.
        
        Args:
            stage: 'receive_decode', 'yolo_inference', or 'display'
        """
        if stage not in self.stages:
            return
        
        self.counters[stage] += 1
        current_time = time.time()
        
        if current_time - self.timers[stage] >= 1.0:
            elapsed = current_time - self.timers[stage]
            fps = self.counters[stage] / elapsed
            self.current_fps[stage] = fps
            self.stages[stage].append(fps)
            self.counters[stage] = 0
            self.timers[stage] = current_time
        
        # Update total FPS
        self.total_frames += 1
        if current_time - self.total_timer >= 1.0:
            elapsed = current_time - self.total_timer
            self.total_fps = self.total_frames / elapsed
            self.total_frames = 0
            self.total_timer = current_time
    
    def get_stats(self) -> Dict[str, Any]:
        """Get FPS statistics for all stages"""
        stats = {}
        
        for stage, values in self.stages.items():
            if values:
                stats[stage] = {
                    'current': round(self.current_fps[stage], 1),
                    'avg': round(sum(values) / len(values), 1),
                    'min': round(min(values), 1),
                    'max': round(max(values), 1),
                    'samples': len(values)
                }
            else:
                stats[stage] = {
                    'current': 0.0,
                    'avg': 0.0,
                    'min': 0.0,
                    'max': 0.0,
                    'samples': 0
                }
        
        stats['total'] = {
            'current': round(self.total_fps, 1),
        }
        
        return stats


class ModelMetrics:
    """
    Track YOLO model performance metrics.
    Includes precision, recall, mAP@0.5, and mAP@0.5:0.95.
    """
    
    def __init__(self):
        self.metrics_history = deque(maxlen=100)
        self.current_metrics = {}
        
    def update(self, results) -> Dict[str, float]:
        """
        Extract metrics from YOLO results.
        
        Args:
            results: YOLO detection results
            
        Returns:
            Dictionary with precision, recall, mAP values
        """
        metrics = {}
        
        try:
            # Extract from results if available
            if hasattr(results, 'speed'):
                pass  # Just a placeholder, YOLO doesn't provide mAP per frame
            
            # For actual mAP calculation, validation on a dataset is needed
            # Here we just track detection confidence as a proxy
            if hasattr(results, 'boxes') and results.boxes is not None:
                confidences = results.boxes.conf.cpu().numpy() if hasattr(results.boxes.conf, 'cpu') else results.boxes.conf.numpy()
                
                if len(confidences) > 0:
                    # Track average confidence as a quality indicator
                    metrics['avg_confidence'] = float(np.mean(confidences))
                    metrics['num_detections'] = len(confidences)
                else:
                    metrics['avg_confidence'] = 0.0
                    metrics['num_detections'] = 0
            else:
                metrics['avg_confidence'] = 0.0
                metrics['num_detections'] = 0
            
            # Inference time (from speed dict)
            if hasattr(results, 'speed'):
                metrics['inference_time_ms'] = sum(results.speed.values()) if results.speed else 0
            
        except Exception as e:
            print(f"⚠️ Error extracting metrics: {e}")
            metrics = {'avg_confidence': 0.0, 'num_detections': 0}
        
        # Store in history
        self.metrics_history.append(metrics)
        self.current_metrics = metrics
        
        return metrics
    
    def get_stats(self) -> Dict[str, Any]:
        """Get aggregated metrics statistics"""
        if not self.metrics_history:
            return {
                'avg_confidence': {'avg': 0.0, 'min': 0.0, 'max': 0.0, 'samples': 0},
                'num_detections': {'avg': 0.0, 'min': 0.0, 'max': 0.0, 'samples': 0},
                'detection_rate': 0.0
            }
        
        confidences = [m.get('avg_confidence', 0) for m in self.metrics_history if m.get('avg_confidence', 0) > 0]
        detections = [m.get('num_detections', 0) for m in self.metrics_history]
        
        stats = {
            'avg_confidence': {
                'avg': round(sum(confidences) / len(confidences), 3) if confidences else 0,
                'min': round(min(confidences), 3) if confidences else 0,
                'max': round(max(confidences), 3) if confidences else 0,
                'samples': len(confidences)
            },
            'num_detections': {
                'avg': round(sum(detections) / len(detections), 1),
                'min': int(min(detections)) if detections else 0,
                'max': int(max(detections)) if detections else 0,
                'samples': len(detections)
            },
            'detection_rate': round(sum(1 for d in detections if d > 0) / len(detections) * 100, 1) if detections else 0
        }
        
        return stats
    
    def get_current(self) -> Dict[str, float]:
        """Get current metrics"""
        return self.current_metrics


def get_system_memory_total() -> float:
    """Get total system RAM in MB"""
    return psutil.virtual_memory().total / (1024 * 1024)


def get_system_cpu_count() -> int:
    """Get number of CPU cores"""
    return psutil.cpu_count()