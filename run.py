# app/run.py
"""
YOLO Classification Client - Dual Mode (OpenCV or Web UI)
"""
import asyncio
import threading
import signal
import sys
import time
import cv2
import json
import numpy as np
from collections import deque
from http.server import HTTPServer
from concurrent.futures import ThreadPoolExecutor

from app.ws.client import WSClient
from app.yolo.detector import YoloDetector
from app.web.server import WebDisplayHandler
from app.utils.metrics import SystemMonitor, FPSMonitor, ModelMetrics  # NOVO

# Global variables
web_server = None
ws_client = None
shutdown_event = threading.Event()
frame_queue = deque(maxlen=2)
queue_lock = threading.Lock()

# Global metrics
system_monitor = None
fps_monitor = None
model_metrics = None

# Configurações padrão
DEFAULT_IPS = ['192.168.1.150', '192.168.1.188', '192.168.1.202','192.168.1.80']  # Lista de IPs para tentar
DEFAULT_PORT = '3001'
DEFAULT_MODEL = 'models/yolo11n.pt'
DEFAULT_CONFIDENCE = 0.5
DEFAULT_TARGET_FPS = 30

def show_menu():
    """Display interactive menu"""
    print("\n" + "="*50)
    print("🎯 CLIENTE DE CLASSIFICAÇÃO YOLO")
    print("="*50)
    print("\nComo demonstrar os resultados?")
    print("1. Janela OpenCV (mais rápido, baixa latência)")
    print("2. UI Web (acessível via browser, partilhável)")
    print("3. Sair")
    print("-"*50)
    
    while True:
        try:
            choice = input("Opção (1-3): ").strip()
            if choice == '1':
                return 'opencv'
            elif choice == '2':
                return 'web'
            elif choice == '3':
                print("\nAté à próxima!")
                sys.exit(0)
            else:
                print("Opção inválida. Escolha 1, 2 ou 3.")
        except KeyboardInterrupt:
            print("\n\nAté à próxima!")
            sys.exit(0)
        except Exception as e:
            print(f"Erro: {e}")

def get_server_config():
    """Get WebSocket server configuration - tries multiple IPs"""
    ws_url = None
    connected_ip = None
    
    print("\n🔍 A procurar servidor...")
    
    for ip in DEFAULT_IPS:
        test_url = f"wss://{ip}:{DEFAULT_PORT}"
        print(f"   A testar {test_url}...")
        
        try:
            import socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            result = sock.connect_ex((ip, int(DEFAULT_PORT)))
            sock.close()
            
            if result == 0:
                print(f"   ✅ Servidor encontrado em {ip}:{DEFAULT_PORT}")
                connected_ip = ip
                ws_url = test_url
                break
            else:
                print(f"   ❌ Sem resposta de {ip}")
        except Exception as e:
            print(f"   ❌ Erro ao testar {ip}: {e}")
    
    if ws_url is None:
        print("\n❌ Nenhum servidor encontrado na lista de IPs!")
        print("   Verifique se o servidor está em execução.")
        print("   IPs testados:")
        for ip in DEFAULT_IPS:
            print(f"   - {ip}:{DEFAULT_PORT}")
        sys.exit(1)
    
    print(f"\n✅ A usar servidor: {ws_url}")
    return ws_url, DEFAULT_TARGET_FPS


class OpenCVClient:
    """Simple OpenCV display client with comprehensive timing and metrics"""
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)
        self.target_fps = target_fps
        self.running = False
        self.total_frames = 0
        
        # Timing metrics storage
        self.timings = {
            'request_send': deque(maxlen=100),
            'response_wait': deque(maxlen=100),
            'network_total': deque(maxlen=100),
            'decode': deque(maxlen=100),
            'yolo_total': deque(maxlen=100),
            'yolo_preprocess': deque(maxlen=100),
            'yolo_inference': deque(maxlen=100),
            'yolo_postprocess': deque(maxlen=100),
            'draw': deque(maxlen=100),
            'display': deque(maxlen=100),
            'total_client': deque(maxlen=100)
        }
        
        # SSL context
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
    
    async def run(self):
        """Run OpenCV display client"""
        import websockets
        
        # Initialize global metrics
        global system_monitor, fps_monitor, model_metrics
        
        print(f"\n🔌 A conectar a {self.ws_url}...")
        
        # Tentativa com SSL primeiro
        try:
            async with websockets.connect(self.ws_url, ssl=self.ssl_context) as websocket:
                await self._process_stream(websocket)
        except Exception as e:
            print(f"Falha com wss://, a tentar ws://...")
            ws_url_http = self.ws_url.replace('wss://', 'ws://')
            try:
                async with websockets.connect(ws_url_http) as websocket:
                    self.ws_url = ws_url_http
                    await self._process_stream(websocket)
            except Exception as e2:
                print(f"Erro de conexão: {e2}")
    
    async def _process_stream(self, websocket):
        """Process the stream after connection"""
        global system_monitor, fps_monitor, model_metrics
        
        print("✅ Conectado ao servidor websocket")
        
        # Initialize metrics
        system_monitor = SystemMonitor(interval=1.0, max_samples=120)
        system_monitor.start()
        
        fps_monitor = FPSMonitor(window_size=30)
        model_metrics = ModelMetrics()
        
        # Receive welcome message
        try:
            welcome = await websocket.recv()
            print(f"📨 {welcome}")
        except:
            pass
        
        self.running = True
        
        # Create window
        cv2.namedWindow('YOLO Classification', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLO Classification', 1280, 720)
        
        print("\n🎯 A iniciar a classificação...")
        print("📊 Pressione 'q' ou 'ESC' para sair")
        print("-"*50)
        
        last_print_time = time.time()
        
        while self.running:
            try:
                # ==========================================
                # 1. REQUEST SEND + RESPONSE WAIT (NETWORK)
                # ==========================================
                t_request_start = time.perf_counter()
                await websocket.send(json.dumps({'type': 'request_frame'}))
                t_request_end = time.perf_counter()
                request_send_ms = (t_request_end - t_request_start) * 1000
                self.timings['request_send'].append(request_send_ms)
                
                t_wait_start = time.perf_counter()
                response = await websocket.recv()
                t_wait_end = time.perf_counter()
                response_wait_ms = (t_wait_end - t_wait_start) * 1000
                self.timings['response_wait'].append(response_wait_ms)
                
                network_total_ms = request_send_ms + response_wait_ms
                self.timings['network_total'].append(network_total_ms)
                
                data = json.loads(response)
                if 'image_data' not in data:
                    continue
                
                # ==========================================
                # 2. DECODE (receive + decode)
                # ==========================================
                t_decode_start = time.perf_counter()
                img_bytes = bytes.fromhex(data['image_data'])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                t_decode_end = time.perf_counter()
                decode_time_ms = (t_decode_end - t_decode_start) * 1000
                self.timings['decode'].append(decode_time_ms)
                
                # Update FPS for receive+decode stage
                fps_monitor.update('receive_decode')
                
                if frame is None:
                    continue
                
                # ==========================================
                # 3. YOLO INFERENCE
                # ==========================================
                t_yolo_start = time.perf_counter()
                results = self.detector.detect(frame)
                t_yolo_end = time.perf_counter()
                yolo_total_ms = (t_yolo_end - t_yolo_start) * 1000
                self.timings['yolo_total'].append(yolo_total_ms)
                
                # Update FPS for YOLO inference stage
                fps_monitor.update('yolo_inference')
                
                # Extract YOLO's internal timings
                if hasattr(results, 'speed'):
                    yolo_preprocess = results.speed.get('preprocess', 0)
                    yolo_inference = results.speed.get('inference', 0)
                    yolo_postprocess = results.speed.get('postprocess', 0)
                else:
                    yolo_preprocess = yolo_total_ms * 0.05
                    yolo_inference = yolo_total_ms * 0.92
                    yolo_postprocess = yolo_total_ms * 0.03
                
                self.timings['yolo_preprocess'].append(yolo_preprocess)
                self.timings['yolo_inference'].append(yolo_inference)
                self.timings['yolo_postprocess'].append(yolo_postprocess)
                
                # Update model metrics
                metrics = model_metrics.update(results)
                
                # ==========================================
                # 4. DRAW
                # ==========================================
                t_draw_start = time.perf_counter()
                annotated_frame = self.detector.draw(results)
                t_draw_end = time.perf_counter()
                draw_time_ms = (t_draw_end - t_draw_start) * 1000
                self.timings['draw'].append(draw_time_ms)
                
                num_detections = len(results.boxes) if results.boxes is not None else 0
                
                # ==========================================
                # 5. DISPLAY
                # ==========================================
                t_display_start = time.perf_counter()
                
                # Add timing info to frame
                y_pos = 30
                cv2.putText(annotated_frame, f"FPS: {fps_monitor.total_fps:.1f}", (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Objects: {num_detections}", (10, y_pos + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(annotated_frame, f"Network: {network_total_ms:.1f}ms", (10, y_pos + 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
                cv2.putText(annotated_frame, f"Decode: {decode_time_ms:.1f}ms", (10, y_pos + 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(annotated_frame, f"YOLO: {yolo_total_ms:.1f}ms", (10, y_pos + 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(annotated_frame, f"Draw: {draw_time_ms:.1f}ms", (10, y_pos + 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                cv2.imshow('YOLO Classification', annotated_frame)
                
                t_display_end = time.perf_counter()
                display_time_ms = (t_display_end - t_display_start) * 1000
                self.timings['display'].append(display_time_ms)
                
                # Update FPS for display stage
                fps_monitor.update('display')
                
                # ==========================================
                # 6. CALCULATE TOTAL
                # ==========================================
                total_client_ms = network_total_ms + decode_time_ms + yolo_total_ms + draw_time_ms + display_time_ms
                self.timings['total_client'].append(total_client_ms)
                
                self.total_frames += 1
                
                # Print summary every 5 seconds
                current_time = time.time()
                if current_time - last_print_time >= 5.0:
                    self._print_metrics_summary()
                    last_print_time = current_time
                
                # Check for exit key
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("\n🛑 Usuário interrompeu")
                    break
                
                # Control FPS
                elapsed = time.time() - t_request_start
                sleep_time = max(0, (1.0/self.target_fps) - elapsed)
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Erro: {e}")
                await asyncio.sleep(0.1)
        
        cv2.destroyAllWindows()
        self._print_final_stats()
        
        # Stop system monitor
        if system_monitor:
            system_monitor.stop()
    
    def _print_metrics_summary(self):
        """Print metrics summary"""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print(f"📊 METRICS SUMMARY (Frame {self.total_frames})")
        print("="*70)
        
        # System metrics
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"💻 CPU: {stats['cpu']['avg']:.1f}% (avg) | {stats['cpu']['max']:.1f}% (peak)")
            print(f"🧠 RAM: {stats['ram']['avg']:.0f}MB (avg) | {stats['ram']['max']:.0f}MB (peak)")
        
        # FPS metrics
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\n🎬 FPS:")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"   {stage}: {values['avg']:.1f} (avg) | {values['min']:.1f} (min) | {values['max']:.1f} (max)")
            print(f"   Total: {fps_stats['total']['current']:.1f}")
        
        # Model metrics
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\n🤖 Model:")
            print(f"   Avg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"   Avg Detections: {stats['num_detections']['avg']:.1f}")
            print(f"   Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def _print_final_stats(self):
        """Print final statistics"""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print("📈 FINAL STATISTICS")
        print("="*70)
        print(f"Total frames processed: {self.total_frames}")
        
        # System metrics
        if system_monitor:
            stats = system_monitor.get_stats()
            print("\n--- SYSTEM RESOURCES ---")
            print(f"CPU Average: {stats['cpu']['avg']:.1f}%")
            print(f"CPU Peak:    {stats['cpu']['max']:.1f}%")
            print(f"RAM Average: {stats['ram']['avg']:.0f} MB")
            print(f"RAM Peak:    {stats['ram']['max']:.0f} MB")
            print(f"RAM Total:   {stats['ram']['total_mb']:.0f} MB")
        
        # FPS metrics
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print("\n--- FPS METRICS ---")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"{stage:20s}: Avg: {values['avg']:6.1f} | Min: {values['min']:6.1f} | Max: {values['max']:6.1f}")
            print(f"Total FPS: {fps_stats['total']['current']:.1f}")
        
        # Model metrics
        if model_metrics:
            stats = model_metrics.get_stats()
            print("\n--- MODEL METRICS ---")
            print(f"Avg Confidence:  {stats['avg_confidence']['avg']:.3f}")
            print(f"Avg Detections:  {stats['num_detections']['avg']:.1f}")
            print(f"Detection Rate:  {stats['detection_rate']:.1f}%")
            print(f"Total Samples:   {stats['num_detections']['samples']}")
        
        print("\n--- TIMING METRICS (avg) ---")
        if self.timings['request_send']:
            print(f"Request Send:   {sum(self.timings['request_send'])/len(self.timings['request_send']):6.1f}ms")
        if self.timings['response_wait']:
            print(f"Response Wait:  {sum(self.timings['response_wait'])/len(self.timings['response_wait']):6.1f}ms")
        if self.timings['network_total']:
            print(f"Network Total:  {sum(self.timings['network_total'])/len(self.timings['network_total']):6.1f}ms")
        if self.timings['decode']:
            print(f"Decode:         {sum(self.timings['decode'])/len(self.timings['decode']):6.1f}ms")
        if self.timings['yolo_total']:
            print(f"YOLO Total:     {sum(self.timings['yolo_total'])/len(self.timings['yolo_total']):6.1f}ms")
        if self.timings['draw']:
            print(f"Draw:           {sum(self.timings['draw'])/len(self.timings['draw']):6.1f}ms")
        if self.timings['display']:
            print(f"Display:        {sum(self.timings['display'])/len(self.timings['display']):6.1f}ms")
        if self.timings['total_client']:
            print(f"TOTAL:          {sum(self.timings['total_client'])/len(self.timings['total_client']):6.1f}ms")
        
        print("="*70)
    
    def print_stats(self):
        """Legacy method for compatibility"""
        self._print_final_stats()
    
    def stop(self):
        """Stop the client"""
        self.running = False


class OptimizedWebClient:
    """Web UI client (optimized for browser display)"""
    
    def __init__(self, ws_url: str, model_path: str, confidence: float, device: str, target_fps: int = 30):
        self.ws_url = ws_url
        self.detector = YoloDetector(model_path, confidence, device)
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.running = False
        
        # Metrics for web display
        self.total_frames = 0
        self.fps = 0
        self.avg_inference_time = 0
        self.current_detections = 0
        self.detections = []
        
        # Timing metrics
        self.timings = {
            'request_send': deque(maxlen=100),
            'response_wait': deque(maxlen=100),
            'network_total': deque(maxlen=100),
            'decode': deque(maxlen=100),
            'yolo': deque(maxlen=100),
            'draw': deque(maxlen=100)
        }
        
        # Internal metrics
        self.inference_times = deque(maxlen=30)
        self.last_fps_update = time.time()
        self.fps_frame_count = 0
        self.latest_jpeg = None
        
        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        # SSL context
        self.ssl_context = None
        if ws_url.startswith('wss://'):
            import ssl
            self.ssl_context = ssl._create_unverified_context()
        
        # Statistics
        self.stats = {
            'total_frames_received': 0,
            'total_frames_processed': 0,
            'dropped_frames': 0
        }
    
    async def fetch_frames(self, websocket):
        """Background task to fetch frames continuously"""
        while self.running and not shutdown_event.is_set():
            try:
                frame_start = time.time()
                
                t_request_start = time.perf_counter()
                await websocket.send(json.dumps({'type': 'request_frame'}))
                t_request_end = time.perf_counter()
                request_send_ms = (t_request_end - t_request_start) * 1000
                self.timings['request_send'].append(request_send_ms)
                
                t_wait_start = time.perf_counter()
                response = await websocket.recv()
                t_wait_end = time.perf_counter()
                response_wait_ms = (t_wait_end - t_wait_start) * 1000
                self.timings['response_wait'].append(response_wait_ms)
                
                network_total_ms = request_send_ms + response_wait_ms
                self.timings['network_total'].append(network_total_ms)
                
                data = json.loads(response)
                
                if 'image_data' not in data:
                    continue
                
                t_decode_start = time.perf_counter()
                img_bytes = bytes.fromhex(data['image_data'])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                t_decode_end = time.perf_counter()
                decode_time_ms = (t_decode_end - t_decode_start) * 1000
                self.timings['decode'].append(decode_time_ms)
                
                if frame is None:
                    continue
                
                self.stats['total_frames_received'] += 1
                
                with queue_lock:
                    if len(frame_queue) >= frame_queue.maxlen:
                        self.stats['dropped_frames'] += 1
                    frame_queue.append(frame)
                
                elapsed = time.time() - frame_start
                sleep_time = max(0, self.frame_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                print(f"Fetch error: {e}")
                await asyncio.sleep(0.1)
    
    def process_frame(self, frame):
        """Process a single frame with metrics"""
        global model_metrics
        
        try:
            t_yolo_start = time.perf_counter()
            results = self.detector.detect(frame)
            t_yolo_end = time.perf_counter()
            inference_time = (t_yolo_end - t_yolo_start) * 1000
            self.timings['yolo'].append(inference_time)
            
            # Update model metrics
            if model_metrics:
                model_metrics.update(results)
            
            t_draw_start = time.perf_counter()
            annotated_frame = self.detector.draw(results)
            t_draw_end = time.perf_counter()
            draw_time = (t_draw_end - t_draw_start) * 1000
            self.timings['draw'].append(draw_time)
            
            if hasattr(self.detector, 'get_detection_info'):
                detections = self.detector.get_detection_info(results)
            else:
                detections = []
            
            _, buffer = cv2.imencode('.jpg', annotated_frame, 
                                    [cv2.IMWRITE_JPEG_QUALITY, 40])
            jpeg_data = buffer.tobytes()
            
            return {
                'jpeg': jpeg_data,
                'inference_time': inference_time,
                'draw_time': draw_time,
                'detections': detections,
                'num_detections': len(detections)
            }
        except Exception as e:
            print(f"Erro de processamento: {e}")
            return None
    
    async def process_frames(self):
        """Background task to process frames"""
        global fps_monitor
        
        while self.running and not shutdown_event.is_set():
            frame = None
            
            with queue_lock:
                if len(frame_queue) > 0:
                    frame = frame_queue.popleft()
            
            if frame is None:
                await asyncio.sleep(0.005)
                continue
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(self.executor, self.process_frame, frame)
            
            if result:
                self.total_frames += 1
                self.fps_frame_count += 1
                self.stats['total_frames_processed'] += 1
                
                self.inference_times.append(result['inference_time'])
                self.avg_inference_time = sum(self.inference_times) / len(self.inference_times)
                
                self.detections = result['detections']
                self.current_detections = result['num_detections']
                self.latest_jpeg = result['jpeg']
                
                # Update FPS
                if fps_monitor:
                    fps_monitor.update('display')
                    fps_monitor.update('yolo_inference')
                
                current_time = time.time()
                if current_time - self.last_fps_update >= 1.0:
                    self.fps = self.fps_frame_count
                    self.fps_frame_count = 0
                    self.last_fps_update = current_time
                    
                    # Print web client timing summary
                    avg_request = sum(self.timings['request_send']) / len(self.timings['request_send']) if self.timings['request_send'] else 0
                    avg_response = sum(self.timings['response_wait']) / len(self.timings['response_wait']) if self.timings['response_wait'] else 0
                    avg_network = sum(self.timings['network_total']) / len(self.timings['network_total']) if self.timings['network_total'] else 0
                    avg_decode = sum(self.timings['decode']) / len(self.timings['decode']) if self.timings['decode'] else 0
                    avg_yolo = sum(self.timings['yolo']) / len(self.timings['yolo']) if self.timings['yolo'] else 0
                    avg_draw = sum(self.timings['draw']) / len(self.timings['draw']) if self.timings['draw'] else 0
                    
                    print(f"\n📊 WEB CLIENT | FPS: {self.fps}")
                    print(f"   Request: {avg_request:.1f}ms | Response: {avg_response:.1f}ms | Network: {avg_network:.1f}ms")
                    print(f"   Decode: {avg_decode:.1f}ms | YOLO: {avg_yolo:.1f}ms | Draw: {avg_draw:.1f}ms")
                
                self.update_web_server_data()
            
            await asyncio.sleep(0.001)
    
    def update_web_server_data(self):
        """Update shared data for web server"""
        global web_server
        if web_server:
            web_server.total_frames = self.total_frames
            web_server.fps = self.fps
            web_server.avg_inference_time = round(self.avg_inference_time, 1)
            web_server.current_detections = self.current_detections
            
            web_server.detections = [
                {
                    'class_name': d.get('class_name', 'Unknown'),
                    'confidence': f"{d.get('confidence', 0)*100:.1f}"
                }
                for d in self.detections[:10]
            ]
            
            with WebDisplayHandler.frame_lock:
                WebDisplayHandler.latest_frame = self.latest_jpeg
    
    async def run(self):
        """Run web client"""
        global system_monitor, fps_monitor, model_metrics
        
        import websockets
        
        # Initialize metrics
        system_monitor = SystemMonitor(interval=1.0, max_samples=120)
        system_monitor.start()
        
        fps_monitor = FPSMonitor(window_size=30)
        model_metrics = ModelMetrics()
        
        print(f"\n🔌 A conectar a {self.ws_url}...")
        
        try:
            async with websockets.connect(self.ws_url, ssl=self.ssl_context) as websocket:
                await self._process_stream(websocket)
        except Exception as e:
            print(f"Falha com wss://, tentar utilizar ws://...")
            ws_url_http = self.ws_url.replace('wss://', 'ws://')
            try:
                async with websockets.connect(ws_url_http) as websocket:
                    self.ws_url = ws_url_http
                    await self._process_stream(websocket)
            except Exception as e2:
                print(f"❌ Erro de conexão: {e2}")
        
        if system_monitor:
            system_monitor.stop()
    
    async def _process_stream(self, websocket):
        """Process the stream after connection"""
        print("✅ Conectado ao servidor streaming")
        
        try:
            welcome = await websocket.recv()
            print(f"📨 {welcome}")
        except:
            pass
        
        self.running = True
        
        fetch_task = asyncio.create_task(self.fetch_frames(websocket))
        process_task = asyncio.create_task(self.process_frames())
        
        last_print_time = time.time()
        
        while self.running and not shutdown_event.is_set():
            # Print metrics summary every 10 seconds
            current_time = time.time()
            if current_time - last_print_time >= 10.0:
                self._print_metrics_summary()
                last_print_time = current_time
            
            await asyncio.sleep(0.1)
        
        fetch_task.cancel()
        process_task.cancel()
        
        self._print_final_stats()
    
    def _print_metrics_summary(self):
        """Print metrics summary for web client"""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print(f"📊 WEB CLIENT METRICS (Frame {self.total_frames})")
        print("="*70)
        
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"💻 CPU: {stats['cpu']['avg']:.1f}% (avg) | {stats['cpu']['max']:.1f}% (peak)")
            print(f"🧠 RAM: {stats['ram']['avg']:.0f}MB (avg) | {stats['ram']['max']:.0f}MB (peak)")
        
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\n🎬 FPS: {fps_stats['total']['current']:.1f}")
            for stage, values in fps_stats.items():
                if stage != 'total':
                    print(f"   {stage}: {values['avg']:.1f} (avg)")
        
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\n🤖 Model:")
            print(f"   Avg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"   Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def _print_final_stats(self):
        """Print final statistics"""
        global system_monitor, fps_monitor, model_metrics
        
        print("\n" + "="*70)
        print("📈 WEB CLIENT FINAL STATISTICS")
        print("="*70)
        print(f"Frames received: {self.stats['total_frames_received']}")
        print(f"Frames processed: {self.stats['total_frames_processed']}")
        print(f"Frames dropped: {self.stats['dropped_frames']}")
        
        if system_monitor:
            stats = system_monitor.get_stats()
            print(f"\nCPU Average: {stats['cpu']['avg']:.1f}%")
            print(f"CPU Peak:    {stats['cpu']['max']:.1f}%")
            print(f"RAM Average: {stats['ram']['avg']:.0f} MB")
            print(f"RAM Peak:    {stats['ram']['max']:.0f} MB")
        
        if fps_monitor:
            fps_stats = fps_monitor.get_stats()
            print(f"\nFPS: {fps_stats['total']['current']:.1f}")
        
        if model_metrics:
            stats = model_metrics.get_stats()
            print(f"\nAvg Confidence: {stats['avg_confidence']['avg']:.3f}")
            print(f"Detection Rate: {stats['detection_rate']:.1f}%")
        
        print("="*70)
    
    def stop(self):
        """Stop the client"""
        self.running = False
        self.executor.shutdown(wait=False)


def run_web_server_thread(port, use_https, cert_path):
    """Run web server in a separate thread"""
    global web_server
    
    class CustomWebServer(HTTPServer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.total_frames = 0
            self.fps = 0
            self.avg_inference_time = 0
            self.current_detections = 0
            self.detections = []
    
    if use_https:
        import ssl
        from app.web.server import generate_self_signed_cert
        
        web_server = CustomWebServer(('0.0.0.0', port), WebDisplayHandler)
        cert_full_path, key_full_path = generate_self_signed_cert(cert_path)
        
        if cert_full_path and key_full_path:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(cert_full_path, key_full_path)
            web_server.socket = ssl_context.wrap_socket(web_server.socket, server_side=True)
            protocol = "https"
        else:
            protocol = "http"
    else:
        web_server = CustomWebServer(('0.0.0.0', port), WebDisplayHandler)
        protocol = "http"
    
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    print(f"\n🌐 Interface web disponível:")
    print(f"   {protocol}://localhost:{port}")
    print(f"   {protocol}://{local_ip}:{port}")
    print("   Pressione Ctrl+C para parar\n")
    
    web_server.serve_forever()


def signal_handler(signum, frame):
    """Handle Ctrl+C gracefully"""
    print("\n\n🛑 A encerrar...")
    shutdown_event.set()
    if ws_client:
        ws_client.stop()
    if web_server:
        web_server.shutdown()
    sys.exit(0)


def main():
    # Show menu
    display_mode = show_menu()
    
    # Get configuration - tries multiple IPs
    ws_url, target_fps = get_server_config()
    
    # Configurações fixas
    model_path = DEFAULT_MODEL
    confidence = DEFAULT_CONFIDENCE
    device = 'cpu'
    
    print("\n" + "="*50)
    print("🚀 INICIANDO CLASSIFICAÇÃO")
    print("="*50)
    print(f"Modo de display: {'OpenCV' if display_mode == 'opencv' else 'Web UI'}")
    print(f"Servidor: {ws_url}")
    print(f"Modelo: {model_path}")
    print(f"Dispositivo: CPU")
    print(f"Confidence: {confidence}")
    print(f"FPS alvo: {target_fps}")
    print("="*50)
    print("\n🎯 A iniciar...\n")
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    global ws_client
    
    if display_mode == 'opencv':
        ws_client = OpenCVClient(ws_url, model_path, confidence, device, target_fps)
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\n👋 Programa terminado")
    
    else:  # web mode
        ws_client = OptimizedWebClient(ws_url, model_path, confidence, device, target_fps)
        
        use_https = ws_url.startswith('wss')
        web_port = 8443 if use_https else 8080
        
        web_thread = threading.Thread(
            target=run_web_server_thread,
            args=(web_port, use_https, 'certs'),
            daemon=True
        )
        web_thread.start()
        
        time.sleep(1)
        
        try:
            asyncio.run(ws_client.run())
        except KeyboardInterrupt:
            print("\n👋 Programa terminado")
        finally:
            if web_server:
                web_server.shutdown()


if __name__ == "__main__":
    main()