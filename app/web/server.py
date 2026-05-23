import cv2
import threading
import json
import os
import ssl
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

class WebDisplayHandler(BaseHTTPRequestHandler):
    """HTTP handler that serves HTML, static files, and annotated frames"""
    
    latest_frame = None
    frame_lock = threading.Lock()
    
    def log_message(self, format, *args):
        """Suppress default logging"""
        pass
    
    def do_GET(self):
        """Handle GET requests"""
        parsed_path = urlparse(self.path)
        path = parsed_path.path
        
        if path == '/' or path == '/index.html':
            self.serve_html()
        elif path == '/frame.jpg':
            self.serve_frame()
        elif path == '/status':
            self.serve_status()
        elif path.startswith('/static/'):
            self.serve_static(path)
        else:
            self.send_error(404)
    
    def serve_html(self):
        """Serve the main HTML page from templates folder"""
        try:
            template_path = os.path.join(os.path.dirname(__file__), 'template', 'index.html')
            with open(template_path, 'r', encoding='utf-8') as f:
                html = f.read()
            
            self.send_response(200)
            self.send_header('Content-type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(html.encode('utf-8'))
        except Exception as e:
            self.send_error(500, f"Error loading template: {e}")
    
    def serve_static(self, path):
        """Serve static files (CSS, JS)"""
        # Remove '/static/' prefix
        relative_path = path[8:]  # len('/static/') = 8
        file_path = os.path.join(os.path.dirname(__file__), 'static', relative_path)
        
        if not os.path.exists(file_path):
            self.send_error(404)
            return
        
        # Determine content type
        if file_path.endswith('.css'):
            content_type = 'text/css'
        elif file_path.endswith('.js'):
            content_type = 'application/javascript'
        else:
            content_type = 'application/octet-stream'
        
        try:
            with open(file_path, 'rb') as f:
                content = f.read()
            
            self.send_response(200)
            self.send_header('Content-type', content_type)
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500)
    
    def serve_frame(self):
        """Serve the latest annotated frame"""
        self.send_response(200)
        self.send_header('Content-type', 'image/jpeg')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        self.end_headers()
        
        with WebDisplayHandler.frame_lock:
            if WebDisplayHandler.latest_frame is not None:
                self.wfile.write(WebDisplayHandler.latest_frame)
            else:
                # Create a blank image (640x480 black image)
                blank_image = np.zeros((480, 640, 3), dtype=np.uint8)
                _, buffer = cv2.imencode('.jpg', blank_image)
                self.wfile.write(buffer.tobytes())
    
    def serve_status(self):
        """Serve status information as JSON"""
        status = {
            'total_frames': getattr(self.server, 'total_frames', 0),
            'fps': getattr(self.server, 'fps', 0),
            'avg_inference_time': getattr(self.server, 'avg_inference_time', 0),
            'current_detections': getattr(self.server, 'current_detections', 0),
            'detections': getattr(self.server, 'detections', [])
        }
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(status).encode())

def generate_self_signed_cert(cert_path="certs", cert_file="cert.pem", key_file="key.pem"):
    """Generate self-signed certificate for development"""
    import subprocess
    from pathlib import Path
    
    # Create certs directory if it doesn't exist
    Path(cert_path).mkdir(parents=True, exist_ok=True)
    
    cert_full_path = os.path.join(cert_path, cert_file)
    key_full_path = os.path.join(cert_path, key_file)
    
    if os.path.exists(cert_full_path) and os.path.exists(key_full_path):
        print(f"✅ Certificates already exist: {cert_full_path}")
        return cert_full_path, key_full_path
    
    print(f"🔐 Generating self-signed certificate...")
    
    # Generate private key and certificate
    cmd = [
        'openssl', 'req', '-x509', '-newkey', 'rsa:4096',
        '-keyout', key_full_path,
        '-out', cert_full_path,
        '-days', '365',
        '-nodes',
        '-subj', '/C=PT/ST=Lisbon/L=Lisbon/O=Omrisk/CN=localhost'
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"✅ Certificate generated: {cert_full_path}")
        print(f"✅ Private key generated: {key_full_path}")
        return cert_full_path, key_full_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to generate certificate: {e}")
        print("   Make sure openssl is installed: sudo apt-get install openssl")
        return None, None

def start_web_server(port=8443, use_https=True, cert_path="certs", cert_file="cert.pem", key_file="key.pem"):
    """
    Start HTTP or HTTPS server for web display
    
    Args:
        port: Port to listen on (default: 8443 for HTTPS, 8080 for HTTP)
        use_https: Whether to use HTTPS (default: True)
        cert_path: Path to certificate directory
        cert_file: Certificate filename
        key_file: Private key filename
    """
    server = HTTPServer(('0.0.0.0', port), WebDisplayHandler)
    
    if use_https:
        # Generate or load certificates
        cert_full_path, key_full_path = generate_self_signed_cert(cert_path, cert_file, key_file)
        
        if cert_full_path and key_full_path:
            # Create SSL context
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            try:
                ssl_context.load_cert_chain(cert_full_path, key_full_path)
                server.socket = ssl_context.wrap_socket(server.socket, server_side=True)
                protocol = "https"
                print(f"\nHTTPS server started with SSL/TLS")
            except Exception as e:
                print(f"Failed to load certificate: {e}")
                print("   Falling back to HTTP...")
                protocol = "http"
                use_https = False
        else:
            print("⚠️ Could not generate certificates, falling back to HTTP...")
            protocol = "http"
            use_https = False
    else:
        protocol = "http"
    
    # Get local IP address
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except:
        local_ip = "localhost"
    
    print(f"\n🌐 Web interface available at:")
    print(f"   {protocol}://localhost:{port}")
    print(f"   {protocol}://{local_ip}:{port}")
    print(f"   (Access from other devices at your IP address)\n")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Web server stopped")
        server.shutdown()

# Convenience functions
def start_http_server(port=8080):
    """Start HTTP server (no SSL)"""
    start_web_server(port=port, use_https=False)

def start_https_server(port=8443, cert_path="certs"):
    """Start HTTPS server with self-signed certificate"""
    start_web_server(port=port, use_https=True, cert_path=cert_path)