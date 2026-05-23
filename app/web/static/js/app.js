// Update frame at ~30 FPS
function updateFrame() {
    const img = document.getElementById('videoFrame');
    img.src = '/frame.jpg?' + new Date().getTime();
}

// Fetch and update status metrics
async function updateStatus() {
    try {
        const response = await fetch('/status');
        const data = await response.json();
        
        document.getElementById('frameCount').textContent = data.total_frames;
        document.getElementById('fps').textContent = data.fps;
        document.getElementById('inferenceTime').textContent = data.avg_inference_time;
        document.getElementById('detectionCount').textContent = data.current_detections;
        
        // Update detections list
        const detectionList = document.getElementById('detectionList');
        if (data.detections && data.detections.length > 0) {
            detectionList.innerHTML = data.detections.map(d => `
                <div class="detection-item">
                    <span class="detection-class">${d.class_name}</span>
                    <span class="detection-confidence">${d.confidence}%</span>
                </div>
            `).join('');
        } else {
            detectionList.innerHTML = '<div>No objects detected</div>';
        }
    } catch (error) {
        console.error('Error fetching status:', error);
    }
}

// Start periodic updates
setInterval(updateFrame, 33);      // ~30 FPS
setInterval(updateStatus, 500);    // twice per second

// Initial loads
updateFrame();
updateStatus();