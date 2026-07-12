/**
 * Script JavaScript para a interface web de visualização.
 * Atualiza o frame de vídeo e as métricas de estado periodicamente.
 */

// ============================================================
// FUNÇÃO: ATUALIZAR FRAME
// ============================================================
/**
 * Atualiza o frame de vídeo na página.
 * Adiciona um timestamp à URL para evitar caching do browser.
 */
function updateFrame() {
    const img = document.getElementById('videoFrame');
    // Adiciona um parâmetro de timestamp para forçar o recarregamento da imagem
    img.src = '/frame.jpg?' + new Date().getTime();
}

// ============================================================
// FUNÇÃO: ATUALIZAR ESTADO
// ============================================================
/**
 * Busca e atualiza as métricas de estado do servidor.
 * Obtém dados como total de frames, FPS, tempo de inferência e deteções.
 */
async function updateStatus() {
    try {
        // ============================================================
        // 1. PEDIDO AO ENDPOINT /status
        // ============================================================
        const response = await fetch('/status');
        const data = await response.json();
        
        // ============================================================
        // 2. ATUALIZAÇÃO DOS ELEMENTOS HTML
        // ============================================================
        // Métricas principais
        document.getElementById('frameCount').textContent = data.total_frames;
        document.getElementById('fps').textContent = data.fps;
        document.getElementById('inferenceTime').textContent = data.avg_inference_time;
        document.getElementById('detectionCount').textContent = data.current_detections;
        
        // ============================================================
        // 3. ATUALIZAÇÃO DA LISTA DE DETEÇÕES
        // ============================================================
        const detectionList = document.getElementById('detectionList');
        if (data.detections && data.detections.length > 0) {
            // Gera HTML para cada deteção
            detectionList.innerHTML = data.detections.map(d => `
                <div class="detection-item">
                    <span class="detection-class">${d.class_name}</span>
                    <span class="detection-confidence">${d.confidence}%</span>
                </div>
            `).join('');
        } else {
            // Mensagem quando não há deteções
            detectionList.innerHTML = '<div>No objects detected</div>';
        }
    } catch (error) {
        // Em caso de erro, mostra no console
        console.error('Error fetching status:', error);
    }
}

// ============================================================
// INICIALIZAÇÃO DOS INTERVALOS
// ============================================================

// Atualiza o frame a ~30 FPS (intervalo de 33ms)
setInterval(updateFrame, 33);

// Atualiza o estado duas vezes por segundo (intervalo de 500ms)
setInterval(updateStatus, 500);

// ============================================================
// CARREGAMENTO INICIAL
// ============================================================

// Carrega o primeiro frame e o estado inicial
updateFrame();
updateStatus();