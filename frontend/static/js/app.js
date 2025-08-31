// Voice ChatBot Frontend JavaScript
class VoiceChatBot {
    constructor() {
        this.mediaRecorder = null;
        this.audioChunks = [];
        this.isRecording = false;
        this.isProcessing = false;
        this.sessionStartTime = Date.now();
        this.messageCount = 0;
        this.totalResponseTime = 0;
        
        // UI Elements
        this.recordBtn = document.getElementById('recordBtn');
        this.recordIcon = document.getElementById('recordIcon');
        this.recordingRipple = document.getElementById('recordingRipple');
        this.voiceStatus = document.getElementById('voiceStatus');
        this.voiceActivityBar = document.getElementById('voiceActivityBar');
        this.voiceActivityLevel = document.getElementById('voiceActivityLevel');
        this.chatMessages = document.getElementById('chatMessages');
        this.processingIndicator = document.getElementById('processingIndicator');
        this.processingText = document.getElementById('processingText');
        this.textInputBtn = document.getElementById('textInputBtn');
        this.textInputContainer = document.getElementById('textInputContainer');
        this.textInput = document.getElementById('textInput');
        this.sendTextBtn = document.getElementById('sendTextBtn');
        this.audioPlayer = document.getElementById('audioPlayer');
        
        // Settings and Controls
        this.settingsBtn = document.getElementById('settingsBtn');
        this.settingsPanel = document.getElementById('settingsPanel');
        this.clearHistoryBtn = document.getElementById('clearHistoryBtn');
        this.exportBtn = document.getElementById('exportBtn');
        
        // File Upload
        this.uploadArea = document.getElementById('uploadArea');
        this.fileInput = document.getElementById('fileInput');
        this.documentList = document.getElementById('documentList');
        
        // Status indicators
        this.speechStatus = document.getElementById('speechStatus');
        this.llmStatus = document.getElementById('llmStatus');
        this.ragStatus = document.getElementById('ragStatus');
        
        // Stats
        this.messageCountElement = document.getElementById('messageCount');
        this.sessionTimeElement = document.getElementById('sessionTime');
        this.avgResponseElement = document.getElementById('avgResponse');
        this.docCountElement = document.getElementById('docCount');
        this.chunkCountElement = document.getElementById('chunkCount');
        
        this.initialize();
    }
    
    async initialize() {
        try {
            // Check browser support
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                this.showNotification('Your browser does not support audio recording', 'error');
                return;
            }
            
            // Request microphone permission
            await this.requestMicrophonePermission();
            
            // Initialize event listeners
            this.setupEventListeners();
            
            // Check service status
            await this.checkServiceStatus();
            
            // Load existing documents
            await this.loadDocuments();
            
            // Start session timer
            this.startSessionTimer();
            
            this.showNotification('Voice ChatBot initialized successfully!', 'success');
            
        } catch (error) {
            console.error('Initialization error:', error);
            this.showNotification('Failed to initialize voice chat', 'error');
        }
    }
    
    async requestMicrophonePermission() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            stream.getTracks().forEach(track => track.stop()); // Stop the stream immediately
            console.log('Microphone permission granted');
        } catch (error) {
            throw new Error('Microphone permission denied');
        }
    }
    
    setupEventListeners() {
        // Voice recording
        this.recordBtn.addEventListener('click', () => this.toggleRecording());
        
        // Text input
        this.textInputBtn.addEventListener('click', () => this.toggleTextInput());
        this.sendTextBtn.addEventListener('click', () => this.sendTextMessage());
        this.textInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendTextMessage();
            }
        });
        
        // Settings
        this.settingsBtn.addEventListener('click', () => this.toggleSettings());
        this.clearHistoryBtn.addEventListener('click', () => this.clearHistory());
        this.exportBtn.addEventListener('click', () => this.exportConversation());
        
        // File upload
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.uploadArea.addEventListener('dragover', (e) => this.handleDragOver(e));
        this.uploadArea.addEventListener('drop', (e) => this.handleFileDrop(e));
        this.fileInput.addEventListener('change', (e) => this.handleFileUpload(e));
        
        // Settings changes
        document.getElementById('voiceSelect')?.addEventListener('change', (e) => this.changeVoice(e.target.value));
        document.getElementById('modelSelect')?.addEventListener('change', (e) => this.changeModel(e.target.value));
    }
    
    async toggleRecording() {
        if (this.isRecording) {
            await this.stopRecording();
        } else {
            await this.startRecording();
        }
    }
    
    async startRecording() {
        try {
            if (this.isProcessing) {
                this.showNotification('Please wait for the current request to complete', 'warning');
                return;
            }
            
            const stream = await navigator.mediaDevices.getUserMedia({ 
                audio: {
                    echoCancellation: true,
                    noiseSuppression: true,
                    sampleRate: 16000
                } 
            });
            
            this.mediaRecorder = new MediaRecorder(stream, {
                mimeType: 'audio/webm;codecs=opus'
            });
            
            this.audioChunks = [];
            
            this.mediaRecorder.ondataavailable = (event) => {
                this.audioChunks.push(event.data);
            };
            
            this.mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(this.audioChunks, { type: 'audio/webm' });
                await this.processAudioInput(audioBlob);
                stream.getTracks().forEach(track => track.stop());
            };
            
            this.mediaRecorder.start();
            this.isRecording = true;
            
            // Update UI
            this.recordBtn.classList.add('recording');
            this.recordingRipple.classList.remove('opacity-0');
            this.recordIcon.className = 'fas fa-stop text-white text-xl';
            this.voiceStatus.textContent = 'Recording... Click to stop';
            
            // Start voice activity detection
            this.startVoiceActivityDetection(stream);
            
        } catch (error) {
            console.error('Error starting recording:', error);
            this.showNotification('Failed to start recording', 'error');
        }
    }
    
    async stopRecording() {
        if (this.mediaRecorder && this.isRecording) {
            this.mediaRecorder.stop();
            this.isRecording = false;
            
            // Update UI
            this.recordBtn.classList.remove('recording');
            this.recordingRipple.classList.add('opacity-0');
            this.recordIcon.className = 'fas fa-microphone text-white text-xl';
            this.voiceStatus.textContent = 'Processing...';
            this.voiceActivityLevel.style.width = '0%';
        }
    }
    
    startVoiceActivityDetection(stream) {
        const audioContext = new AudioContext();
        const analyser = audioContext.createAnalyser();
        const microphone = audioContext.createMediaStreamSource(stream);
        const dataArray = new Uint8Array(analyser.frequencyBinCount);
        
        microphone.connect(analyser);
        analyser.fftSize = 256;
        
        const detectActivity = () => {
            if (!this.isRecording) return;
            
            analyser.getByteFrequencyData(dataArray);
            
            let sum = 0;
            for (let i = 0; i < dataArray.length; i++) {
                sum += dataArray[i];
            }
            
            const average = sum / dataArray.length;
            const percentage = Math.min(100, (average / 128) * 100);
            
            this.voiceActivityLevel.style.width = `${percentage}%`;
            
            if (percentage > 20) {
                this.voiceActivityLevel.classList.add('voice-activity');
            } else {
                this.voiceActivityLevel.classList.remove('voice-activity');
            }
            
            requestAnimationFrame(detectActivity);
        };
        
        detectActivity();
    }
    
    async processAudioInput(audioBlob) {
        try {
            this.isProcessing = true;
            this.showProcessing('Converting speech to text...');
            
            const formData = new FormData();
            formData.append('audio_file', audioBlob, 'audio.webm');
            
            const startTime = Date.now();
            
            const response = await fetch('/api/upload-audio', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const result = await response.json();
            const responseTime = Date.now() - startTime;
            
            // Update stats
            this.updateResponseStats(responseTime);
            
            // Display user's transcribed text
            if (result.transcribed_text) {
                this.addMessage(result.transcribed_text, 'user', {
                    confidence: result.confidence,
                    processing_time: result.processing_time
                });
            }
            
            // Display assistant's response
            if (result.response_text) {
                this.addMessage(result.response_text, 'assistant', {
                    sources: result.sources,
                    audio_url: result.audio_url
                });
                
                // Play audio response if available
                if (result.audio_url) {
                    await this.playAudioResponse(result.response_text);
                }
            }
            
            this.showNotification('Voice processed successfully!', 'success');
            
        } catch (error) {
            console.error('Error processing audio:', error);
            this.showNotification('Failed to process voice input', 'error');
            this.addMessage('Sorry, I had trouble processing your voice input. Please try again.', 'assistant');
        } finally {
            this.isProcessing = false;
            this.hideProcessing();
            this.voiceStatus.textContent = 'Click to start speaking';
        }
    }
    
    async sendTextMessage() {
        const text = this.textInput.value.trim();
        if (!text || this.isProcessing) return;
        
        try {
            this.isProcessing = true;
            this.textInput.value = '';
            this.showProcessing('Generating response...');
            
            // Add user message immediately
            this.addMessage(text, 'user');
            
            const startTime = Date.now();
            
            const response = await fetch('/api/text-chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ content: text })
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const result = await response.json();
            const responseTime = Date.now() - startTime;
            
            this.updateResponseStats(responseTime);
            
            // Display assistant's response
            this.addMessage(result.response_text, 'assistant', {
                sources: result.sources,
                audio_url: result.audio_url
            });
            
            // Play audio response
            if (result.audio_url) {
                await this.playAudioResponse(result.response_text);
            }
            
        } catch (error) {
            console.error('Error sending text message:', error);
            this.showNotification('Failed to send message', 'error');
            this.addMessage('Sorry, I had trouble processing your message. Please try again.', 'assistant');
        } finally {
            this.isProcessing = false;
            this.hideProcessing();
        }
    }
    
    async playAudioResponse(text) {
        try {
            const audioUrl = `/api/synthesize-speech?text=${encodeURIComponent(text)}`;
            this.audioPlayer.src = audioUrl;
            await this.audioPlayer.play();
        } catch (error) {
            console.error('Error playing audio response:', error);
            // Don't show notification for audio playback errors
        }
    }
    
    addMessage(content, type, metadata = {}) {
        const messageDiv = document.createElement('div');
        messageDiv.className = 'flex items-start space-x-3 message-enter';
        
        const timestamp = new Date().toLocaleTimeString();
        const isUser = type === 'user';
        const isAssistant = type === 'assistant';
        
        messageDiv.innerHTML = `
            <div class="w-8 h-8 ${isUser ? 'bg-gradient-to-r from-blue-500 to-purple-500' : 'bg-gradient-to-r from-purple-500 to-pink-500'} rounded-full flex items-center justify-center flex-shrink-0">
                <i class="fas ${isUser ? 'fa-user' : 'fa-robot'} text-white text-sm"></i>
            </div>
            <div class="flex-1">
                <div class="bg-white bg-opacity-${isUser ? '20' : '10'} rounded-lg px-4 py-2 max-w-xs lg:max-w-md">
                    <p class="text-white text-sm">${content}</p>
                    ${metadata.confidence ? `<div class="text-xs text-gray-300 mt-1">Confidence: ${Math.round(metadata.confidence * 100)}%</div>` : ''}
                    ${metadata.sources && metadata.sources.length > 0 ? `<div class="text-xs text-blue-300 mt-1">${metadata.sources.length} sources used</div>` : ''}
                </div>
                <div class="message-timestamp">${timestamp}</div>
            </div>
        `;
        
        this.chatMessages.appendChild(messageDiv);
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
        
        // Update message count
        this.messageCount++;
        this.messageCountElement.textContent = this.messageCount;
    }
    
    toggleTextInput() {
        const isHidden = this.textInputContainer.classList.contains('hidden');
        if (isHidden) {
            this.textInputContainer.classList.remove('hidden');
            this.textInput.focus();
        } else {
            this.textInputContainer.classList.add('hidden');
        }
    }
    
    toggleSettings() {
        const isHidden = this.settingsPanel.classList.contains('hidden');
        if (isHidden) {
            this.settingsPanel.classList.remove('hidden');
            this.settingsPanel.classList.add('settings-panel-enter');
        } else {
            this.settingsPanel.classList.add('hidden');
        }
    }
    
    async clearHistory() {
        try {
            const response = await fetch('/api/clear-history', { method: 'DELETE' });
            if (response.ok) {
                this.chatMessages.innerHTML = `
                    <div class="flex items-start space-x-3">
                        <div class="w-8 h-8 bg-gradient-to-r from-purple-500 to-pink-500 rounded-full flex items-center justify-center flex-shrink-0">
                            <i class="fas fa-robot text-white text-sm"></i>
                        </div>
                        <div class="bg-white bg-opacity-10 rounded-lg px-4 py-2 max-w-xs lg:max-w-md">
                            <p class="text-white text-sm">
                                Hello! I'm your AI assistant. I can understand your voice, answer questions using my knowledge base, and respond with both text and speech. Try speaking to me or upload some documents to get started!
                            </p>
                        </div>
                    </div>
                `;
                this.messageCount = 0;
                this.messageCountElement.textContent = '0';
                this.totalResponseTime = 0;
                this.avgResponseElement.textContent = '0.0s';
                this.showNotification('Conversation history cleared', 'info');
            }
        } catch (error) {
            console.error('Error clearing history:', error);
            this.showNotification('Failed to clear history', 'error');
        }
    }
    
    async exportConversation() {
        try {
            const response = await fetch('/api/conversation-history');
            const history = await response.json();
            
            const dataStr = JSON.stringify(history, null, 2);
            const dataBlob = new Blob([dataStr], { type: 'application/json' });
            
            const link = document.createElement('a');
            link.href = URL.createObjectURL(dataBlob);
            link.download = `conversation_${new Date().toISOString().slice(0, 19)}.json`;
            link.click();
            
            this.showNotification('Conversation exported successfully', 'success');
        } catch (error) {
            console.error('Error exporting conversation:', error);
            this.showNotification('Failed to export conversation', 'error');
        }
    }
    
    handleDragOver(e) {
        e.preventDefault();
        this.uploadArea.classList.add('drag-over');
    }
    
    handleFileDrop(e) {
        e.preventDefault();
        this.uploadArea.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        this.uploadFiles(files);
    }
    
    handleFileUpload(e) {
        const files = e.target.files;
        this.uploadFiles(files);
    }
    
    async uploadFiles(files) {
        try {
            this.showProcessing('Uploading documents...');
            
            const formData = new FormData();
            for (let file of files) {
                formData.append('files', file);
            }
            
            const response = await fetch('/api/upload-documents', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            
            const result = await response.json();
            
            if (result.success) {
                this.showNotification(`${result.files.length} documents uploaded successfully`, 'success');
                await this.loadDocuments();
            } else {
                throw new Error(result.message);
            }
            
        } catch (error) {
            console.error('Error uploading files:', error);
            this.showNotification('Failed to upload documents', 'error');
        } finally {
            this.hideProcessing();
        }
    }
    
    async loadDocuments() {
        try {
            // This would load documents from an API endpoint
            // For now, we'll update the stats
            await this.updateKnowledgeBaseStats();
        } catch (error) {
            console.error('Error loading documents:', error);
        }
    }
    
    async checkServiceStatus() {
        try {
            const response = await fetch('/api/health');
            const status = await response.json();
            
            this.speechStatus.className = `w-3 h-3 rounded-full ${status.services.speech ? 'status-online' : 'status-offline'}`;
            this.llmStatus.className = `w-3 h-3 rounded-full ${status.services.llm ? 'status-online' : 'status-offline'}`;
            this.ragStatus.className = `w-3 h-3 rounded-full ${status.services.rag ? 'status-online' : 'status-offline'}`;
            
        } catch (error) {
            console.error('Error checking service status:', error);
            this.speechStatus.className = 'w-3 h-3 rounded-full status-error';
            this.llmStatus.className = 'w-3 h-3 rounded-full status-error';
            this.ragStatus.className = 'w-3 h-3 rounded-full status-error';
        }
    }
    
    async updateKnowledgeBaseStats() {
        // This would fetch actual stats from the API
        // For now, we'll use placeholder values
        this.docCountElement.textContent = '0';
        this.chunkCountElement.textContent = '0';
    }
    
    updateResponseStats(responseTime) {
        this.totalResponseTime += responseTime;
        const avgTime = this.messageCount > 0 ? this.totalResponseTime / this.messageCount : 0;
        this.avgResponseElement.textContent = `${(avgTime / 1000).toFixed(1)}s`;
    }
    
    startSessionTimer() {
        setInterval(() => {
            const elapsed = Date.now() - this.sessionStartTime;
            const minutes = Math.floor(elapsed / 60000);
            const seconds = Math.floor((elapsed % 60000) / 1000);
            this.sessionTimeElement.textContent = `${minutes}:${seconds.toString().padStart(2, '0')}`;
        }, 1000);
    }
    
    showProcessing(text) {
        this.processingText.textContent = text;
        this.processingIndicator.classList.remove('hidden');
    }
    
    hideProcessing() {
        this.processingIndicator.classList.add('hidden');
    }
    
    showNotification(message, type = 'info') {
        const notification = document.createElement('div');
        notification.className = `notification ${type}`;
        notification.innerHTML = `
            <div class="flex items-center justify-between">
                <span>${message}</span>
                <button onclick="this.parentElement.parentElement.remove()" class="ml-2 text-white hover:text-gray-200">
                    <i class="fas fa-times"></i>
                </button>
            </div>
        `;
        
        document.getElementById('notifications').appendChild(notification);
        
        // Auto-remove after 5 seconds
        setTimeout(() => {
            if (notification.parentElement) {
                notification.remove();
            }
        }, 5000);
    }
    
    async changeVoice(voice) {
        try {
            // This would call an API to change the voice setting
            this.showNotification(`Voice changed to ${voice}`, 'success');
        } catch (error) {
            console.error('Error changing voice:', error);
            this.showNotification('Failed to change voice', 'error');
        }
    }
    
    async changeModel(model) {
        try {
            // This would call an API to change the model setting
            this.showNotification(`LLM model changed to ${model}`, 'success');
        } catch (error) {
            console.error('Error changing model:', error);
            this.showNotification('Failed to change model', 'error');
        }
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.chatBot = new VoiceChatBot();
});

// Error handling for unhandled promise rejections
window.addEventListener('unhandledrejection', (event) => {
    console.error('Unhandled promise rejection:', event.reason);
    if (window.chatBot) {
        window.chatBot.showNotification('An unexpected error occurred', 'error');
    }
});