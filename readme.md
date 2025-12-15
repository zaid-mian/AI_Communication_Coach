# 🎤 AI Communication Coach – Backend Server

An advanced **AI-powered communication analysis backend** that evaluates speech, body language, and overall communication effectiveness through **batch uploads** and **real-time coaching**.

---

## 🌟 Features

### 🎯 Core Analysis
- **Speech Analysis**: Transcription, filler word detection, words-per-minute (WPM)
- **Body Language Analysis**: Eye contact tracking, posture evaluation, gesture activity
- **Sentiment Analysis**: Emotional tone detection from speech and text
- **Communication Metrics**: Overall confidence score with detailed breakdown

### ⚡ Processing Modes
- **Batch Processing**: Upload audio/video files for in-depth analysis
- **Real-time Processing**: Live coaching via WebSocket audio/video streaming
- **Progress Tracking**: Step-by-step real-time job status updates

### 📊 Output & Reports
- **JSON Output**: Structured analysis results
- **PDF Reports**: Professional reports with charts and recommendations
- **Live Feedback**: Instant coaching tips during sessions

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- FFmpeg
- 4GB+ RAM (recommended)

### Installation

```bash
git clone <repository-url>
cd ai-comm-coach
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### System Dependencies

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install ffmpeg libsm6 libxext6 -y

# macOS
brew install ffmpeg

# Windows (Chocolatey)
choco install ffmpeg
```

### Run Server

```bash
python app.py
```

Or with environment variables:

```bash
export WHISPER_SIZE=small
export UPLOAD_DIR=/tmp/ai_comm_uploads
export JOB_WORKERS=4
python app.py
```

Server runs at: **http://localhost:5000**

---

## 📁 Project Structure

```
ai-comm-coach/
├── app.py
├── static/
├── templates/
├── uploads/
├── requirements.txt
└── README.md
```

---

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|--------|--------|-------------|
| UPLOAD_DIR | /tmp/ai_comm_uploads | Upload & report directory |
| SESSION_DB | /tmp/ai_comm_sessions.db | SQLite database |
| WHISPER_SIZE | small | Whisper model size |
| WHISPER_COMPUTE | int8 | Compute type |
| JOB_WORKERS | 4 | Parallel workers |
| PORT | 5000 | Server port |
| DEBUG | False | Debug mode |
| SENTIMENT_MODEL | distilbert SST-2 | Sentiment model |

---

## 🔌 API Endpoints

### Batch Processing
- `POST /analyze`
- `GET /job/<job_id>`
- `GET /download_report/<job_id>`
- `GET /health`

### Real-time (WebSocket)
- Events: `connect`, `start_recording`, `stop_recording`, `video_frame`, `audio_chunk`

### Web Interface
- `/` – Main UI
- `/about` – About page
- `/files/<filename>` – Access files

---

## 🎮 Usage Examples

### cURL

```bash
curl -X POST -F "file=@presentation.mp4" http://localhost:5000/analyze
```

### Python

```python
import requests

with open('presentation.mp4','rb') as f:
    r = requests.post('http://localhost:5000/analyze', files={'file': f})
job_id = r.json()['job_id']
```

---

## 🔬 Analysis Metrics

### Audio
- Transcription with timestamps
- Filler word rate
- Speaking speed (WPM)
- Sentiment & emotion

### Video
- Eye contact percentage
- Posture quality
- Stability & gestures

### Overall Score
Weighted combination of all metrics.

---

## ⚙️ Advanced Configuration

```bash
export WHISPER_SIZE=medium
export WHISPER_COMPUTE=float16
export JOB_WORKERS=8
export FRAME_WIDTH=320
export FRAME_STRIDE=4
```

---

## 🐛 Troubleshooting

- Ensure FFmpeg is installed
- Reduce Whisper model size for low memory
- Check microphone permissions for real-time mode

Enable logs:

```bash
export DEBUG=true
python app.py
```

---

## 🧠 Tech Stack

### Backend
- Flask
- Socket.IO
- SQLite
- ThreadPoolExecutor

### AI Models
- Whisper (Speech-to-text)
- MediaPipe (Pose & Face)
- Hugging Face Transformers (Sentiment)
- SpeechBrain (Emotion – optional)

---

## 🚀 Deployment

### Docker

```dockerfile
FROM python:3.9-slim
RUN apt-get update && apt-get install -y ffmpeg libsm6 libxext6
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

### Cloud
- AWS EC2
- Google Compute Engine
- Azure App Service
- Heroku

---

## 👤 Author

**Muhammad Zaid**  
BS Computer Science  
Aspiring **AI / ML Engineer**  

Focused on building intelligent systems using Machine Learning, Deep Learning, and real-time AI applications.

---

## 📄 License

MIT License

---

## 🙏 Acknowledgements

- OpenAI – Whisper
- Google – MediaPipe
- Hugging Face – Transformers
- SpeechBrain Team

---

**Happy Communicating!** 🎤✨
