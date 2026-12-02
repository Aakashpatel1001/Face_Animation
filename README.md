# Face Animation

Turn any photo into an interactive 60 FPS night-sky light show animation.

## Local Run

### Web UI
```bash
pip install -r requirements.txt
python manage.py runserver
```
Open `http://127.0.0.1:8000` in your browser and upload a photo.

### Desktop CLI (Optional)
```bash
pip install -r requirements-desktop.txt
python face_animation.py --photo your_photo.jpg
```

## Deploy to Render

1. Push this project to a GitHub repository.
2. On [Render](https://render.com), click **New +** -> **Blueprint** (or **Web Service**) and connect the repository.
3. Render automatically detects `render.yaml`:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python manage.py runserver`
   - **Health Check Path:** `/health`

## Deploy to Railway

1. Push this project to GitHub.
2. On [Railway](https://railway.app), click **New Project** -> **Deploy from GitHub repo**.
3. Railway detects `Procfile` / `Dockerfile` automatically and binds to `$PORT`.

## Run with Docker

```bash
docker build -t face-animation .
docker run -p 8000:8000 face-animation
```
