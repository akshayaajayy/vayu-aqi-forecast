# Deploying Vayu

The app ships as a Docker container, so it runs the same everywhere. Two free options are covered below. **Hugging Face Spaces is recommended**: the app uses about 400 MB of memory, which fits easily in Spaces' free tier but is close to the 512 MB limit of Render's free plan.

Before you start, check that it runs locally (`python app.py`) and that `pytest` passes.

## Step 0: Put the code on GitHub

This gives you a public repo for your resume and turns on the automated tests.

```bash
cd aqi_forecast_app
git init
git add .
git commit -m "Vayu AQI forecast: model, API, live data, tests, Docker"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/vayu-aqi-forecast.git
git push -u origin main
```

`aqi_model.pkl` is 34 MB, which is under GitHub's 100 MB limit, so Git LFS is not needed. After pushing, open the **Actions** tab to see the tests run. Then replace `YOUR-USERNAME/YOUR-REPO` in the badge at the top of `README.md`.

## Option A: Hugging Face Spaces (recommended)

1. Create a free account at huggingface.co.
2. Go to **New → Space**. Pick a name (for example `vayu-aqi-forecast`), choose **Docker** as the SDK and the **Blank** template, set visibility to **Public**, and create it.
3. On the Space page, open **Files → Add file → Upload files**. Drag in everything from the project folder (including `templates/`, `static/`, `aqi_model.pkl`, `aqi_cleaned.csv`, `Dockerfile` and `README.md`), then commit. The web uploader handles the large files for you.
4. The Space builds automatically (3 to 5 minutes the first time). Open the **Logs** tab if anything fails.
5. Your app will be live at `https://huggingface.co/spaces/YOUR-USERNAME/vayu-aqi-forecast`.

The YAML block at the top of `README.md` tells Hugging Face to run the Dockerfile on port 7860. Free Spaces go to sleep after a period of no visits and wake up on the next visit, which takes about a minute.

**Using git instead of the uploader:** Hugging Face requires Git LFS for files over 10 MB. In a clone of your Space, run `git lfs install` and `git lfs track "*.pkl"` before adding the files.

## Option B: Render

1. Create a free account at render.com and connect your GitHub account.
2. Choose **New → Blueprint**, select your repo, and Render reads `render.yaml` (a Docker web service with a `/health` check).
3. Deploy. The app will be at `https://vayu-aqi-forecast.onrender.com` or similar.

Free Render services sleep after 15 minutes without traffic, so the first visit afterwards is slow. If the service restarts with an out-of-memory error, use Option A or a paid instance.

## After deploying

- Open `/health` on your URL. It should show `{"data_loaded": true, "model_loaded": true}`.
- Pick a city and click **Fetch live data & predict** to check that the server can reach Open-Meteo.
- Add the live link to the top of `README.md` and to your resume.

## Updating

- **Code change:** push to GitHub (Render redeploys automatically) and upload the changed files to the Space.
- **New model:** run `python train.py`, then commit both `aqi_model.pkl` and `model_metrics.json`.
