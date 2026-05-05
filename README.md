# MenuMatch

MenuMatch estimates nutrition for UConn dining hall plates from one top-down meal photo. The API takes the image plus dining hall context (`dining_hall_id`, `meal`, and `date`), looks up the matching menu through HuskyEats, and returns predicted servings for the foods on the plate.

The pipeline first asks an OpenAI vision model to classify visible foods against the actual dining hall menu for that meal. It then estimates portions using the image, HuskyEats nutrition metadata, and a volume signal built from CLIPSeg food masks, MiDaS monocular depth, and known plate geometry. If volume estimation fails or looks unreliable, the serving estimator falls back to visual reasoning.

This repo contains the MenuMatch API and evaluation scripts. The separate MenuMatch Labeler project is used to collect labeled plate images for testing and future model improvements.

### API Setup

```bash
cd api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

### Run The API

```bash
cd api
source venv/bin/activate
export OPENAI_API_KEY=your_key_here
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/health
```

### Call `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -F "image=@samples/00b08e320cca48bea4f39a5996621c0e.jpg" \
  -F "dining_hall_id=16" \
  -F "meal=lunch" \
  -F "date=2026-03-31"
```
