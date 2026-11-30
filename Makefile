# Shortcuts. Everything runs inside the backend container (started with `make up` / `make up-gpu`).
EXEC = docker compose exec backend
D = /workspace/data

up:            ## start (CPU)
	docker compose up --build -d
up-gpu:        ## start with NVIDIA GPU
	docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
down:
	docker compose down
logs:
	docker compose logs -f backend worker trainer
models:        ## pre-download model weights
	$(EXEC) python download_models.py
test:          ## backend unit/API tests
	$(EXEC) python -m pytest -q
selftest:      ## evaluation scripts on synthetic data
	$(EXEC) python /eval/selftest.py
prepare:       ## MinneApple -> COCO + fixed split
	$(EXEC) python /eval/prepare_minneapple.py --src $(D)/raw/minneapple/detection --out $(D)/minneapple
reproduce:     ## all report numbers and figures
	$(EXEC) bash /eval/reproduce.sh
