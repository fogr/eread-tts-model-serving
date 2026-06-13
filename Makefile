# eread-tts-model-serving — common tasks (uv-driven)
.DEFAULT_GOAL := help

# Override on the CLI, e.g. `make run PORT=9000 EXTRA=rocm`
PORT  ?= 8800
EXTRA ?= cpu            # backend extra: cpu | cu128 (NVIDIA) | rocm (AMD)
IMAGE ?= tts            # docker image name prefix
VOICE ?=                # preset voice id for `make *.wav` / `make *.opus` (empty -> default)
SPEED ?= 1.0            # speed multiplier for `make *.wav` / `make *.opus`

.PHONY: help install run run-cpu run-cu128 run-rocm dev test lint clean env \
        docker-cpu docker-cuda docker-rocm docker-run

help: ## Show this help
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install deps (EXTRA=cpu|cu128|rocm)
	uv sync --extra $(EXTRA)

env: ## Copy .env.example -> .env (won't overwrite)
	@test -f .env || cp .env.example .env && echo ".env ready"

run: install ## Start the service (EXTRA=… picks backend; reads .env)
	TTS_DEVICE=$${TTS_DEVICE:-auto} uv run uvicorn app.main:app --host 0.0.0.0 --port $(PORT)

run-cpu: ## Run on CPU (GGUF + ONNX codec)
	uv sync --extra cpu
	TTS_DEVICE=cpu uv run uvicorn app.main:app --host 0.0.0.0 --port $(PORT)

run-cu128: ## Run on NVIDIA CUDA 12.8
	uv sync --extra cu128
	TTS_DEVICE=cuda uv run uvicorn app.main:app --host 0.0.0.0 --port $(PORT)

run-rocm: ## Run on AMD ROCm 6.4 GPU (RX 9070 XT / gfx1201)
	uv sync --extra rocm
	# gfx1201 (RDNA4) isn't enumerated by ROCm 6.4 without this -> torch silently uses
	# CPU. 12.0.0 works (~0.6 RTF); 11.0.0 (RDNA3) hangs the GPU.
	HSA_OVERRIDE_GFX_VERSION=12.0.0 TTS_DEVICE=cuda uv run uvicorn app.main:app --host 0.0.0.0 --port $(PORT)

dev: install ## Start with autoreload on code changes
	uv run uvicorn app.main:app --host 0.0.0.0 --port $(PORT) --reload

%.wav: %.txt ## Synthesize file.txt -> file.wav (VOICE=, SPEED= to tune)
	uv run python -m app.cli $< $@ \
		$(if $(VOICE),--voice $(VOICE),) --speed $(SPEED)

%.opus: %.txt ## Synthesize file.txt -> file.opus (Ogg Opus, ~10x smaller)
	uv run python -m app.cli $< $@ \
		$(if $(VOICE),--voice $(VOICE),) --speed $(SPEED)

test: ## Run unit + API tests (no weights)
	uv run pytest -q

lint: ## Compile-check all sources
	uv run python -m compileall -q app tests

clean: ## Remove venv and caches
	rm -rf .venv .pytest_cache **/__pycache__ *.egg-info

docker-cpu: ## Build CPU image -> $(IMAGE)-cpu
	docker build -f docker/Dockerfile.cpu -t $(IMAGE)-cpu .

docker-cuda: ## Build CUDA image -> $(IMAGE)-cuda
	docker build -f docker/Dockerfile.cuda -t $(IMAGE)-cuda .

docker-rocm: ## Build ROCm image -> $(IMAGE)-rocm
	docker build -f docker/Dockerfile.rocm -t $(IMAGE)-rocm .

docker-run: ## Run $(IMAGE)-cpu mapping $(PORT)
	docker run --rm -p $(PORT):8800 --env-file .env $(IMAGE)-cpu
