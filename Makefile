PYTHON = python

.PHONY: install ingest chunk index build query eval all clean

install:
	pip install -r requirements.txt

ingest:
	$(PYTHON) -m src.ingest.parse

chunk:
	$(PYTHON) -m src.ingest.chunk

index:
	$(PYTHON) -m src.rag.index

build: ingest chunk index

QUERY ?= "What is GRPO, and how does it differ from PPO?"
MODE ?= hybrid
query:
	$(PYTHON) -m src.rag.pipeline --query $(QUERY) --mode $(MODE)

eval:
	$(PYTHON) -m src.eval.evaluate

all: install build eval

clean:
	rm -rf data/processed/*.json data/processed/chunks.jsonl
	rm -rf data/index/
	rm -rf logs/run_logs.jsonl
	rm -rf outputs/eval_*
