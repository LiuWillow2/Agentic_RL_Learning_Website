PYTHON = python3
STREAMLIT = streamlit

.PHONY: install ingest chunk index build query eval portal all clean

install:
	$(PYTHON) -m pip install -r requirements.txt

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

portal:
	$(STREAMLIT) run src/app/app.py

all: install build eval

clean:
	rm -rf data/processed/*.json data/processed/chunks.jsonl
	rm -rf data/index/
	rm -rf logs/run_logs.jsonl
	rm -rf outputs/eval_*
