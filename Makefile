PYTHON ?= python

.PHONY: install index run ui mcp test evals up down

install:
	$(PYTHON) -m pip install -r requirements.txt

index:
	$(PYTHON) -m scripts.build_index

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run ui/streamlit_app.py --server.port 8501

mcp:
	$(PYTHON) -m mcp_server.server

test:
	pytest -v

evals:
	$(PYTHON) -m evals.run_evals

up:
	docker compose up --build

down:
	docker compose down
