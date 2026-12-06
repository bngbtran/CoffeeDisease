# CoffeeDisease – CoffeeDoc

Coffee leaf disease classification + Vietnamese advisory assistant for coffee farmers (DDM501 – AI in DevOps, DataOps, MLOps final project).

Upload a coffee leaf photo → the **Vision** module predicts the disease (Healthy, Rust, Miner, Phoma, Cercospora) with confidence and Grad-CAM → the **Advisory** assistant (LangGraph: router → retrieval → answer → pesticide checker) explains symptoms, causes and treatment in plain Vietnamese, cites its sources, and only recommends pesticides on the permitted list.

## Repository layout

```
src/
  data/        dataset cleaning, validation, splitting
  vision/      classifier training, evaluation, inference, gRPC service
  advisory/    LangGraph assistant, knowledge base, pesticide checker
  api/         FastAPI gateway (/diagnose, /chat, /feedback, /health)
ui/            Gradio interface
pipelines/     Airflow DAGs
infra/         Dockerfiles, docker-compose, monitoring config
configs/       YAML configs (no secrets)
protos/        gRPC contracts
tests/         unit/ and integration/ tests
docs/          design docs, meeting notes, Definition of Done
notebooks/     exploration only
dataset/       data (images not in git, see dataset/README.md)
```

## Quick start

```bash
pip install uv
uv sync                       # base + dev dependencies
uv sync --extra vision        # add the extras for the module you work on: data | vision | advisory | api | ui
uv run pre-commit install --install-hooks && uv run pre-commit install --hook-type commit-msg
uv run pytest
```

## Contributing

- Technical direction (architecture, interfaces, stack): [docs/technical-direction.md](docs/technical-direction.md)
- Requirements & design (persona, goals, architecture, API, LangGraph): [docs/design/](docs/design/README.md)
- Branch (`dev`), commit messages, dev setup: [CONTRIBUTING.md](CONTRIBUTING.md)
- Done criteria: [docs/definition-of-done.md](docs/definition-of-done.md)
