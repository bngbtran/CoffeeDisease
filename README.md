# CoffeeDisease – CoffeeDoc

Coffee leaf disease classification + Vietnamese advisory assistant for coffee farmers (DDM501 – AI in DevOps, DataOps, MLOps final project).

Upload a coffee leaf photo → the **Vision** module predicts the disease (Healthy, Rust, Miner, Phoma, Cercospora) with confidence and a CAM heatmap → the **Advisory** assistant (LangGraph: router → retrieval → answer → pesticide checker) explains symptoms, causes and treatment in plain Vietnamese, cites its sources, and only recommends pesticides on the permitted list.

## Repository layout

```
src/
  data/        dataset cleaning, validation, splitting
  vision/      classifier training, evaluation, inference, gRPC service
  advisory/    LangGraph assistant, knowledge base, pesticide checker
  api/         FastAPI gateway (/diagnose, /chat, /feedback, /health)
ui/static/     web UI (static HTML/JS served by the API)
pipelines/     Airflow DAGs
infra/         Dockerfiles, docker-compose, monitoring config
configs/       YAML configs (no secrets)
protos/        gRPC contracts
tests/         unit/ and integration/ tests
docs/          design docs, meeting notes, Definition of Done
notebooks/     exploration only
dataset/       data (images not in git, see dataset/README.md)
datasets/      dataset.zip: the built dataset, stored with Git LFS
```

## Quick start

**New team member?** Start with [docs/team-guide.md](docs/team-guide.md) (clone with Git LFS, conda env, unzip `datasets/dataset.zip`, train, run).

Run everything in the team's conda environment `msa` (Python 3.12).

```bash
conda activate msa
make train        # train the vision model on dataset/ (CPU, ~1 h) -> models/vision/
make serve-api    # API + web UI on http://localhost:8000
pytest            # tests
```

Web UI tabs: diagnose (photo → disease + heatmap + chat with citations), history, disease library, usage dashboard.

Docker: `docker compose up --build` (api + vision gRPC). Hosting (Supabase Postgres + Render): [docs/deploy.md](docs/deploy.md). Details, design deviations and known limits: [docs/mvp.md](docs/mvp.md). Model results: [docs/model-card.md](docs/model-card.md).

## Contributing

- Technical direction (architecture, interfaces, stack): [docs/technical-direction.md](docs/technical-direction.md)
- Requirements & design (persona, goals, architecture, API, LangGraph): [docs/design/](docs/design/README.md)
- Branch (`dev`), commit messages, dev setup: [CONTRIBUTING.md](CONTRIBUTING.md)
- MVP how-to and limits: [docs/mvp.md](docs/mvp.md)
- Done criteria: [docs/definition-of-done.md](docs/definition-of-done.md)
