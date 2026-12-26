# NeuroConsensus

NeuroConsensus is research software for studying how reviewers disagree when annotating stereoelectroencephalography (SEEG) recordings. It includes code for representing vote distributions, extracting signal features, keeping patients separate across evaluation folds and reporting when evidence is insufficient for a prediction.

## Run the included synthetic tests

Use Python 3.12 and a new virtual environment. From the repository root, run

```sh
python -m pip install -e ".[dev]"
python -m pytest tests
```

The included tests exercise label calculations, feature extraction, sensitivity analysis, model metrics and abstention codes. They use generated inputs. They do not establish localization accuracy or clinical safety.

## Source map

- `neuroconsensus/` contains the analysis library and command-line interface.
- `backend/` and `worker/` contain the research API, database migrations and job processing code.
- `frontend/` contains the review interface. Run `npm ci` and `npm run build` in that directory for a local build.
- `configs/` contains selected configuration templates. Data access requires separate permissions and local configuration.

## Distribution boundaries

This source edition is based on the 1.1.3 research checkpoint. It excludes recordings, annotations, subject crosswalks, trained models, reports, manuscript files, credentials and deployment configuration. No real research data are required for the included tests. Keep datasets, study outputs and local secrets outside this repository.

The overlap check for ds003029 and ds003876 stops until an authorized, locally reviewed crosswalk is available. An absent crosswalk must never count as evidence that two cohorts are independent. The API requires a local artifact signing secret. The services are research components and have not been cleared for deployment with patient records.

AI tools assisted with software development and testing. This project is for research only. It has no clinical validation or diagnostic authorization.

## License

The combined source distribution is available under [GPL version 3 only](LICENSE). The original NeuroConsensus checkpoint's [Apache 2.0 license and attribution](LICENSES/Apache-2.0.txt) are preserved. See [NOTICE](NOTICE) for the distribution changes. No dataset rights are granted.
