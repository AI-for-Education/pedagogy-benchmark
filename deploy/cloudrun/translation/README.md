# Core300 V2 translation job

This container runs the direct Gemini SDK translator. It does not run evaluation models.
Each Cloud Run Job handles one language and writes a CSV checkpoint to GCS after every completed
question. Re-executing the job downloads that checkpoint and resumes only unfinished rows.

## Required platform resources

- a GCP project and region;
- an Artifact Registry repository for the container image;
- a GCS bucket/prefix for frozen sources, checkpoints and completed translations;
- a Cloud Run service account with read/write access to that prefix and Secret Manager access;
- a Secret Manager secret containing `GEMINI_API_KEY`.

The service account uses Application Default Credentials for GCS. The Gemini key is injected as an
environment variable and is never copied into the image or repository.

## Build the image

```bash
export GCP_PROJECT=your-project
export GCP_REGION=europe-west2
export IMAGE="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/benchmarks/cdpk-core300-translator:VERSION"

gcloud builds submit . \
  --project "${GCP_PROJECT}" \
  --region "${GCP_REGION}" \
  --ignore-file deploy/cloudrun/translation/gcloudignore \
  --config deploy/cloudrun/translation/cloudbuild.yaml \
  --substitutions "_IMAGE=${IMAGE}"
```

Use an immutable image tag such as the Git commit, never `latest`, for a published release.

## Deploy one language job

```bash
export GCP_PROJECT=your-project
export GCP_REGION=europe-west2
export IMAGE="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/benchmarks/cdpk-core300-translator:VERSION"
export SERVICE_ACCOUNT=cdpk-translator@your-project.iam.gserviceaccount.com
export GEMINI_SECRET=gemini-api-key
export GCS_PREFIX=gs://your-bucket/pedagogy/multilingual-core300-v2
export RELEASE_ID=core300-mt-MODEL-v1
export LANGUAGE_NAME=Hausa
export LANGUAGE_CODE=ha
export TRANSLATION_MODEL=exact-provider-model-id
export TRANSLATION_LIMIT=2  # smoke test only

bash deploy/cloudrun/translation/deploy_job.sh
```

Review the planned job in Cloud Run, then execute it using the command printed by the script. Start
with `TRANSLATION_LIMIT=2`. After inspecting the smoke CSV and manifest, unset that variable and
deploy the full job. Smoke outputs have distinct filenames, so they cannot be mistaken for the
complete 321-item translation.

## Convert completed output into a Fab Bench release

```bash
uv run python scripts/prepare_core300_machine_release.py \
  --source gs://YOUR_PREFIX/sources/core300-v2/english-source.csv \
  --translation gs://YOUR_PREFIX/translations/RELEASE/ha/pedagogy_benchmark_ha_cdpk.csv \
  --translation-manifest gs://YOUR_PREFIX/translations/RELEASE/ha/pedagogy_benchmark_ha_cdpk.manifest.json \
  --release-version RELEASE \
  --language-code ha \
  --language-name Hausa
```

That command creates `data/final/<release>/ha/{dev,test}.csv`, provenance, and a draft release
manifest. The existing `build_fab_bench_inputs.py` and `score_fab_bench_results.py` then handle the
language exactly like a human-reviewed release, while preserving `machine-translated` provenance.
