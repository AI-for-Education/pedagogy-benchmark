#!/usr/bin/env bash
set -euo pipefail

required=(
  GCP_PROJECT GCP_REGION IMAGE SERVICE_ACCOUNT GEMINI_SECRET
  GCS_PREFIX RELEASE_ID LANGUAGE_NAME LANGUAGE_CODE TRANSLATION_MODEL
)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required environment variable: ${name}" >&2
    exit 2
  fi
done

JOB_NAME="${JOB_NAME:-cdpk-core300-translate-${LANGUAGE_CODE}}"
SOURCE_URI="${GCS_PREFIX%/}/sources/core300-v2/english-source.csv"
SOURCE_MANIFEST_URI="${GCS_PREFIX%/}/sources/core300-v2/english-source.manifest.json"
OUTPUT_URI="${GCS_PREFIX%/}/translations/${RELEASE_ID}/${LANGUAGE_CODE}"
CONTAINER_ARGS="--languages,${LANGUAGE_NAME},--language-code,${LANGUAGE_CODE},--output-slug,${LANGUAGE_CODE},--model,${TRANSLATION_MODEL},--input,${SOURCE_URI},--output-dir,${OUTPUT_URI},--workers,2,--retries,6,--thinking-budget,128,--max-output-tokens,8192"
if [[ -n "${TRANSLATION_LIMIT:-}" ]]; then
  CONTAINER_ARGS="${CONTAINER_ARGS},--limit,${TRANSLATION_LIMIT}"
fi

uv run python scripts/build_core300_translation_source.py
gcloud storage cp \
  build/translations/core300-v2/english-source.csv \
  "${SOURCE_URI}" \
  --project "${GCP_PROJECT}"
gcloud storage cp \
  build/translations/core300-v2/english-source.manifest.json \
  "${SOURCE_MANIFEST_URI}" \
  --project "${GCP_PROJECT}"

gcloud run jobs deploy "${JOB_NAME}" \
  --project "${GCP_PROJECT}" \
  --region "${GCP_REGION}" \
  --image "${IMAGE}" \
  --service-account "${SERVICE_ACCOUNT}" \
  --set-secrets "GEMINI_API_KEY=${GEMINI_SECRET}:latest" \
  --tasks 1 \
  --parallelism 1 \
  --max-retries 1 \
  --task-timeout 7200s \
  --cpu 2 \
  --memory 2Gi \
  --args="${CONTAINER_ARGS}"

echo "Deployed ${JOB_NAME}"
echo "Outputs: ${OUTPUT_URI}"
echo "Execute with:"
echo "gcloud run jobs execute ${JOB_NAME} --project ${GCP_PROJECT} --region ${GCP_REGION} --wait"
