#!/usr/bin/env bash
# Deploy the public demo to Google Cloud Run. Run it after `gcloud auth login`; README.md has every step.
#
#   PROJECT=my-project GEMINI_KEY_IS_PAID=yes deploy/deploy.sh
#
# Safe to run again. It deploys what is committed, not what is merely saved.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() { echo "$*" >&2; exit 1; }

# From the environment, else .env, else .env.example. Used for model names only, never for the key.
setting() {
  local file value
  [ -z "${!1:-}" ] || { echo "${!1}"; return; }
  for file in .env .env.example; do
    [ -f "$file" ] || continue
    value="$(sed -n "s/^$1=//p" "$file" | head -n 1)"
    [ -z "$value" ] || { echo "$value"; return; }
  done
  fail "Set $1."
}

[ -n "${PROJECT:-}" ] || fail "Set PROJECT to your Google Cloud project ID."
[ "${GEMINI_KEY_IS_PAID:-}" = yes ] || fail "The page can be opened from the EEA, Switzerland and the UK, where the Gemini API terms
require a paid key. Check that the key's project has billing, then set GEMINI_KEY_IS_PAID=yes."
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-origin}"
SECRET="${SECRET:-origin-gemini-key}"
VISITOR_CALLS="${VISITOR_CALLS:-60}"
GLOBAL_CALLS="${GLOBAL_CALLS:-400}"
BUCKET="$PROJECT-$SERVICE-quota"
ACCOUNT="$SERVICE-run@$PROJECT.iam.gserviceaccount.com"
PERCEPTION="$(setting ORIGIN_MODEL_PERCEPTION)"
REASONING="$(setting ORIGIN_MODEL_REASONING)"
SETTINGS="ORIGIN_MODEL_PERCEPTION=$PERCEPTION,ORIGIN_MODEL_REASONING=$REASONING,ORIGIN_QUOTA_DIR=/quota"
SETTINGS="$SETTINGS,ORIGIN_VISITOR_DAILY_MODEL_CALLS=$VISITOR_CALLS,ORIGIN_GLOBAL_DAILY_MODEL_CALLS=$GLOBAL_CALLS"

for tool in gcloud git uv; do
  command -v "$tool" >/dev/null || fail "Please install $tool first."
done
[ -n "$(gcloud auth list --filter=status:ACTIVE --format='value(account)')" ] || fail "Log in to gcloud first."
[ -z "$(git status --porcelain)" ] || echo "Note: uncommitted changes are not deployed." >&2

echo "Preparing project $PROJECT"
gcloud services enable --project="$PROJECT" run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com iam.googleapis.com

gcloud secrets versions describe latest --secret="$SECRET" --project="$PROJECT" >/dev/null ||
  fail "Store the Gemini key in Secret Manager as $SECRET first; see deploy/README.md, step 4."

# The service runs as an account that can read this one secret and write the daily counts, nothing else.
gcloud iam service-accounts describe "$ACCOUNT" --project="$PROJECT" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SERVICE-run" --project="$PROJECT" --display-name="Origin demo"
gcloud storage buckets describe "gs://$BUCKET" --project="$PROJECT" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$BUCKET" --project="$PROJECT" --location="$REGION" \
    --uniform-bucket-level-access --public-access-prevention
# A new account can take a moment to be known everywhere.
for attempt in 1 2 3 4 5 6; do
  gcloud secrets add-iam-policy-binding "$SECRET" --project="$PROJECT" --condition=None \
    --member="serviceAccount:$ACCOUNT" --role=roles/secretmanager.secretAccessor >/dev/null && break
  [ "$attempt" -lt 6 ] || fail "Could not give $ACCOUNT access to the secret."
  sleep 10
done
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member="serviceAccount:$ACCOUNT" --role=roles/storage.objectUser >/dev/null

# Source deployments are built by this account.
NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
gcloud projects add-iam-policy-binding "$PROJECT" --condition=None \
  --member="serviceAccount:$NUMBER-compute@developer.gserviceaccount.com" --role=roles/run.builder >/dev/null

echo "Collecting the committed code and the corpus videos"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/origin.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
git archive HEAD | tar -x -C "$STAGE"
uv sync -q
# Not under data/, which .gitignore would keep from being uploaded.
uv run --no-sync python -m deploy.media "$STAGE/media"

echo "Building and deploying"
# One instance only: investigations live in its memory, so a second one would not know them.
# Processor time is always allocated, because investigations go on after the response to a submission.
gcloud run deploy "$SERVICE" --source="$STAGE" --project="$PROJECT" --region="$REGION" --quiet \
  --service-account="$ACCOUNT" \
  --allow-unauthenticated \
  --set-secrets="GEMINI_API_KEY=$SECRET:latest" \
  --max-instances=1 \
  --min-instances="${MIN_INSTANCES:-1}" \
  --execution-environment=gen2 --cpu="${CPU:-2}" --memory="${MEMORY:-8Gi}" --no-cpu-throttling --cpu-boost \
  --concurrency=80 --timeout=3600 \
  --add-volume="name=quota,type=cloud-storage,bucket=$BUCKET,mount-options=uid=1000;gid=1000" \
  --add-volume-mount="volume=quota,mount-path=/quota" \
  --set-env-vars="$SETTINGS"

echo
echo "URL: $(gcloud run services describe "$SERVICE" --project="$PROJECT" --region="$REGION" --format='value(status.url)')"
echo "Now do the checks in deploy/README.md, step 6."
