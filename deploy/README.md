# Public demo on Google Cloud Run

`deploy/deploy.sh` builds the image and deploys it. **Nothing has been deployed yet**, and neither the script nor the
image build has ever been run for real: both were written without Docker, gcloud or access to npm packages. The tests run
the script with a stand-in for gcloud. Allow time for a first attempt that fails.

The live app must stay up until **January 16** ([rules](../docs/hackathon.md)).

## Steps

1. **Use a paid Gemini key.** The page can be opened from Europe, and for users in the EEA, Switzerland and the UK the
   Gemini API terms require a paid key ([constraints](../docs/constraints.md)). Turn on billing for the key's project in
   Google AI Studio. The script cannot check this, so it asks you to confirm it.
2. **Prepare your computer.** Install `gcloud`, `git` and `uv`. Create a Google Cloud project with billing.
3. **Log in:** `gcloud auth login`, with an account that owns the project.
4. **Store the key in Secret Manager** under the name `origin-gemini-key`. This prompts for it, so that it does not end
   up in your shell history:

   ```sh
   export PROJECT=your-project-id
   gcloud services enable secretmanager.googleapis.com --project="$PROJECT"
   read -rs KEY && printf %s "$KEY" | gcloud secrets create origin-gemini-key --project="$PROJECT" --data-file=-; unset KEY
   ```

   The service receives it as `GEMINI_API_KEY`. Without it, or if it is blank, the container exits and the deployment
   fails. To replace the key later, use `gcloud secrets versions add` in the same way and deploy again.
5. **Deploy what is committed:**

   ```sh
   GEMINI_KEY_IS_PAID=yes deploy/deploy.sh
   ```

   The first run downloads about 260 MB of corpus videos, which Wikimedia may slow down to half an hour. Model names
   come from the environment, `.env` or `.env.example`. The 18+ notice and what is searched are stated by `deploy/layout.tsx`,
   which replaces `web/app/layout.tsx` in the image. The image build stops if the built page lacks either.
6. **Check the address it prints**, in a private window:
   - The page shows the 18+ notice and what is searched, and no "Fixture data" banner.
   - The corpus list says the index is ready. Until then, investigations wait. How long this takes was not measured.
   - The one-button demo finishes, a source plays, and Gemini explains an edit.
   - The address of that investigation (`/investigations/inv_...`) gives a 404 in another browser.
   - Upload a file over 30 MB and a video over 3 minutes. Both are refused.
   - `gcloud storage cat "gs://$PROJECT-origin-quota/model-calls.json"` shows the calls counted so far. If your address
     is not in it, visitors are not being told apart: do not publish the address.
7. **Set a budget alert** for the project (Billing, Budgets & alerts), and a spending limit for the Gemini key if AI
   Studio offers one. An alert only warns, it stops nothing.
8. **Tear down after January 16:**

   ```sh
   gcloud run services delete origin --project="$PROJECT" --region=us-central1
   gcloud storage rm -r "gs://$PROJECT-origin-quota"
   gcloud secrets delete origin-gemini-key --project="$PROJECT"
   gcloud artifacts repositories delete cloud-run-source-deploy --project="$PROJECT" --location=us-central1
   ```

   The last one deletes every image deployed from source in that region, so skip it if other services use it. Then
   delete the key in AI Studio.

## Cost controls

| Control | Value | Past it |
|---|---|---|
| Maximum instances (`--max-instances`) | 1 | Requests wait or are refused |
| Maximum upload size | 30 MB, also for a submitted URL | 413; 422 for a URL, whose download stops there |
| Maximum submitted video duration | 3 minutes | 422 |
| Per-visitor daily limit on model calls | 60 (`VISITOR_CALLS`) | 429 until 00:00 UTC |
| Global daily limit on model calls | 400 (`GLOBAL_CALLS`) | 429 for everyone until 00:00 UTC |
| Montages built | 40 per visitor and 400 in total a day | 429 until 00:00 UTC |
| Work at once | 3 submissions being checked, 8 investigations being checked, queued or running, 3 montages | 503, try again |
| Investigations expire | After 24 hours; earlier if uploads exceed 1 GB, oldest first | 404, and the files are deleted |

Accepting a submission reserves the first model call. Each subsequent call reserves another slot before preparation.
Failed attempts count too. If queuing or video processing crosses 00:00 UTC, generation also requires a slot on the
new day. An investigation that reaches the limit part way keeps its measured results and says what was not explained.
Visitors behind one address, such as an office, share a limit.

**Expected cost.** One instance with 2 vCPU and 8 GiB, always on, is about **$4.50 a day**, before a free tier worth about
$5 a month: 86,400 s × (2 × $0.000018 + 8 × $0.000002), the us-central1
[prices](https://cloud.google.com/run/pricing) read on 2027-01-02.

Gemini costs extra. The default global limit caps generation at 400 calls per UTC day. The three-minute limit applies
only to submissions. Gemini can also watch an entire passage removed from a corpus video, which can exceed three
minutes. The call limit therefore sets no fixed token or dollar budget. To estimate spend, run investigations that
include long removals and apply each configured model's current rates to the token counts in the service logs.
Traffic is also charged, and is limited only by what one instance can send.

To change a setting, run the script again with for example `VISITOR_CALLS=120 GLOBAL_CALLS=800`. Others are `REGION`,
`SERVICE`, `CPU`, `MEMORY` and `MIN_INSTANCES`. `MIN_INSTANCES=0` is cheaper, but after a quiet period the next visitor
waits for the index to be built again.

## How it runs

- One container serves the page, the API and the demo (`deploy/server.py`).
- Files are kept in memory. A restart or a new deployment loses all investigations, including running ones. The
  daily counts survive, in a storage bucket. They hold visitors' addresses, which are replaced the next day.
- During a deployment the old and the new instance run side by side for a moment. They share the daily counts: a count
  is written only if nobody else has written since it was read, and otherwise worked out again. If the bucket cannot be
  reached, no model is called. This was tested against a stand-in for Cloud Storage, not the real one. The limits on
  work at once are per instance, so for that moment there can be twice as much.
- Only the browser that submitted a video can open its investigation, by a cookie. Uploads are sent to Gemini.
- Only corpus videos that the manifest lists under an open licence are in the image, searched and served.
- Submitted URLs are refused if they lead to a private address, also after a redirect. The service runs as an account
  that can read one secret and write one bucket.
