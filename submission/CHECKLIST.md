# Submission checklist: steps only a person can do

Deadline: **Jan 10 2027, 23:59 PT = Jan 11, 08:59 CET**. Aim to submit a day early. Rules:
[docs/hackathon.md](../docs/hackathon.md).

## 1. Check what could not be checked while writing this

The environment used to write this pack could not download packages, open a local port or deploy. In a fresh clone
on your computer:

- [ ] `uv sync` installs from scratch.
- [ ] `cp -n .env.example .env`, add `GEMINI_API_KEY`, run `demo/start.sh`, open http://127.0.0.1:3000.
- [ ] The web app builds, sources play in **Compare**, and the evidence drawer opens.
- [ ] One investigation ends with an entry under **What the edits change**. This proves Gemini is called at runtime,
      which the rules require. Keep the log line that starts `gemini call=` from a deployed run.
- [ ] `uv run pytest -q` passes (it takes more than ten minutes).
- [ ] Decide on the corpus file `obama-weekly-2013-07-20`: after `python corpus/fetch.py` downloads everything,
      `python -m origin.orchestrator decompile` stops because that file reads as truncated. The demo does not use it.

## 2. Public live app (required)

- [ ] Turn on billing for the Gemini key's project. The terms require a paid key for users in the EEA, Switzerland
      and the UK.
- [ ] Follow [deploy/README.md](../deploy/README.md). The script and the image build have **never been run**, so allow
      time for a failed first attempt.
- [ ] Do every check in its step 6, from a private window.
- [ ] Set a budget alert.
- [ ] Put the address in `README.md`, and change "Deployment is scripted for Cloud Run" in
      `gemini-and-google-tools.md` to say that it runs there.

## 3. Public repository (required)

- [ ] Check that no key or personal file is committed, then `python3 ops/setup.py public`.
- [ ] Open the repository address while signed out.
- [ ] Decide whether to add a licence file. There is none.

## 4. Video (required)

- [ ] Record from [video-script.md](video-script.md), on the deployed app.
- [ ] Check it is between 1 and 2 minutes, then publish it **publicly** on YouTube, Vimeo or Loom.
- [ ] Watch it while signed out.

## 5. Confirm the statements made in your name

- [ ] Nothing here existed before the event (first commit: 1 January 2027), and no starter code was used.
- [ ] The third-party list and the AI coding tools in `gemini-and-google-tools.md` are complete.
- [ ] You accept the footage licences. They are as stated on each source page; nobody checked them independently.
- [ ] If more work is merged before you submit, update the texts. If `gemini-and-google-tools.md` changes, keep it
      between 150 and 300 words.

## 6. Eligibility and waiver

- [ ] Read the Submission Guide and Criteria, Builder Guide, FAQ and Event Waiver. None had been read when
      `docs/hackathon.md` was written.
- [ ] List the team members (solo or up to 4).
- [ ] Each member confirms eligibility (age of majority, not in an excluded place, not an excluded employee, judge or
      official) and agrees to the Event Waiver.

## 7. Submit the form

| Form field | Take it from |
|---|---|
| Title, one-line pitch, focus area, description | [description.md](description.md) |
| Gemini and Google tools, disclosures | [gemini-and-google-tools.md](gemini-and-google-tools.md) |
| Live app URL | step 2 |
| Repository URL | step 3 |
| Video URL | step 4 |
| Team, eligibility, waiver | step 6 |

## 8. Afterwards

- [ ] Keep the app up until **January 16**, then tear it down (deploy/README.md, step 8).
