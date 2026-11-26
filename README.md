# Bridge Inspection Challenge · Leaderboard (Streamlit)

Leaderboard and submission page of the challenge of the course **Machine Learning and Data Analysis 2026/27**,
University of Perugia (branch `ml2026`; the Object Counting Challenge is on `main`). Students upload a CSV with one
row per test record (`record_id,p_severe,inspect`) and are ranked by the **cost per element** of their decisions
(lower is better); AUC of `p_severe` and F1 of `inspect` are shown but do not change the ranking.

The leaderboard shows the **last valid submission** of every participant (not the best one), scored at once on the
whole test set (1,927 records). Equal costs are ranked by time of submission. Two grey reference rows without rank:
*Inspect everything* (€2,500) and *Inspect nothing* (€3,646). The challenge does not close.

| File | Content |
|---|---|
| `streamlit_app.py` | the page: header, leaderboard, submission form, description of the challenge |
| `leaderboard.py` | storage, participants, daily limit and ranking |
| `ml_challenge_scoring.py` | reading, validation and scoring of a submission (same rules as `check_submission.py`) |
| `requirements.txt` | Python packages for Streamlit Community Cloud |
| `assets/thumbnails.png` | eight training thumbnails with their outcome, shown in the Challenge tab |
| `.streamlit/config.toml` | theme colour and upload size |
| `secrets.toml.example` | the secrets to set in the app settings |

The labels and the submissions are **not** in this repository: they live in a **private Hugging Face dataset**
(`labels_for_app.csv`, `submissions.csv`, `participants.json`, `submissions/`), written with one commit per
submission, so the leaderboard survives restarts and hibernation of the app.

## Deploy on Streamlit Community Cloud

1. **Private dataset** on huggingface.co: *New → Dataset*, visibility *Private*; upload `labels_for_app.csv`
   (`record_id,severe_defect`).
2. **Token** on huggingface.co: *Settings → Access Tokens → Create new token*, *Fine-grained*, with **write**
   access to that dataset.
3. **App** on [share.streamlit.io](https://share.streamlit.io): *Create app* → this repository, branch **`ml2026`**,
   main file `streamlit_app.py`, optional custom URL → *Advanced settings*: Python 3.12 and, in *Secrets*, the
   content of `secrets.toml.example` with your values → *Deploy*.
4. **Check**: submit `data/sample_submission.csv` of the students' ZIP (it inspects everything): it must give cost
   €2,500, AUC 0.500, F1 0.255, inspected 100%. Look for the commit "Submission of …" in the dataset, *Reboot* the
   app and check that the leaderboard is still there. Before opening the challenge, delete `submissions.csv`,
   `participants.json` and `submissions/` from the dataset and reboot the app.
5. **Website**: in `page_content.html` replace `LEADERBOARD_URL` with the address of the app (ending with `/`); the
   iframe uses `?embed=true&embed_options=light_theme`.

## Good to know

- The app keeps the leaderboard in memory and loads it from the dataset at start: after editing the dataset by
  hand, or after changing the secrets, **reboot the app**.
- Apps with no visitors for about 12 hours hibernate; the next visitor wakes them up (about a minute). No data is
  lost.
- To remove a submission (e.g. a test), delete its row from `submissions.csv` in the dataset and reboot the app;
  to free a name, delete it from `participants.json`.
- Local test: `pip install -r requirements.txt`, put `labels_for_app.csv` in `./local_data` and run
  `streamlit run streamlit_app.py`.
