# 🎯 TalentLens: AI HR Agent

Turns a pile of resumes into a ranked, explainable shortlist, then helps the recruiter source more candidates and publish the job.

## Live app link
https://talentlens-v6pci48kak3nr4prrj5gls.streamlit.app/

## Features
- **Sidebar workflow:** Overview, Role setup, Screen, Shortlist, Compare & reach out, Source, Publish.
- **Editable rubric:** paste a JD and get must-haves and knockout (eligibility) criteria. The recruiter approves them.
- **Blind, evidence-based screening:** eligibility first, then weighted scoring. Each must-have is backed by a resume quote, keyword stuffing is flagged, and missing info is marked "unclear" rather than auto-rejected.
- **Explainable shortlist:** ranked table, skills coverage matrix, red flags, confidence, interview questions, per-candidate decisions, time-saved metric.
- **Compare & outreach:** AI head-to-head comparison and personalised outreach emails. Contact details are revealed only at this stage.
- **Sourcing strings:** LinkedIn Boolean, Google X-ray and GitHub strings with one-click search links.
- **Job posting:** ready-to-publish ad, short social post, ranked platform recommendations, inclusivity check.
- **Speed:** Fast mode (default) screens with a small model, prompts are trimmed, results are cached so re-screening is instant, and interview questions are generated on demand.
- **Demo mode:** "Load demo data" in the sidebar pre-fills a JD and 6 sample resumes.

## Tech
Python, Streamlit, Groq API (gpt-oss models in JSON mode), pypdf, python-docx, pandas.

## Project structure
```
.
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── secrets.toml      # YOU create this. Never commit it.
```

## Setup (local)

1. **Install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Get a Groq API key** at https://console.groq.com → API Keys → Create.

3. **Store the key** in `.streamlit/secrets.toml` (create the folder and file):
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
   Alternative: set an environment variable instead.
   ```bash
   export GROQ_API_KEY="gsk_your_key_here"      # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."
   ```

4. **Run**
   ```bash
   streamlit run app.py
   ```
   Open http://localhost:8501.

## Deploy (Streamlit Community Cloud)
1. Push the repo to GitHub. Check that `secrets.toml` is NOT in it.
2. Go to https://share.streamlit.io → New app → pick the repo and `app.py`.
3. Open **Advanced settings → Secrets** and paste: `GROQ_API_KEY = "gsk_your_key_here"`.
4. Deploy. Free apps sleep after inactivity, so open the URL a few minutes before a demo.

## How to use
Click **Load demo data** in the sidebar for an instant walkthrough, or follow the sidebar steps 1 to 6 with your own JD and resumes.

## Troubleshooting
- **Rate limit / slow batch:** the app retries automatically and falls back to `llama-3.1-8b-instant`. Edit `MAX_WORKERS` in `app.py` to lower parallelism.
- **Model not found (404):** Groq retires models regularly. The app auto-detects live models and prefers `openai/gpt-oss-120b` (quality) and `openai/gpt-oss-20b` (fast). If Groq changes again, edit `QUALITY_MODELS` / `FAST_MODELS` at the top of `app.py` (see https://console.groq.com/docs/models).
- **Empty resume text:** scanned image PDFs have no extractable text. Use text-based PDFs.

## Security notes
- The API key is never hardcoded in `app.py` and there is no key input in the UI. It is read only from `.streamlit/secrets.toml` or the `GROQ_API_KEY` environment variable.
- `.streamlit/secrets.toml` and `.env` are git-ignored.
- If the key is ever exposed, delete it in the Groq console and create a new one.
- Resume data is sent to Groq for processing. Tell users this, and do not upload real personal data in a public demo.

## Responsible AI
The screening prompt ignores name, gender, age and college prestige, requires evidence for each claim, and keeps a human making the final decision. The AI ranks and explains. It does not reject candidates on its own.
