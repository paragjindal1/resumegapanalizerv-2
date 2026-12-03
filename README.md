# AI Resume & Skill Gap Analyzer

A Streamlit app that compares a PDF resume with a target job using Google Gemini. It gives you:

- a match score, matching and missing skills, suggested additions and removals, and ATS keywords
- a tailored HTML resume you can download
- job listings (live, from Tavily search, when a Tavily key is set) or general market guidance
- the text extracted from your PDF, with word and character counts

## Run locally

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

Enter your Gemini API key (from Google AI Studio) in the sidebar. A Tavily key is optional and turns on live job search.

## Deploying

To use a server-side key, set `GOOGLE_API_KEY` (and optionally `TAVILY_API_KEY`) as environment variables or in `.streamlit/secrets.toml`. The key is never shown to visitors. Keys that visitors type stay in their own browser session only.

Uploaded resumes are read in memory and are not saved to disk.
