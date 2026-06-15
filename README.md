# PropAI — AI Powered Real Estate Assistant 🏠

PropAI is a Real Estate AI Assistant that helps people understand Indian real estate stuff (RERA, home loans, stamp duty, carpet area vs built-up area, etc.) by just asking questions in plain English.

It's built with FastAPI on the backend and uses Groq's Llama 3.1 model for fast responses, with a simple web UI on top.

---

## Features

- **Ask anything real estate related** — RERA, home loans, stamp duty, property documentation, tax benefits, investment advice, etc.
- **Multi-turn chat** — it remembers context within a conversation, so you can ask follow-up questions naturally.
- **Fast responses** thanks to Groq's inference speed.
- **Source attribution** — answers come with the sources they were based on, so you're not just trusting a black box.
- **Simple responsive UI** built with HTML/CSS/JS, works fine on mobile too.

---

## How it works

```text
User Query
   ↓
Frontend (HTML/CSS/JS)
   ↓
FastAPI Backend
   ↓
Prompt Processing
   ↓
Groq Llama 3.1
   ↓
Knowledge Sources
   ↓
Response + Sources
```

---

## Tech Stack

- Backend: FastAPI
- AI Model: Groq Llama 3.1 8B Instant
- Language: Python
- Frontend: HTML, CSS, JS
- Scraping: BeautifulSoup4
- HTTP client: HTTPX
- Env management: python-dotenv

---

## Project Structure

```text
PropAI/
│
├── api.py
├── scraper.py
├── requirements.txt
├── .env
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│
├── knowledge/
│
└── README.md
```

---

## Preview

**Home Screen**
![Home Screen](images_project-demo.png)

**Chat Interface**
![Chat Interface](image_project_demo_2.png)

---

## Example questions you can ask

- What is RERA and why does it matter?
- What documents do I need to buy a flat?
- What's the difference between carpet area and built-up area?
- How is stamp duty calculated in Maharashtra?
- What tax benefits do I get on a home loan?
- Is Thane a good area to invest in right now?
- What should I check before buying an under-construction property?

---

## API

### Health check
```http
GET /health
```
```json
{ "status": "healthy" }
```

### Chat
```http
POST /chat
```
Request:
```json
{ "question": "What is RERA?" }
```
Response:
```json
{
  "answer": "RERA stands for Real Estate Regulatory Authority...",
  "sources": ["Housing.com", "MagicBricks"]
}
```

---

## Setup

Clone the repo:
```bash
git clone https://github.com/yourusername/PropAI.git
cd PropAI
```

Create and activate a virtual environment:
```bash
python -m venv venv
```
Windows: `venv\Scripts\activate`
Linux/Mac: `source venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

Add your Groq API key in a `.env` file:
```env
GROQ_API_KEY=your_api_key_here
```

Run it:
```bash
uvicorn api:app --reload
```

It'll be live at `http://127.0.0.1:8000`.

---

## Knowledge Sources

Info is pulled from sites like MagicBricks, 99acres, Housing.com, and official RERA resources.

---

## Things I want to add eventually

- Price prediction
- Proper vector DB + RAG setup instead of basic scraping
- Voice input
- Multi-language support
- Property comparison tool
- Real-time market trends
- RERA project verification

---

## Contributing

Feel free to fork it, make a branch, and send a PR if you've got improvements or fixes.

---

## License

MIT

---

## Author

Sumedh Dikshit — AI & Python developer, working mostly with FastAPI, LLMs, and RAG-based apps.

If this was useful, a star on the repo would mean a lot 🙂
