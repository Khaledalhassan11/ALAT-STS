# Alat voice assistant

A voice assistant for [alat.com](https://alat.com/en/). Visitors talk or type, in Arabic or English, and it answers from what the website says. When a page would help (careers, partnership form, supplier registration, contact, reporting misconduct and so on), it puts that page on screen.

## Run it

```powershell
.venv\Scripts\python.exe run_alat.py
```

- Assistant: http://127.0.0.1:7870/
- Dashboard: http://127.0.0.1:7870/dashboard

On a new computer (Python 3.12, Node 22):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd web; npm ci; npm run build; cd ..
copy .env.example .env
```

Then fill in the keys in `.env`:

| Key | Used for |
|---|---|
| `WITTIFY_TTS_API_KEY` | The voice. Required. |
| `NABEH_API_KEY` | Speech recognition, and the language model when Groq is not available. Required. |
| `GROQ_API_KEY` | Language model, and the last resort for speech recognition. Optional: Nabeh does both without it. |
| `WITTIFY_ASR_API_KEY` | Speech recognition when Nabeh fails. Optional. |

Restart after changing `.env`.

Wittify's voice service answers only inside Saudi Arabia. On a server there, leave `WITTIFY_VIA=server`. Anywhere else set `WITTIFY_VIA=browser`: each caller's browser then holds the connection to Wittify and passes the audio on, while the server still decides what is said, when it stops and what is recorded. In that mode:

- The caller must be in Saudi Arabia. Otherwise the page says why there is no voice, and shows the answers as text.
- `APP_PASSCODE` must be set, or the server ignores the setting and connects to Wittify itself.
- Whoever signs in can read the key in their browser. Put a separate one with an expiry date in `WITTIFY_BROWSER_API_KEY`; left blank, they are given `WITTIFY_TTS_API_KEY`.
- With `PUBLIC_CALLS=true`, visitors who have not signed in are not given the key, so they get text without a voice.

Speech recognition is tried in the order of `STT_PROVIDER` (`nabeh,wittify,groq`). `STT_PROVIDER=auto` listens with Nabeh and Groq together instead and uses Groq for English sentences. English is understood much better that way: Nabeh and Wittify sometimes write a clear English question as Arabic. The measurements are in `alat/config.py`.

## What it knows

Everything it may say is in three files. Restart after editing any of them.

- `data/alat_knowledge.md`: the facts, taken from alat.com on 30 December 2026.
- `data/links.json`: the pages it can show, and when to show each.
- `data/people.json`: names of executives, board members and partners in both languages, so that a name the speech recognition got slightly wrong is still understood. Add new people here as well as in the facts.

Answers are short: a sentence or two, and for a long list a couple of items and the page with the rest. Asked for details it says about four or five sentences, and asked to name them all it names them all. The limits are `PLAIN_WORDS` and `DETAIL_WORDS` in `alat/agent.py`.

It remembers the whole conversation. If the connection drops, starting again within 10 minutes on the same page carries on where it stopped. After a normal ending, the next conversation starts fresh.

It does not read the website live, so **update the facts when the website changes**. It is told to say it doesn't know rather than guess. It gives no prices, salaries, phone numbers or investment advice, because the website has none to give, and it never asks for personal details: it sends people to Alat's own forms.

## Put it on a website

```html
<script src="https://YOUR-SERVER/widget.js" data-lang="ar" defer></script>
```

This adds a "Talk to Alat" button that opens the assistant in a panel. On the server set:

- `EMBED_ORIGINS`: the sites allowed to show it, for example `https://alat.com`
- `PUBLIC_CALLS=true`: lets visitors in without the passcode
- `APP_PASSCODE`: still protects the dashboard

The server must be on https, or browsers block the microphone.

## Dashboard

Conversations are recorded, and the page tells visitors so. The dashboard shows what they asked about, who they were, and the questions the assistant could not answer. Without `APP_PASSCODE` it opens only on the computer running the server. Set `RECORDING_ENABLED=false` to record nothing.

## Deploy

`Dockerfile` builds one container on one port, and `render.yaml` sets it up on Render:

1. In the Render dashboard, create a new Blueprint and choose this repository.
2. Fill in the values it asks for: `GROQ_API_KEY`, `NABEH_API_KEY`, `WITTIFY_TTS_API_KEY`, `WITTIFY_ASR_API_KEY` and `APP_PASSCODE`. Leave `WITTIFY_BROWSER_API_KEY` blank unless you have a separate key for callers' browsers. Render asks only once; later changes, and secrets added to `render.yaml` later, are made on the service's Environment page. **Don't leave `APP_PASSCODE` blank**, or anyone with the address can start conversations.
3. Open the service's address and sign in with the passcode. The dashboard is at `/dashboard`.

Render has no servers in Saudi Arabia, so `render.yaml` sets `WITTIFY_VIA=browser`.

Every push to `main` deploys again. There is no disk. What the assistant knows is in `data/`, so it is in every deploy; recordings and the dashboard start empty after each deploy or restart. `RECORDINGS_MAX_MB` deletes the oldest recordings before they fill the server's temporary storage.

`MAX_CONCURRENT_CALLS` (8, and 4 on Render to fit its 512 MB) and `MAX_CALL_MINUTES` (15) limit what a public page can spend.

With `WITTIFY_VIA=browser` every call has its own Wittify connection. With `server`, all calls share one, which speaks one line at a time, because Wittify asks for one connection per client. One visitor hears the first word of an answer in about 1 to 3 seconds. With four conversations asking non-stop at the same time it took 4 to 6. Ask Wittify about more connections before a public launch.

## How a turn works

```
microphone → turn detection (Silero, local) → speech recognition (Nabeh, then Wittify, then Groq)
           → language model with the facts (Groq, then Nabeh)
           → numbers and names written as spoken → Wittify voice (from the server, or through the page) → speaker
```

| File | Does |
|---|---|
| `alat/realtime.py` | One conversation: turns, interruptions, pages, ending |
| `alat/agent.py` | The prompt, and cutting the reply into speakable pieces |
| `alat/providers.py` | Groq, Nabeh and Wittify |
| `alat/script.py`, `repair.py` | Goodbyes; "say that again" |
| `alat/speechnorm.py` | Numbers, dates, currencies and names as words |
| `alat/recording.py` | Recordings and their summaries |
| `alat/server.py`, `config.py` | Pages, sign-in, settings |
| `web/` | Assistant page, widget and dashboard |
| `web/src/voice/wittify-relay.js` | The page's half of `WITTIFY_VIA=browser`: holds the connection to Wittify |

## Check it

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
node --test web/src/lib/derive.test.js
.venv\Scripts\python.exe tests\live_check.py
```

The last one asks the running assistant the standard questions and prints its answers. It uses the real services, and cannot sign in, so it needs `APP_PASSCODE` blank. With no arguments it runs the English and Arabic sets. Add your own questions in quotes to ask those instead.

After changing the facts or the prompt, run the quiz:

```powershell
.venv\Scripts\python.exe -X utf8 tests\quiz.py
```

It holds about 155 questions' worth of conversations with the real language model and checks the facts, the length, the page shown and what is remembered. `--bad` prints only the failures, `--times 3` repeats them, and `--judge` has a second model look for claims the facts do not support. That second model is often wrong, so read what it says before acting on it. Naming a group (`facts lists details context long limits`) runs only that one.
