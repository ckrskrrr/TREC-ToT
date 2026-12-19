# Live demo plan (~4 minutes of the ~15-minute presentation)

Four real test queries, one per kind of robustness. All are ranked #1 by the full system,
their LLM answers are cached (instant, no API quota), and the page marks the known answer.

| # | Query (theme) | Known answer | LLM off | LLM on | What it shows |
|---|---|---|---|---|---|
| 1 | Obscure movie: *monster in a cul-de-sac* | Salvage (2009) | #9 | **#1** | The LLM alone never guessed it; our search found it, the LLM ranked it first |
| 2 | Wrong year: *human vs. aliens martial arts* | Arena (1989) | not in top 10 | **#1** | The user says "mid-90s"; soft filters never drop a movie for one wrong detail |
| 3 | Negation: *no fish, piranha or shark* | Creepshow 2 (1987) | not in top 10 | **#1** | "It's NOT…" is understood (shown as "not: fish, piranha, shark") |
| 4 | Changed detail: *Dracula, decade changed* | Dracula Has Risen from the Grave (1968) | #2 | **#1** | We changed "'80s" to "'90s" on purpose; hard filters would drop it to #201 |

## Before recording (2 minutes)
1. Start the server: `C:\trec-tot-data\venv\Scripts\python.exe scripts\serve.py`
2. Open http://127.0.0.1:8000 and wait ~1 minute (indexes load in the background).
3. Paste and search each query below once, to check that every result appears instantly with the green box.
4. Leave "Use LLM" checked. Zoom the browser so the first two results are visible.
5. Keep this file open next to the browser so you can copy each query.

## Queries to paste (copy each one exactly)
Exact text = cached answers (instant, no API calls) and the green "Known answer" box. If a word is changed or
cut off, search still works but makes 3 live LLM calls, may rank differently, and shows no green box.

**1. Obscure movie** (Salvage (2009))

> If I recall, a military experiment (monster) escaped and was tracked to a suburban cul-de-sac by soldiers. I believe this was in Ireland or England. Area was locked down as the monster went house to house and killed the civilians.

**2. Wrong year** (Arena (1989))

> Hear me out on this one, but I am pretty sure this was a real movie: Martial arts movie where the human is fighting aliens. Obviously not a fair fight, so there was a way that they adjusted their strengths so even the whole thing. I think there were big puppets for some of the aliens. I had to have seen this movie in the mid-90s, if in fact it is real.

**3. Negation** (Creepshow 2 (1987))

> Hello all, I only remember to see a couple enjoying there vacation somewhere far away on a boat in between a big lake. It is a very very silent place and provide chilling effect. Suddenly something happens in the water. Some black oily thing they say in water. They curiously keep on searching what is this black thing and how to escape it. What is in the water they keep on investigating. This seems to be a horror movie on water. No Fish, piranha or shark. Its plain horror about water and that black some thing. This black thing keeps on coming and moving spreading over the water like oil. Later i don’t remember. Please find the name of this movie Thanks in advance…

**4. Changed detail** (Dracula Has Risen from the Grave (1968))

> I saw this movie back in the 90’s. The only scene I remember is there are hikers going up an icy mountain and one slips and knocks his head off the ice. I don’t know how he doesn’t notice this but below the blood stain is Dracula buried in plain sight. I think he feeds off the blood and re-awakens. I would like to know the name and year-if possible-of this film.


## Script (oral; parentheses = actions)

**Intro (~15 s)**
"Here's our demo. Everything you'll see comes from our own index of 232 thousand Wikipedia pages.
These four examples are real questions from the test set, and the green box shows the right answer."

**1. Obscure movie (~60 s)**
(Paste query 1, uncheck "Use LLM", click Search.)
"Without the LLM, plain hybrid search already finds Salvage, but only at number 9."
(Check "Use LLM", click Search.)
"With the LLM, it's number 1. Up here you can see what the LLM did: it cleaned up the question and
turned 'Ireland or England' into a soft country filter. And here's the fun part: the LLM alone never
guessed this movie. Our search found it, and the LLM ranked it first."

**2. Wrong year (~45 s)**
(Paste query 2, click Search.)
"This person says they saw it in the mid-90s, so the LLM reads it as 1990 to 1999. But the movie,
Arena, is from 1989. Because our filters only lower scores and never remove a movie, it still comes
first. Without the LLM it isn't even in the top 10."

**3. Negation (~45 s)**
(Paste query 3, click Search.)
"People often say what a movie is NOT. Here: no fish, piranha or shark. You can see the LLM picked
that up, and the re-ranker uses it. The answer, Creepshow 2, is number 1."

**4. Changed detail (~45 s)**
(Paste query 4, click Search.)
"For this one we changed a detail on purpose, as you can see in the green box: '80s became '90s, to
simulate a false memory. It's still number 1. In our false-memory test, a hard filter would have
dropped this movie to number 201."

**Wrap (~15 s)**
"And if we switch the LLM off, it's plain hybrid search: no API calls at all, and still a useful list."

## If something goes wrong
- A search hangs on the first try: the indexes are still loading; wait ~30 s and click Search again.
- No green box: the pasted text isn't exact; copy it again from the list above.
- Typing a new query live works too (3 LLM calls each; the free quota of ~400+ calls a day resets at 3 AM Eastern).
  If the daily quota were ever used up, the system falls back to a second Gemini model automatically.
- Worst case, uncheck "Use LLM": search still works with no API at all.
