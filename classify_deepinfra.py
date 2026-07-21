"""
Trip Report Classifier — DeepInfra Multi-Model Pipeline
========================================================
- Fully reconciled 25-field schema matching system prompt 100%
- Asynchronous execution with exponential backoff & resume capability
- Configurable for Gemini 2.5 Pro, Llama 3.3 70B, Qwen 2.5 72B, etc.

Installation:
    pip install aiohttp

Usage:
    python classify_deepinfra.py \
        --input to_classify.jsonl \
        --output results_gemini.jsonl \
        --errors errors_gemini.jsonl \
        --api-key YOUR_DEEPINFRA_KEY \
        --model google/gemini-2.5-pro \
        --limit 1000
"""

import asyncio
import json
import re
import time
import argparse
from pathlib import Path
import aiohttp

# ── CONFIG DEFAULTS ───────────────────────────────────────────────────────────
DEFAULT_MODEL = "google/gemini-2.5-pro"
API_URL       = "https://api.deepinfra.com/v1/openai/chat/completions"
MAX_WORKERS   = 20
BATCH_SIZE    = 3
MAX_TOKENS    = 8192
TEMPERATURE   = 0.0
MAX_RETRIES   = 6

# ── RECONCILED SCHEMA (EXACT MATCH WITH SYSTEM PROMPT) ────────────────────────
SCHEMA: dict[str, list[str]] = {
    "trip_report":                             ["yes", "no"],
    "clearly_consumed_psilocybin":             ["yes", "no", "unclear"],
    "first_time_user_of_psilocybin":           ["yes", "no", "unclear"],
    "prior_psilocybin_use":                    ["yes", "no", "unclear"],
    "stomach_content_status":                  ["fasted_empty_stomach", "full_stomach", "unclear"],
    "used_other_substances_during":            ["yes", "no", "unclear"],
    "recent_prior_use_under_2_weeks":          ["yes", "no", "unclear"],
    "overall_positive_experience":             ["yes", "no", "unclear"],
    "overall_negative_experience":             ["yes", "no", "unclear"],
    "consumption_method":                      ["raw_dried", "fresh_wet", "tea_or_liquid", "lemon_tek", "chocolate_or_edible", "unclear"],
    "estimated_psilocybin_potency_modifier":   ["standard_cubensis", "high_potency_species_or_strain", "extract_or_isolated", "unclear"],
    "redosing_behavior":                       ["single_initial_dose", "booster_dose_intentional", "booster_dose_panic_or_impulsive", "unclear"],
    "sober_tripsitter_present":                ["yes_professional_or_guide", "yes_sober_friend_trusted", "yes_sober_friend", "no_all_participants_tripping", "no_physically_alone", "unclear"],
    "somatic_distress_type":                   ["none", "gastrointestinal_nausea_vomiting", "cardiovascular_racing_heart", "neurological_tremors_seizures", "unclear_body_discomfort"],
    "ego_dissolution_indicators":              ["complete_loss_of_self", "partial_blurring_of_boundaries", "no_ego_dissolution", "unclear"],
    "reporting_timeline_proximity":            ["real_time_live_blogging", "acute_immediate_next_day", "retrospective_weeks_or_months", "long_term_years_later", "unclear"],
    "would_repeat":                            ["yes", "no", "unclear"],
    "never_again_statement":                   ["yes", "no"],
    "set":                                     ["prepared_intentional", "vulnerable_anxious", "impulsive_spontaneous", "no_or_unsure"],
    "setting":                                 ["controlled_safe", "uncontrolled_high_stimulus", "interrupted_compromised", "no_or_unsure"],
    "difficult_challenging_experience":        ["none", "mild_transitional_distress", "severe_unmanaged_crisis"],
    "psychosis_like":                          ["no", "transitional_cognitive_disorientation", "loss_of_reality_testing"],
    "mentions_dose":                           ["5g or more", "3.5-5g", "2-3.5g", "1-2g", "0.5-1g", "0.5g or less", "no"],
    "experience_duration_mentioned":           ["1-2hours", "2-4hours", "4-6hours", "6+hours", "no"],
    "solo_or_group":                           ["solo_intentional", "group_intentional", "group_unintentional", "solo_unintentional", "unclear"],
}

# ── SYSTEM PROMPT ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a research assistant classifying Reddit posts from r/psilocybin and similar subreddits.
You receive a batch of up to 3 trip reports in one message.
For EACH report, fill in EVERY SINGLE field listed below — all 25 fields, no exceptions.

OUTPUT FORMAT
- Return a raw JSON array — one object per report, in the same order as the input.
- Every object MUST contain an "id" field (copy it from the input) plus ALL 25 schema fields.
- CRITICAL: Every object must have exactly 25 keys (id + 25 fields). If any field is missing, your answer is wrong.
- No markdown fences, no explanation, no extra keys.
- Do not truncate or abbreviate the JSON. Output the complete array even if it is long.

ANSWERING RULES
- Use ONLY the exact allowed values shown in brackets for each field. Do not invent new values.
- WRONG: "4g" or exact gram amounts for mentions_dose — use the bucket ranges only.
- WRONG: "8 hours" or exact hours for experience_duration_mentioned — use the bucket ranges only.
- Base answers solely on what is stated or clearly implied in the text.
- When information is absent or ambiguous use "unclear".

==========  SECTION A — ORIGINAL FIELDS  ==========

trip_report  [yes | no]
  yes: A trip report is a detailed, first-person written narrative documenting the acute, subjective experiences, sensory alterations, 
  cognitive shifts, and emotional dynamics arising from the ingestion of a specific psychoactive substance, typically structured around 
  a chronological progression (onset, peak, and resolution).
  no: The substance has not actually been consumed yet or it is not in first person someone else took it or it is an objective or abstract 
  discussion of the substance rather than a personal experience or it lacks structured phenomenological depth or a timeline.

clearly_consumed_psilocybin  [yes | no | unclear]
  yes: The writer clearly states that he/she consumed psilocybin mushrooms. They can refer to these as "magic mushrooms" or "shrooms".
  no: The writer does not specify the substance or makes a statement that he consumed LSD/DMT or another substance which is NOT psilocybin.
  unclear: No substance was taken or there is no indication to what the writer took.

first_time_user_of_psilocybin  [yes | no | unclear]
  yes: The writer explicitly states this is their life's very first time experiencing psilocybin mushrooms (e.g., "first time trying shrooms", "my first mushroom trip").
  no: The writer indicates or implies they have taken psilocybin prior to this event (e.g., comparing it to a previous trip, mentioning habitual use, or stepping up a dose from last time).
  unclear: There is no baseline autobiographical history regarding past psilocybin use mentioned in the text.

prior_psilocybin_use  [yes | no | unclear]
  yes: Explicit context confirms the user has consumed psilocybin at least once before the documented event.
  no: Explicit context confirms the user has never consumed psilocybin prior to this event.
  unclear: The narrative begins straight at ingestion or fails to state previous exposure levels.

used_other_substances_during  [yes | no | unclear]
  yes: The narrative explicitly documents co-ingesting ANY secondary active psychoactive compound between 2 hours before ingestion up until the offset of the trip
  (includes cannabis/weed, alcohol, nicotine/vapes, caffeine, MDMA, any other recreational or prescription drug).
  no: The writer explicitly states they took nothing else (e.g., "only mushrooms", "didn't smoke or drink to keep it clean").
  unclear: No secondary substances are mentioned, but the writer does not explicitly deny taking them.

recent_prior_use_under_2_weeks  [yes | no | unclear]
  yes: The text explicitly mentions a prior psychedelic experience occurring within a 14-day window preceding the current trip (indicating potential pharmacological tolerance).
  no: The text explicitly notes a break longer than 2 weeks (e.g., "it had been months since my last trip").
  unclear: No timeframe or date for past trips is provided.

overall_positive_experience  [yes | no | unclear]
  yes: The general tone or retrospective evaluation expresses gratitude, joy, awe, healing, or overall satisfaction with the experience.
  no: The tone is overwhelmingly negative, filled with regret, or indicates net psychological/physical trauma without positive redemption.
  unclear: The experience was neutral, or possessed an intense mix of profound positive insights and terrifying moments such that a single positive label cannot be determined.

overall_negative_experience  [yes | no | unclear]
  yes: The retrospective evaluation is predominantly negative, described as a traumatic disaster, severe regret, or overwhelmingly painful without therapeutic payoff.
  no: The trip was smooth, positive, or manageable without overarching negative valence.
  unclear: The experience contained significant challenging moments alongside positive ones, or the emotional valence is unstated.

would_repeat  [yes | no | unclear]
  yes: The writer explicitly states an intention or desire to use psilocybin again in the future (e.g., "can't wait for next time", "will definitely do this again").
  no: The writer explicitly states they will not take psilocybin again (e.g., "I am done with shrooms", "Never again").
  unclear: No statement regarding future intention to trip is recorded.

never_again_statement  [yes | no]
  yes: The text includes an emphatic, absolute semantic declaration of permanent cessation uttered during or immediately after the trip (e.g., "Never again", "I am throwing the rest away", "I'm done with psychedelics forever").
  no: No absolute statement of permanent cessation is expressed.

mentions_dose  [5g or more | 3.5-5g | 2-3.5g | 1-2g | 0.5-1g | 0.5g or less | no]
  5g or more: Text explicitly notes consuming 5.0g or more of dried mushrooms (or an equivalent heroic dose).
  3.5-5g: Text notes consuming between 3.5g and up to 4.9g (e.g., "an eighth", "4 grams").
  2-3.5g: Text notes consuming between 2.0g and 3.4g (e.g., "half an eighth", "2.5 grams", "3 grams").
  1-2g: Text notes consuming between 1.0g and 1.9g.
  0.5-1g: Text notes consuming between 0.5g and 0.9g (threshold dose).
  0.5g or less: Text notes consuming under 0.5g (often intended as a microdose).
  no: No quantitative weight, count, or clear dosage metric is stated in the text (e.g., "took a few caps", "ate a handful").

experience_duration_mentioned  [1-2hours | 2-4hours | 4-6hours | 6+hours | no]
  1-2hours: Text explicitly states the total trip or active effects lasted between 1 and 2 hours.
  2-4hours: Text explicitly states the duration from onset to baseline was between 2 and 4 hours.
  4-6hours: Text explicitly states the trip lasted between 4 and 6 hours (the standard psilocybin duration).
  6+hours: Text explicitly notes the trip lasted longer than 6 hours.
  no: No temporal markers or total elapsed duration metrics are mentioned.

==========  SECTION B — PHARMACOLOGY & ADMINISTRATION  ==========

stomach_content_status  [fasted_empty_stomach | full_stomach | unclear]
  fasted_empty_stomach: The text explicitly notes a fasting protocol or taking the substance on an empty stomach (e.g., "fasted for 6 hours", "hadn't eaten all day").
  full_stomach: The text notes consuming a substantial meal shortly before or concurrently with ingestion (e.g., "ate a big dinner right before").
  unclear: No mention of food intake, meals, or fasting states.

consumption_method  [raw_dried | fresh_wet | tea_or_liquid | lemon_tek | chocolate_or_edible | unclear]
  raw_dried: Dried fungal bodies (caps/stems) chewed and swallowed raw.
  fresh_wet: Freshly harvested, undried mushrooms consumed.
  tea_or_liquid: Fungal material extracted into a heated aqueous solution and strained/drunk.
  lemon_tek: Fungal material soaked in citrus juice (lemon/lime) prior to ingestion to accelerate absorption.
  chocolate_or_edible: Infused into commercial or homemade confectionery items (chocolates, gummies, food).
  unclear: Ingestion method completely omitted from prose.

estimated_psilocybin_potency_modifier  [standard_cubensis | high_potency_species_or_strain | extract_or_isolated | unclear]
  standard_cubensis: Mentions standard wild or cultivated strains (e.g., Golden Teachers, B+, standard cubensis).
  high_potency_species_or_strain: Mentions wood-loving species (P. azurescens, P. cyanescens) or highly potent mutations (e.g., Penis Envy, Albino Penis Envy, Enigma).
  extract_or_isolated: Chemically isolated psilocybin/psilocin, synthetic tryptamine tinctures, or liquid extracts.
  unclear: The fungal form is generically listed as just "mushrooms" or "shrooms" without strain/potency context.

redosing_behavior  [single_initial_dose | booster_dose_intentional | booster_dose_panic_or_impulsive | unclear]
  single_initial_dose: Total intended quantity is consumed entirely in a single acute administration event.
  booster_dose_intentional: A secondary dose is systematically pre-planned and taken later in the trip to extend duration or depth.
  booster_dose_panic_or_impulsive: A secondary dose is taken impulsively because the initial dose was perceived as "not working" fast enough, often leading to accidental over-intoxication.
  unclear: The timeline of intake is structurally vague or unmentioned.

==========  SECTION C — SET, SETTING & SOCIAL CONTEXT  ==========

set  [prepared_intentional | vulnerable_anxious | impulsive_spontaneous | no_or_unsure]
  prepared_intentional: Writer notes positive psychological preparation, active therapeutic intentions, meditation, or a calm, stable baseline mindset before ingestion.
  vulnerable_anxious: Writer notes underlying emotional instability, active depression, grief, high anxiety about the trip, severe stress, or a volatile pre-trip mindset.
  impulsive_spontaneous: Writer notes taking the substance without prior planning or mental centering (e.g., "took them on a whim at midnight").
  no_or_unsure: Pre-trip baseline mental state is completely unmentioned.

setting  [controlled_safe | uncontrolled_high_stimulus | interrupted_compromised | no_or_unsure]
  controlled_safe: Predictable, low-stimulus, familiar environment (e.g., at home, inside a calm room, or in a peaceful nature setting with safety protocols).
  uncontrolled_high_stimulus: High-risk, unpredictable, high-stimulus, or socially complex environment (e.g., music festivals, public streets, bars, crowded parties).
  interrupted_compromised: The setting began safe but was explicitly violated midway by an unexpected environmental threat or severe stressor (e.g., police arrival, parents coming home early, physical altercation).
  no_or_unsure: Text contains insufficient description of physical surroundings.

solo_or_group  [solo_intentional | group_intentional | group_unintentional | solo_unintentional | unclear]
  You have to evaluate the status at the time of the drug peaking.
  solo_intentional: Physical isolation by design (e.g., intentional solitary journey inside a room or nature).
  solo_unintentional: The writer intended to trip with a group, partner, or friends but was unexpectedly left alone or somehow ended up alone.
  group_intentional: Jointly consuming the substance with a group, partner, or friends in a shared, agreed-upon activity.
  group_unintentional: The writer intended to trip alone or quietly but was unexpectedly forced into complex social spaces or surrounded by a crowd.
  unclear: Text fails to establish the presence or absence of other human actors.

sober_tripsitter_present  [yes_professional_or_guide | yes_sober_friend_trusted | yes_sober_friend | no_all_participants_tripping | no_physically_alone | unclear]
  yes_professional_or_guide: Presence of a trained clinical guide, therapist, or shaman specifically tasked with monitoring safety.
  yes_sober_friend_trusted: Presence of a sober, trusted companion or friend holding space and monitoring safety where strong trust is noted.
  yes_sober_friend: Presence of a sober companion or friend but the tripper does not know the person that well or does not specify a strong connection enough to feel safe.
  no_all_participants_tripping: Co-present individuals also consumed psychoactive substances; no sober anchor exists.
  no_physically_alone: Completely isolated without physical access to any immediate human support.
  unclear: Presence of sober oversight or companions is unstated.

==========  SECTION D — CLINICAL & SUBJECTIVE PHENOMENA  ==========

difficult_challenging_experience  [none | mild_transitional_distress | severe_unmanaged_crisis]
  none: Smooth, comfortable, or entirely euphoric trajectory with no reported points of acute emotional or physical resistance.
  mild_transitional_distress: The writer encounters specific, acute moments of difficulty (such as brief somatic nausea, waves of acute anxiety, initial panic,
  or temporary fear of dying), but successfully surrenders, navigates, or resolves the struggle (e.g., "it got me a little bit freaked out...
  then I thought to let go and surrender... and then it all became ok").
  severe_unmanaged_crisis: Profound, sustained psychological or physical distress that entirely overwhelms the user's coping mechanics,
  resulting in a prolonged "bad trip" marked by sustained panic, paranoia, or screaming, without a clear narrative resolution during the experience.

psychosis_like  [no | transitional_cognitive_disorientation | loss_of_reality_testing]
  no: Reality testing remains completely stable; the user experiences standard alterations (like visual geometric patterns) without losing cognitive grounding.
  transitional_cognitive_disorientation: The writer experiences overwhelming cognitive anomalies, intense thought loops, or external entities that initially frighten them,
  but they successfully maintain meta-cognitive insight—retaining the conscious awareness that they are undergoing a drug-induced state (e.g., "I knew this was my body letting go of the ego").
  loss_of_reality_testing: Prolonged, unmanaged loss of structural insight. The user genuinely believes their transient delusions are absolute objective reality with no secondary
  awareness that it is a chemical trip (e.g., absolute conviction that they have permanently broken their mind, are physically trapped in an actual infinite loop, or are being hunted).

ego_dissolution_indicators  [complete_loss_of_self | partial_blurring_of_boundaries | no_ego_dissolution | unclear]
  complete_loss_of_self: Total, absolute dissolution of personal identity and ego-boundaries into an undifferentiated state of pure awareness or cosmic unity (complete ego death).
  partial_blurring_of_boundaries: Boundaries between the self and the external environment soften (e.g., feelings of deep interconnectedness with nature or humanity, losing track of where the body ends).
  no_ego_dissolution: The sense of a distinct personal identity, narrative self, and ego-boundaries is preserved throughout.
  unclear: Text lacks descriptive depth regarding self-referential awareness or ego-boundaries.

somatic_distress_type  [none | gastrointestinal_nausea_vomiting | cardiovascular_racing_heart | neurological_tremors_seizures | unclear_body_discomfort]
  none: No negative physiological reactions mentioned.
  gastrointestinal_nausea_vomiting: Dominant physical symptom is acute stomach distress, severe nausea, or vomiting.
  cardiovascular_racing_heart: Dominant symptom is heart palpitations, chest tightness, elevated blood pressure, or tachycardia.
  neurological_tremors_seizures: Critical physical anomalies such as severe muscle spasms, fainting, loss of motor control, or seizure-like activity.
  unclear_body_discomfort: General unclassifiable somatic malaise (e.g., "my body just felt wrong", "heavy physical load").

reporting_timeline_proximity  [real_time_live_blogging | acute_immediate_next_day | retrospective_weeks_or_months | long_term_years_later | unclear]
  real_time_live_blogging: Written actively during the acute phase of intoxication (fragmented prose, present-tense sensory reporting, timestamps).
  acute_immediate_next_day: Written within 24–72 hours post-experience (high granular detail, fresh memory retrieval).
  retrospective_weeks_or_months: Written weeks or months later (heavily reflective, narrative-driven).
  long_term_years_later: Written years after the event (highly integrated or summarizing past events).
  unclear: The text provides no indication of when the writing took place relative to the actual trip.
"""

# ── HELPERS ───────────────────────────────────────────────────────────────────
def build_user_message(posts: list[dict]) -> str:
    parts = []
    for i, post in enumerate(posts, 1):
        text = (post.get("title", "") + "\n\n" + post.get("selftext", "")).strip()
        words = text.split()
        if len(words) > 700:
            text = " ".join(words[:700]) + " [truncated]"
        parts.append(f"=== Report {i}  id={post.get('id', '?')} ===\n{text}")
    return "\n\n".join(parts) + f"\n\nReturn JSON array of {len(posts)} objects."

def validate(r: dict) -> list[str]:
    errs = []
    for field, allowed in SCHEMA.items():
        if field not in r:
            errs.append(f"missing:{field}")
        elif r[field] not in allowed:
            errs.append(f"bad:{field}={r[field]!r}")
    return errs

def parse_json_array(raw: str) -> list[dict]:
    raw = re.sub(r"^```[a-z]*\n?", "", raw.strip())
    raw = re.sub(r"\n?```$", "", raw).strip()
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, list) else [parsed]

# ── API CALL ──────────────────────────────────────────────────────────────────
async def call_api(session: aiohttp.ClientSession, api_key: str, model: str, posts: list[dict]) -> list[dict]:
    payload = {
        "model": model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_message(posts)},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_RETRIES):
        try:
            async with session.post(API_URL, json=payload, headers=headers,
                                    timeout=aiohttp.ClientTimeout(total=120)) as resp:
                if resp.status in (429, 503):
                    wait = 2 ** attempt + 1
                    print(f"  [{resp.status}] backoff {wait}s (attempt {attempt+1})", flush=True)
                    await asyncio.sleep(wait)
                    continue
                resp.raise_for_status()
                data = await resp.json()
                raw = data["choices"][0]["message"]["content"]
                return parse_json_array(raw)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            wait = 2 ** attempt + 1
            print(f"  [network error] attempt {attempt+1}/{MAX_RETRIES} — retry in {wait}s", flush=True)
            await asyncio.sleep(wait)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON parse error: {e}")

    raise RuntimeError(f"Failed after {MAX_RETRIES} retries — check connection.")

# ── WORKER ────────────────────────────────────────────────────────────────────
async def worker(queue: asyncio.Queue, session: aiohttp.ClientSession,
                 api_key: str, model: str, out_path: Path, err_path: Path,
                 write_lock: asyncio.Lock, counter: dict, total: int):
    while True:
        batch = await queue.get()
        if batch is None:
            queue.task_done()
            break

        try:
            results = await call_api(session, api_key, model, batch)
        except Exception as e:
            if len(batch) > 1:
                results = []
                for single_post in batch:
                    try:
                        single_result = await call_api(session, api_key, model, [single_post])
                        results.append(single_result[0])
                    except Exception as e2:
                        results.append({"_single_error": str(e2),
                                        "id": single_post.get("id"),
                                        "title": single_post.get("title")})
            else:
                results = [{"_single_error": str(e),
                            "id": batch[0].get("id"),
                            "title": batch[0].get("title")}]

        async with write_lock:
            with out_path.open("a", encoding="utf-8") as fout, \
                 err_path.open("a", encoding="utf-8") as ferr:

                for i, post in enumerate(batch):
                    pid   = post.get("id", "?")
                    title = post.get("title", "")

                    if i >= len(results):
                        ferr.write(json.dumps({
                            "id": pid, "title": title, "error": "response_too_short"
                        }, ensure_ascii=False) + "\n")
                        counter["err"] += 1
                    else:
                        r = results[i]
                        if "_single_error" in r:
                            ferr.write(json.dumps({
                                "id": pid, "title": title, "error": r["_single_error"]
                            }, ensure_ascii=False) + "\n")
                            counter["err"] += 1
                        else:
                            r["id"]         = pid
                            r["title"]      = title
                            r["word_count"] = post.get("word_count", 0)
                            r["trip_score"] = post.get("trip_score", 0)
                            errs = validate(r)
                            if errs:
                                r["_warnings"] = errs
                                counter["warn"] += 1
                            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                            counter["ok"] += 1

                    counter["done"] += 1

        _print_progress(counter, total)
        queue.task_done()

def _print_progress(counter: dict, total: int):
    done = counter["done"]
    elapsed = time.time() - counter["t0"]
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    print(
        f"\r  {done:>5}/{total}  "
        f"✅{counter['ok']} ⚠️{counter['warn']} ❌{counter['err']}  "
        f"{rate:.1f} post/s  "
        f"ETA {int(eta//60)}m{int(eta%60):02d}s   ",
        end="", flush=True
    )

# ── MAIN ──────────────────────────────────────────────────────────────────────
async def run(input_path: str, output_path: str, errors_path: str,
              api_key: str, model: str, limit: int, workers: int):

    lines = Path(input_path).read_text(encoding="utf-8").splitlines()
    all_posts = [json.loads(l) for l in lines if l.strip()]
    if limit:
        all_posts = all_posts[:limit]
    total = len(all_posts)
    print(f"Loaded: {total:,} posts ({input_path}) | Model: {model}")

    out_path = Path(output_path)
    err_path = Path(errors_path)
    done_ids: set[str] = set()
    reprocess_ids: set[str] = set()

    if out_path.exists():
        good_lines = []
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            try:
                r = json.loads(line)
                rid = str(r["id"])
                warnings = r.get("_warnings", [])
                if any(w.startswith("missing:") for w in warnings):
                    reprocess_ids.add(rid)
                else:
                    done_ids.add(rid)
                    good_lines.append(line)
            except Exception:
                good_lines.append(line)
        if reprocess_ids:
            out_path.write_text("\n".join(good_lines) + "\n", encoding="utf-8")
            print(f"Resume: {len(done_ids):,} complete, {len(reprocess_ids):,} re-processing due to missing fields")
        else:
            print(f"Resume: {len(done_ids):,} already complete, skipping")

    todo = [p for p in all_posts if str(p.get("id", "")) not in done_ids]
    if not todo:
        print("All completed!")
        return

    batches = [todo[i:i+BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    remaining = len(todo)
    print(f"To process: {remaining:,} posts → {len(batches):,} batches | workers={workers}\n")

    queue: asyncio.Queue = asyncio.Queue()
    for b in batches:
        await queue.put(b)
    for _ in range(workers):
        await queue.put(None)

    write_lock = asyncio.Lock()
    counter = {"ok": 0, "warn": 0, "err": 0, "done": 0, "t0": time.time()}

    async with aiohttp.ClientSession() as session:
        tasks = [
            asyncio.create_task(
                worker(queue, session, api_key, model, out_path, err_path,
                       write_lock, counter, remaining)
            )
            for _ in range(workers)
        ]
        await queue.join()
        for t in tasks:
            t.cancel()

    elapsed = time.time() - counter["t0"]
    print(f"\n\n✅ DONE!  {elapsed:.0f}s  ({remaining/elapsed:.1f} post/s)")
    print(f"   OK: {counter['ok']:,} | Warnings: {counter['warn']:,} | Errors: {counter['err']:,}")

# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trip Report Classifier — DeepInfra Multi-Model")
    parser.add_argument("--input",   required=True,             help="Input .jsonl file")
    parser.add_argument("--output",  default="results.jsonl",   help="Output .jsonl file")
    parser.add_argument("--errors",  default="errors.jsonl",    help="Errors .jsonl file")
    parser.add_argument("--api-key", required=True,             help="DeepInfra API Key")
    parser.add_argument("--model",   default=DEFAULT_MODEL,     help="Model ID on DeepInfra")
    parser.add_argument("--limit",   type=int, default=10000,   help="Limit number of rows processed")
    parser.add_argument("--workers", type=int, default=20,      help="Concurrent workers")
    args = parser.parse_args()

    asyncio.run(run(
        args.input, args.output, args.errors,
        args.api_key, args.model, args.limit, args.workers
    ))