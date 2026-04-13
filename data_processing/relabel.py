"""
Relabel reasoning steps (single label per segment) by feeding the WHOLE SAMPLE at once.
For each sample:
  - Send the entire `thinking_seg` list to GPT-5 and DeepSeek-Reasoner (OpenAI-compatible).
  - Each provider returns a JSON list of labels (length == len(thinking_seg)).
  - Do per-segment voting (two votes; tie -> GPT-5).
  - Save single-label results back into the sample (same output schema as before).

Parallelization:
  - Split input into K contiguous shards, where K == number of key PAIRS.
  - Launch up to K workers in parallel (one per pair).
  - Each worker processes its shard with its own (GPT-5 key_i, DeepSeek key_i).

Resume & Cache:
  - Shard checkpoints: work_pairs_batch/shard_{i}.json (append-only, safe to resume).
  - Shared SQLite cache (WAL) to avoid re-calling identical prompts.

Usage
-----
pip install -U openai

export OPENAI_BASE_URL=https://api.openai.com/v1        # optional
export DEEPSEEK_BASE_URL=https://api.deepseek.com/v1    # optional

python relabel.py \
  --in_json in.json \
  --out_json out.json \
  --gpt5-keyfile gpt_keys.txt \
  --deepseek-keyfile deepseek_keys.txt \
  --gpt5-model gpt-5 \
  --deepseek-model deepseek-reasoner \
  --workdir work_pairs_batch \
  --cache cache.sqlite \
  --temperature 0.0 \
  --max-retries 3 \
  --rps-gpt5 1.5 \
  --rps-deepseek 1.5 \
  --max-workers 0

Input/Output JSON root can be: array, single object, or {"data":[...]}.
"""

import argparse, os, sys, json, time, re, sqlite3, hashlib
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("Warning: tqdm not installed. Progress bars disabled. Install with: pip install tqdm")

ALLOWED_LABELS = [
    "framing", "retrieval", "categorization",
    "decomposition", "comparison", "analogy",
    "case_analysis", "chaining", "causal_reasoning",
    "synthesis", "explanation", "evaluation",
    "self_verification", "backtracking", "summarization"
]

LABEL_GUIDE = {
    "framing": "Define goal/scope/assumptions/problem statement; set what to answer.",
    "decomposition": "Break the task into sub-steps or plan next actions.",
    "retrieval": "Recall/check facts or look up/verify information.",
    "categorization": "Assign an item to a category without cross-item weighing.",
    "comparison": "Compare alternatives and weigh pros/cons.",
    "analogy": "Use analogy/metaphor/example from a different domain.",
    "case_analysis": "Analyze a concrete case/example instance tied to the query.",
    "causal_reasoning": "Reason about cause-effect or if-then mechanisms.",
    "evaluation": "Judge quality/correctness using criteria/thresholds.",
    "self_verification": "Check own prior statements for consistency/corrections.",
    "synthesis": "Integrate pieces into a provisional internal answer.",
    "explanation": "Explain outwardly to the user; didactic phrasing.",
    "summarization": "Condense prior content without new reasoning.",
    "chaining": "Explicitly link steps to progress the chain.",
    "backtracking": "Admit error/uncertainty and revert/try different path."
}

SYSTEM_MESSAGE = """You are a careful labeler. You will receive ONE whole sample with a list of *internal* segments.
Your job: assign EXACTLY ONE label from a fixed set to EACH segment.

Do NOT reveal chain-of-thought. Return only labels with minimal cues: label, confidence, brief justification (<=2 lines).

Allowed labels and concise definitions:
- framing: {framing}
- decomposition: {decomposition}
- retrieval: {retrieval}
- categorization: {categorization}
- comparison: {comparison}
- analogy: {analogy}
- case_analysis: {case_analysis}
- causal_reasoning: {causal_reasoning}
- evaluation: {evaluation}
- self_verification: {self_verification}
- synthesis: {synthesis}
- explanation: {explanation}
- summarization: {summarization}
- chaining: {chaining}
- backtracking: {backtracking}

Tie-break guidance (for you to be consistent):
1) search/verify/check => retrieval
2) revising own statement => self_verification; reverting course => backtracking
3) setting goal/scope vs splitting steps => framing > decomposition
4) outward answer => explanation; internal draft => synthesis; condense => summarization
5) comparison vs categorization => comparison if weighing across entities
6) analogy vs causal => choose causal if explicit mechanism ('because', 'if...then').

Return STRICT JSON of this shape:
{{"labels":[{{"index":0,"label":"<one_of_allowed>","confidence":<0..1>,"justification":"<=2 lines"}}, ...]}}
""".format(**LABEL_GUIDE)

USER_PROMPT_SAMPLE = """Label ALL segments in this sample.

Segments (N={n}):
{seg_block}

Return STRICT JSON with a top-level key "labels" (length=N).
Each entry must include: index, label, confidence, justification (<=2 lines).
Allowed labels: {labels}.
"""

# ---------------- Cache (SQLite with WAL) ----------------
class Cache:
    def __init__(self, path:str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._init_db()
    def _connect(self):
        con = sqlite3.connect(self.path, timeout=30.0, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
        except Exception:
            pass
        return con
    def _init_db(self):
        con = self._connect()
        con.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            key TEXT PRIMARY KEY,
            provider TEXT,
            model TEXT,
            system_hash TEXT,
            prompt_hash TEXT,
            response_json TEXT,
            ts REAL
        )""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_provider ON cache(provider)")
        con.close()
    @staticmethod
    def _sha(x:str) -> str:
        return hashlib.sha256(x.encode("utf-8")).hexdigest()
    def get(self, provider:str, model:str, system_msg:str, prompt:str) -> Optional[Dict[str,Any]]:
        k = self._sha("|".join([provider, model, system_msg, prompt]))
        for _ in range(5):
            try:
                con = self._connect()
                cur = con.execute("SELECT response_json FROM cache WHERE key=?", (k,))
                row = cur.fetchone()
                con.close()
                if row:
                    try:
                        return json.loads(row[0])
                    except Exception:
                        return None
                return None
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    time.sleep(0.2)
                    continue
                return None
        return None
    def set(self, provider:str, model:str, system_msg:str, prompt:str, resp:Dict[str,Any]):
        k = self._sha("|".join([provider, model, system_msg, prompt]))
        for _ in range(5):
            try:
                con = self._connect()
                con.execute("REPLACE INTO cache(key,provider,model,system_hash,prompt_hash,response_json,ts) VALUES (?,?,?,?,?,?,?)",
                            (k, provider, model, self._sha(system_msg), self._sha(prompt), json.dumps(resp, ensure_ascii=False), time.time()))
                con.close()
                return
            except sqlite3.OperationalError as e:
                if "locked" in str(e).lower():
                    time.sleep(0.25)
                    continue
                return

# ---------------- OpenAI-compatible calls ----------------
def safe_parse_batch_json(txt:str, expected_len:int) -> Optional[List[Optional[Dict[str,Any]]]]:
    """Parse provider's batch JSON into list of dicts (label/conf/just) aligned to expected_len."""
    if not txt: return None
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m: return None
    try:
        obj = json.loads(m.group(0))
        arr = obj.get("labels")
        if not isinstance(arr, list):
            return None
        out = []
        for it in arr:
            if not isinstance(it, dict):
                out.append(None); continue
            lab = it.get("label")
            if lab not in ALLOWED_LABELS:
                out.append(None); continue
            conf = it.get("confidence", None)
            if isinstance(conf, (int,float)):
                conf = max(0.0, min(1.0, float(conf)))
            else:
                conf = None
            just = it.get("justification","")
            just = (str(just).strip().replace("\n"," "))[:500]
            out.append({"label": lab, "confidence": conf, "justification": just})
        # align length
        if len(out) < expected_len:
            out.extend([None]*(expected_len-len(out)))
        elif len(out) > expected_len:
            out = out[:expected_len]
        return out
    except Exception:
        return None

def call_openai_compatible(base_url:str, api_key:str, model:str, system_msg:str, user_prompt:str,
                           temperature:float=0.0) -> Optional[str]:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("Please `pip install -U openai`") from e
    try:
        client = OpenAI(api_key=api_key, base_url=base_url if base_url else None)
        rsp = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":system_msg},
                      {"role":"user","content":user_prompt}],
            temperature=temperature,
            response_format={"type":"json_object"}
        )
        return rsp.choices[0].message.content
    except Exception:
        return None

def call_gpt5_with_key(user_prompt:str, model:str, api_key:str, temperature:float=0.0) -> Optional[str]:
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return call_openai_compatible(base, api_key, model, SYSTEM_MESSAGE, user_prompt, temperature)

def call_deepseek_with_key(user_prompt:str, model:str, api_key:str, temperature:float=0.0) -> Optional[str]:
    base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    return call_openai_compatible(base, api_key, model, SYSTEM_MESSAGE, user_prompt, temperature)

# ---------------- JSON I/O helpers ----------------
def load_json_any(path:str) -> Tuple[List[Dict[str,Any]], str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    shape = "list" if isinstance(data, list) else ("data" if (isinstance(data, dict) and "data" in data and isinstance(data["data"], list)) else "single")
    if shape=="list":
        samples = data
    elif shape=="data":
        samples = data["data"]
    else:
        samples = [data]
    return samples, shape, data

def dump_json_like(template_obj:Any, shape:str, records:List[Dict[str,Any]], out_path:str):
    if shape=="list":
        out_obj = records
    elif shape=="data":
        out_obj = dict(template_obj); out_obj["data"] = records
    else:
        out_obj = records[0] if records else template_obj
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

# ---------------- Splitter ----------------
def contiguous_slices(n:int, k:int) -> List[Tuple[int,int]]:
    if k<=0: return [(0,n)]
    base = n // k
    extra = n % k
    slices=[]; start=0
    for i in range(k):
        size = base + (1 if i < extra else 0)
        end = start + size
        slices.append((start,end))
        start=end
    return slices

# ---------------- Voting ----------------
def vote_two(gpt:Optional[Dict[str,Any]], deep:Optional[Dict[str,Any]]) -> Dict[str,Any]:
    if gpt and deep:
        if gpt["label"] == deep["label"]:
            lab = gpt["label"]
            confs = [c for c in [gpt.get("confidence"), deep.get("confidence")] if isinstance(c,(int,float))]
            conf = float(sum(confs)/len(confs)) if confs else None
            just = f"[gpt5]: {gpt.get('justification','')} [deepseek]: {deep.get('justification','')}"
            return {"label":lab, "confidence":conf, "justification":just[:800], "votes":[{"provider":"gpt5",**gpt},{"provider":"deepseek",**deep}]}
        else:
            lab = gpt["label"]  # tie -> GPT
            conf = gpt.get("confidence")
            just = f"[gpt5]: {gpt.get('justification','')} [deepseek]: {deep.get('justification','')}"
            return {"label":lab, "confidence":conf, "justification":just[:800], "votes":[{"provider":"gpt5",**gpt},{"provider":"deepseek",**deep}]}
    elif gpt:
        return {"label":gpt["label"], "confidence":gpt.get("confidence"), "justification":"[gpt5]: "+gpt.get("justification",""), "votes":[{"provider":"gpt5",**gpt}]}
    elif deep:
        return {"label":deep["label"], "confidence":deep.get("confidence"), "justification":"[deepseek]: "+deep.get("justification",""), "votes":[{"provider":"deepseek",**deep}]}
    else:
        return {"label":"framing","confidence":0.0,"justification":"fallback","votes":[]}

# ---------------- Worker ----------------
def worker_run_batch(params:Dict[str,Any]) -> str:
    shard_id = params["shard_id"]
    start, end = params["idx_range"]
    samples = params["samples"]
    gpt_key = params["gpt_key"]
    deep_key = params["deep_key"]
    gpt_model = params["gpt_model"]
    deep_model = params["deep_model"]
    cache_path = params["cache_path"]
    workdir = params["workdir"]
    temperature = params["temperature"]
    max_retries = params["max_retries"]
    rps_gpt = params["rps_gpt"]
    rps_deep = params["rps_deep"]

    os.makedirs(workdir, exist_ok=True)
    shard_path = os.path.join(workdir, f"shard_{shard_id}.json")
    cache = Cache(cache_path)

    # Resume
    done_map = {}
    if os.path.exists(shard_path):
        try:
            with open(shard_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for obj in saved:
                if "_orig_index" in obj:
                    done_map[obj["_orig_index"]] = obj
        except Exception:
            pass
    results = list(done_map.values())

    min_int = {"gpt5": 1.0/max(0.01, rps_gpt), "deepseek": 1.0/max(0.01, rps_deep)}
    last_ts = {"gpt5": 0.0, "deepseek": 0.0}

    # Create progress bar for this shard
    total_samples = end - start
    processed_samples = len(done_map)
    
    if TQDM_AVAILABLE:
        pbar = tqdm(
            total=total_samples,
            initial=processed_samples,
            desc=f"Shard {shard_id}",
            position=shard_id,
            leave=True,
            unit="samples"
        )

    for orig_idx in range(start, end):
        if orig_idx in done_map:
            if TQDM_AVAILABLE:
                pbar.update(0)  # Keep position but don't increment
            continue
        sample = samples[orig_idx]
        segs = sample.get("thinking_seg") or []
        steps = sample.get("thinking_step") or []
        L = min(len(segs), len(steps)) if steps else len(segs)
        if L <= 0:
            # no segments; write-through
            new_sample = dict(sample); new_sample["_orig_index"]=orig_idx
            results.append(new_sample)
            with open(shard_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            continue

        # Build batch prompt for the whole sample
        block = []
        for i, seg in enumerate(segs[:L]):
            block.append(f"[{i}] {seg}")
        seg_block = "\n".join(block)
        prompt = USER_PROMPT_SAMPLE.format(n=L, seg_block=seg_block, labels=", ".join(ALLOWED_LABELS))

        # GPT batch call
        gpt_parsed = cache.get("gpt5", gpt_model, SYSTEM_MESSAGE, prompt)
        if not gpt_parsed:
            wait = min_int["gpt5"] - (time.time()-last_ts["gpt5"])
            if wait>0: time.sleep(wait)
            raw=None
            for attempt in range(max_retries):
                try:
                    raw = call_gpt5_with_key(prompt, gpt_model, gpt_key, temperature)
                    if raw: break
                except Exception:
                    pass
                time.sleep(0.7*(attempt+1))
            last_ts["gpt5"]=time.time()
            if raw:
                gpt_parsed = safe_parse_batch_json(raw, L)
                if gpt_parsed:
                    cache.set("gpt5", gpt_model, SYSTEM_MESSAGE, prompt, gpt_parsed)

        # DeepSeek batch call
        deep_parsed = cache.get("deepseek", deep_model, SYSTEM_MESSAGE, prompt)
        if not deep_parsed:
            wait = min_int["deepseek"] - (time.time()-last_ts["deepseek"])
            if wait>0: time.sleep(wait)
            raw=None
            for attempt in range(max_retries):
                try:
                    raw = call_deepseek_with_key(prompt, deep_model, deep_key, temperature)
                    if raw: break
                except Exception:
                    pass
                time.sleep(0.7*(attempt+1))
            last_ts["deepseek"]=time.time()
            if raw:
                deep_parsed = safe_parse_batch_json(raw, L)
                if deep_parsed:
                    cache.set("deepseek", deep_model, SYSTEM_MESSAGE, prompt, deep_parsed)

        # Combine per-segment
        new_steps=[]; rationales=[]; confidences=[]; vote_records=[]
        for i in range(L):
            gpt_it = gpt_parsed[i] if (gpt_parsed and i < len(gpt_parsed)) else None
            deep_it = deep_parsed[i] if (deep_parsed and i < len(deep_parsed)) else None
            final = vote_two(gpt_it, deep_it)
            new_steps.append([final["label"]])
            rationales.append(final.get("justification",""))
            confidences.append(final.get("confidence"))
            vote_records.append(final.get("votes", []))

        new_sample = dict(sample)
        new_sample["thinking_step"] = new_steps
        new_sample["thinking_step_rationale"] = rationales
        new_sample["thinking_step_confidence"] = confidences
        new_sample["judge_votes"] = vote_records
        new_sample["_orig_index"] = orig_idx
        results.append(new_sample)

        # Update progress bar
        if TQDM_AVAILABLE:
            pbar.update(1)
            pbar.set_postfix({"sample": orig_idx, "segments": L})

        # checkpoint
        with open(shard_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    # Close progress bar
    if TQDM_AVAILABLE:
        pbar.close()

    return shard_path

# ---------------- Merge ----------------
def merge_pairs(template_obj:Any, shape:str, total_n:int, workdir:str, n_shards:int, out_path:str):
    collected={}
    for s in range(n_shards):
        p=os.path.join(workdir, f"shard_{s}.json")
        if not os.path.exists(p): continue
        try:
            with open(p,"r",encoding="utf-8") as f:
                arr=json.load(f)
            for obj in arr:
                idx = obj.get("_orig_index")
                if idx is not None:
                    collected[idx]=obj
        except Exception:
            continue
    ordered=[]
    for i in range(total_n):
        if i in collected:
            ordered.append(collected[i])
        else:
            if shape=="list":
                base = template_obj[i]
            elif shape=="data":
                base = template_obj["data"][i]
            else:
                base = template_obj
            base2 = dict(base); base2["_orig_index"]=i
            ordered.append(base2)
    dump_json_like(template_obj, shape, ordered, out_path)

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_json", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--gpt5-keyfile", default=None)
    ap.add_argument("--deepseek-keyfile", default=None)
    ap.add_argument("--gpt5-key", default=None)
    ap.add_argument("--deepseek-key", default=None)
    ap.add_argument("--gpt5-model", default=os.getenv("GPT5_MODEL","gpt-5"))
    ap.add_argument("--deepseek-model", default=os.getenv("DEEPSEEK_MODEL","deepseek-reasoner"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--workdir", default="work_pairs_batch")
    ap.add_argument("--cache", default="cache.sqlite")
    ap.add_argument("--rps-gpt5", type=float, default=1.5)
    ap.add_argument("--rps-deepseek", type=float, default=1.5)
    ap.add_argument("--max-workers", type=int, default=0, help="0 = use number of key pairs")
    args = ap.parse_args()

    # Load keys
    def read_keys(path):
        arr=[]
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                ln=ln.strip()
                if ln:
                    arr.append(ln)
        return arr

    gpt_keys=[]; deep_keys=[]
    if args.gpt5_keyfile:
        gpt_keys = read_keys(args.gpt5_keyfile)
    if args.deepseek_keyfile:
        deep_keys = read_keys(args.deepseek_keyfile)
    if args.gpt5_key and not gpt_keys:
        gpt_keys=[args.gpt5_key]
    if args.deepseek_key and not deep_keys:
        deep_keys=[args.deepseek_key]

    if not gpt_keys or not deep_keys:
        print("Provide GPT5 and DeepSeek keys via --gpt5-keyfile/--gpt5-key and --deepseek-keyfile/--deepseek-key.", file=sys.stderr)
        sys.exit(1)
    if len(gpt_keys) != len(deep_keys):
        print(f"Key count mismatch: GPT5={len(gpt_keys)} DeepSeek={len(deep_keys)}. They must be equal.", file=sys.stderr)
        sys.exit(1)

    samples, shape, template = load_json_any(args.in_json)
    total = len(samples)
    K = len(gpt_keys)
    slices = contiguous_slices(total, K)
    os.makedirs(args.workdir, exist_ok=True)

    tasks=[]
    for s in range(K):
        start,end = slices[s]
        tasks.append(dict(
            shard_id=s,
            idx_range=(start,end),
            samples=samples,
            gpt_key=gpt_keys[s],
            deep_key=deep_keys[s],
            gpt_model=args.gpt5_model,
            deep_model=args.deepseek_model,
            cache_path=args.cache,
            workdir=args.workdir,
            temperature=args.temperature,
            max_retries=args.max_retries,
            rps_gpt=args.rps_gpt5,
            rps_deep=args.rps_deepseek,
        ))

    max_workers = args.max_workers if args.max_workers>0 else K
    print(f"Launching {max_workers} workers for {K} key pairs...")
    
    # Create overall progress bar for completed shards
    if TQDM_AVAILABLE:
        overall_pbar = tqdm(
            total=K,
            desc="Overall Progress",
            position=K+1,  # Position below all shard progress bars
            leave=True,
            unit="shards"
        )
    
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut2sid = {ex.submit(worker_run_batch, t): t["shard_id"] for t in tasks}
        for fut in as_completed(fut2sid):
            sid = fut2sid[fut]
            try:
                p = fut.result()
                print(f"[shard {sid}] done -> {p}")
                if TQDM_AVAILABLE:
                    overall_pbar.update(1)
                    overall_pbar.set_postfix({"completed_shard": sid})
            except Exception as e:
                print(f"[shard {sid}] ERROR: {e}", file=sys.stderr)
                if TQDM_AVAILABLE:
                    overall_pbar.update(1)
                    overall_pbar.set_postfix({"failed_shard": sid})
    
    # Close overall progress bar
    if TQDM_AVAILABLE:
        overall_pbar.close()

    merge_pairs(template, shape, total, args.workdir, K, args.out_json)
    print(f"Done. Output -> {args.out_json}")

if __name__ == "__main__":
    main()