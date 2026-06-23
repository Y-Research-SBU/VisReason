#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Score data using a third-party Chat Completions API.
Two usage modes:
1) Single file: --input file.json[l] --output report.txt
2) Directory batch: --input-dir DIR [--recursive] --output-dir OUT_DIR
   -> Generate a separate report OUT_DIR/<name>.report.txt for every .json/.jsonl file in the directory

Parse modes:
- strict  : Only accept "score: <num>"; skip if it cannot be parsed
- lenient : If "score: <num>" is not matched, try to extract a number in [0,1]; skip if that also fails

Additional skip rule:
- If the whitespace-stripped length of predicted_answer is >= 3x that of answer, skip the sample (excluded from statistics)
"""

import argparse
import json
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Tuple, Optional

import numpy as np
import requests
from tqdm import tqdm

# ========= Global session and concurrency control =========
_SESSION = None
_SESSION_LOCK = threading.Lock()
_API_SEMA = None  # Initialized in main() based on --concurrency

def get_session():
    """Reuse a global requests.Session in a thread-safe way and configure the connection pool."""
    global _SESSION
    if _SESSION is None:
        with _SESSION_LOCK:
            if _SESSION is None:
                s = requests.Session()
                adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=128, max_retries=0)
                s.mount("http://", adapter)
                s.mount("https://", adapter)
                _SESSION = s
    return _SESSION

# ====== Safe chat (with retries + exponential backoff + session reuse) ======
def safe_chat(api_key, model, messages, max_tokens=32, temperature=0, timeout=60, max_retries=6):
    """
    Bounded concurrency + exponential-backoff retries:
    - Catch 429/5xx/timeout/connection errors -> retry
    - Exponential backoff 0.5, 1, 2, 4, 8, 16s (with jitter)
    - Reuse the global Session
    """
    sess = get_session()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}

    last_err = None
    for attempt in range(max_retries):
        with _API_SEMA:
            try:
                r = sess.post(
                    os.environ.get("THIRD_PARTY_API_BASE", "https://api.openai.com/v1/chat/completions"),
                    headers=headers, json=payload, timeout=timeout
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
                last_err = e
                if attempt == max_retries - 1:
                    raise
                backoff = (0.5 * (2 ** attempt)) * (0.75 + 0.5 * np.random.rand())
                time.sleep(backoff)
    raise RuntimeError(f"safe_chat failed: {last_err!r}")

# ========= Grader prompt =========
GRADER_SYSTEM_PROMPT = (
    "You are an automatic grader. Given Question / Standard answer / Model’s answer, "
    "output a similarity score in [0,1] and nothing else, formatted exactly as: "
    "score: <score> (up to two decimals).\n"
    "Rules: normalize case/whitespace; unify number/time formats; exact or formatting-only → 1.00; "
    "synonyms or mutual containment without contradiction → ~0.95–1.00; minor deviations → ~0.85–0.94; "
    "partial overlap → ~0.75–0.84; unrelated/contradictory → ~0.00. "
    "For numbers use smaller relative error ⇒ higher score; for intervals use larger overlap ⇒ higher score. "
    "Grade only the core answer."
)

def build_user_prompt(question: str, standard: str, predicted: str) -> str:
    return f"Question: {question}\nStandard answer: {standard}\nModel’s answer: {predicted}\n"

# Parsing regexes
STRICT_SCORE_REGEX = re.compile(r"\bscore:\s*([01](?:\.\d+)?)\b", re.IGNORECASE)
ANY_NUMBER_REGEX = re.compile(r"\d+(?:\.\d+)?")

def extract_score(text: str, parse_mode: str = "strict") -> Optional[float]:
    """
    Parse the score from the model output.
    - strict : Must match 'score: <num>'
    - lenient: If unmatched, try to extract a number in [0,1]; if several, take the last one; return None if it still fails
    """
    if not text:
        return None
    m = STRICT_SCORE_REGEX.search(text)
    if m:
        try:
            val = float(m.group(1))
            return max(0.0, min(1.0, val))
        except Exception:
            return None
    if parse_mode.lower() != "lenient":
        return None
    nums = [float(x) for x in ANY_NUMBER_REGEX.findall(text)]
    cand = [x for x in nums if 0.0 <= x <= 1.0]
    if not cand:
        return None
    return max(0.0, min(1.0, cand[-1]))

def iter_items(path: str) -> Iterable[Dict[str, Any]]:
    """Read samples from a .jsonl or .json file. Each must contain at least question/answer/predicted_answer."""
    if path.lower().endswith(".jsonl"):
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        yield obj
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_no}: {e}")
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict):
                    yield obj
        elif isinstance(data, dict):
            yield data
        else:
            raise ValueError("Unsupported JSON structure: expected list or object.")

def should_skip_by_length(gt: str, pred: str, ratio: float = 3.0) -> bool:
    """pred length >= ratio * gt length -> skip."""
    gt_len = len((gt or "").strip())
    pred_len = len((pred or "").strip())
    if gt_len <= 0:
        return False
    return pred_len >= ratio * gt_len

def grade_one_item(api_key: str, model: str, item: Dict[str, Any], timeout: int, max_retries: int, parse_mode: str) -> Tuple[Optional[float], str]:
    """Call safe_chat to grade and return (score|None, raw_response). score=None on exception or unparseable output."""
    q = str(item.get("question", ""))
    std = str(item.get("answer", ""))
    pred = str(item.get("predicted_answer", ""))

    messages = [
        {"role": "system", "content": GRADER_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(q, std, pred)},
    ]
    try:
        content = safe_chat(
            api_key=api_key, model=model, messages=messages,
            max_tokens=32, temperature=0, timeout=timeout, max_retries=max_retries
        )
        score = extract_score(content or "", parse_mode=parse_mode)
        return score, (content or "")
    except Exception as e:
        return None, f"ERROR: {repr(e)}"

def summarize(scores: List[float]) -> Dict[str, Any]:
    if not scores:
        return {"count": 0, "avg": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "stdev": 0.0}
    avg = sum(scores) / len(scores)
    med = statistics.median(scores)
    mn = min(scores)
    mx = max(scores)
    st = statistics.pstdev(scores) if len(scores) > 1 else 0.0
    return {"count": len(scores), "avg": avg, "median": med, "min": mn, "max": mx, "stdev": st}

def format_summary_text(stats: Dict[str, Any], total_items: int, skipped_len: int, skipped_parse: int, parse_mode: str) -> str:
    graded = stats["count"]
    skipped_total = skipped_len + skipped_parse
    return (
        "==== Overall Statistics ====\n"
        f"Total items        : {total_items}\n"
        f"Graded             : {graded}\n"
        f"Skipped (length)   : {skipped_len}\n"
        f"Skipped (parse)    : {skipped_parse}\n"
        f"Skipped (total)    : {skipped_total}\n"
        f"Parse mode         : {parse_mode}\n"
        f"Avg                : {stats['avg']:.4f}\n"
        f"Median             : {stats['median']:.4f}\n"
        f"Min                : {stats['min']:.4f}\n"
        f"Max                : {stats['max']:.4f}\n"
        f"Std                : {stats['stdev']:.4f}\n"
    )

def evaluate_file(input_path: str, output_path: str, args) -> None:
    """Evaluate a single file and write the report to output_path."""
    print(f"Evaluating: {input_path} -> {output_path}")
    items = list(iter_items(input_path))
    if not items:
        raise SystemExit(f"No items found in input: {input_path}")

    global _API_SEMA
    _API_SEMA = threading.Semaphore(args.concurrency)

    # First filter by the length rule
    results: List[Tuple[Optional[float], str]] = [None] * len(items)
    length_skipped_count = 0

    def _len_info(s: str) -> int:
        return len((s or "").strip())

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        fut2idx = {}
        for idx, item in enumerate(items):
            gt = str(item.get("answer", ""))
            pred = str(item.get("predicted_answer", ""))
            if should_skip_by_length(gt, pred, ratio=3.0):
                length_skipped_count += 1
                results[idx] = (None, f"SKIPPED_BY_LENGTH: pred_len={_len_info(pred)}, gt_len={_len_info(gt)}, ratio>=3")
                continue
            fut = ex.submit(
                grade_one_item, args.api_key, args.model, item, args.timeout, args.max_retries, args.parse_mode
            )
            fut2idx[fut] = idx

        for fut in as_completed(fut2idx):
            idx = fut2idx[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                results[idx] = (None, f"ERROR (unhandled): {repr(e)}")

    # Write the report
    scores: List[float] = []
    parse_skipped_count = 0
    lines: List[str] = []
    lines.append(f"Input file: {input_path}")
    lines.append(f"Model: {args.model}")
    lines.append(f"Total items: {len(items)}")
    lines.append("")

    for i, (item, res) in enumerate(zip(items, results), 1):
        score, raw = res if res is not None else (None, "ERROR: empty result")
        q = str(item.get("question", "")).strip().replace("\n", " ")
        std = str(item.get("answer", "")).strip().replace("\n", " ")
        pred = str(item.get("predicted_answer", "")).strip().replace("\n", " ")
        img = str(item.get("img_path", ""))
        dataset = str(item.get("dataset", ""))

        if score is None:
            if isinstance(raw, str) and raw.startswith("SKIPPED_BY_LENGTH"):
                lines.append(f"[{i}] score=SKIPPED(length)  dataset={dataset}  img={img}")
            else:
                parse_skipped_count += 1
                lines.append(f"[{i}] score=SKIPPED(parse)   dataset={dataset}  img={img}")
        else:
            scores.append(score)
            lines.append(f"[{i}] score={score:.4f}        dataset={dataset}  img={img}")

        lines.append(f"Q: {q}")
        lines.append(f"Gold: {std}")
        lines.append(f"Pred: {pred}")
        lines.append(f"Raw model output: {raw}")
        lines.append("")

    stats = summarize(scores)
    lines.append(format_summary_text(
        stats,
        total_items=len(items),
        skipped_len=length_skipped_count,
        skipped_parse=parse_skipped_count,
        parse_mode=args.parse_mode
    ))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"[OK] {input_path} -> {output_path}")

def _collect_targets(in_dir: str, recursive: bool, exts=(".json", ".jsonl")) -> List[str]:
    """Collect the list of target files in the directory."""
    targets: List[str] = []
    if recursive:
        for root, _, files in os.walk(in_dir):
            for name in files:
                if name.lower().endswith(exts):
                    targets.append(os.path.join(root, name))
    else:
        for name in os.listdir(in_dir):
            if name.lower().endswith(exts):
                targets.append(os.path.join(in_dir, name))
    return targets

def _filter_by_datasets(paths: List[str], base_dir: str, datasets: Optional[List[str]]) -> List[str]:
    """
    Filter files by dataset keywords:
    - Case-insensitive substring match against the filename (without extension) and the path relative to base_dir
    - If datasets is empty, return the input unchanged
    """
    if not datasets:
        return paths
    keys = [k.lower() for k in datasets]
    filtered = []
    for p in paths:
        base_noext = os.path.splitext(os.path.basename(p))[0].lower()
        rel = os.path.relpath(p, base_dir).replace(os.sep, "/").lower()
        if any(k in base_noext or k in rel for k in keys):
            filtered.append(p)
    return filtered

def main():
    parser = argparse.ArgumentParser(description="Grade predictions via third-party Chat Completions API (single file or directory).")
    parser.add_argument("--input-dir", default="/path/to/visreason/Results/MiniGPT-4",
                        help="Directory containing .json/.jsonl files")
    parser.add_argument("--recursive", action="store_true", help="Recurse into subdirectories when using --input-dir")
    parser.add_argument("--output-dir", default="/path/to/visreason/Results/GPT_evaluated/MiniGPT-4",
                        help="Directory to write per-file reports (dir mode). Default: <input-dir>/reports")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name for the API")
    parser.add_argument("--api-key", default=os.environ.get("THIRD_PARTY_API_KEY", ""),
                        help="API key for the OpenAI-compatible endpoint (or set env THIRD_PARTY_API_KEY)")
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent requests (threads)")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP request timeout (seconds)")
    parser.add_argument("--max-retries", type=int, default=6, help="Retries per item on error")
    parser.add_argument("--parse-mode", choices=["strict", "lenient"], default="lenient",
                        help="Score parsing mode: strict or lenient (default: lenient)")

    # === Added: filter by dataset ===
    parser.add_argument("--datasets", "--only", nargs="+", default=["VSTAR"], dest="datasets",
                        help="List of dataset names or filename substrings to evaluate. "
                             "Match is case-insensitive and applies to file basename and relative path. "
                             "Example: --datasets MME VSTAR DocVQA")

    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("Please provide --api-key or set env THIRD_PARTY_API_KEY.")

    # Directory mode
    in_dir = os.path.abspath(args.input_dir)
    out_dir = os.path.abspath(args.output_dir or os.path.join(in_dir, "reports"))
    os.makedirs(out_dir, exist_ok=True)

    # Collect and filter files
    targets = _collect_targets(in_dir, args.recursive, exts=(".json", ".jsonl"))
    if not targets:
        raise SystemExit(f"No .json/.jsonl files found under: {in_dir}")

    # Apply dataset filtering (filename and relative path contain any keyword)
    targets = _filter_by_datasets(targets, base_dir=in_dir, datasets=args.datasets)
    if args.datasets:
        if not targets:
            raise SystemExit(f"No matching datasets found for: {args.datasets}")
        print(f"Selected datasets: {args.datasets}")
    else:
        print("No dataset filter specified: evaluating all files.")

    # Evaluate file by file
    for path in sorted(targets):
        base = os.path.splitext(os.path.basename(path))[0]
        print(f"Processing file: {path} (base: {base})")
        out_path = os.path.join(out_dir, f"{base}.report.txt")
        try:
            evaluate_file(path, out_path, args)
        except Exception as e:
            print(f"[FAIL] {path} -> {out_path}  ({e})")

if __name__ == "__main__":
    main()
