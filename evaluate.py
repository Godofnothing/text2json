import json
import asyncio
import argparse
from tqdm.asyncio import tqdm
from openai import AsyncOpenAI


async def evaluate_sample(client, sample, semaphore):
    """Evaluate a single sample asynchronously."""
    async with semaphore:
        judge_prompt = f"""
            You are an automated JSON-evaluation judge. Your task is to compare an **Assistant JSON** to a **Ground Truth JSON** and produce a **single overall similarity score from 1 to 100** (higher is better), plus a brief justification.

            ### Inputs
            - **GROUND_TRUTH_JSON**: `{{{{GROUND_TRUTH_JSON}}}}`
            - **ASSISTANT_JSON**: `{{{{ASSISTANT_JSON}}}}`

            ### Evaluation rules
            1. **Parse and validate JSON**
            - If ASSISTANT_JSON is not valid JSON, score **1**.
            - Treat object key order as irrelevant.

            2. **Compare structure and schema (high weight)**
            - Do the top-level types match (object/array)?
            - Are required keys present?
            - Are nesting levels and container types (object vs array) correct?
            - Penalize missing keys and incorrect nesting strongly.

            3. **Compare fields and values (high weight)**
            - For each key present in ground truth, check:
                - **Type match** (string/number/bool/null/object/array)
                - **Value match**
            - Exact matches score best.
            - Minor formatting differences (whitespace, punctuation) should receive small/no penalty if meaning is unchanged.
            - Do not penalize for differences in indentation.
            - If values are numeric, allow small tolerance only if clearly intended (e.g., rounding). Otherwise treat as mismatch.

            4. **Arrays**
            - If the array is **order-insensitive by nature** (e.g., set-like lists), score using best matching regardless of order.
            - If order is semantically meaningful (steps, ranked results), penalize order mismatches.
            - Missing/extra elements should be penalized proportional to importance and count.

            5. **Extra keys**
            - Extra keys in ASSISTANT_JSON not present in ground truth should incur a penalty.
            - If extras are clearly harmless metadata and do not conflict, apply a smaller penalty.

            6. **Semantic equivalence**
            - If two strings differ but are clearly equivalent in meaning (synonyms, normalized formatting like dates `"2026-02-24"` vs `"2026/02/24"`), do not penalize.
            - Allow differences in spelling, punctuation, and case.

            ### Scoring rubric (use this as guidance)
            - **95–100**: Essentially identical; only trivial differences.
            - **85–94**: Very close; small number of minor issues (small missing/extra fields or slight value differences).
            - **70–84**: Mostly correct structure; several mismatched values or a few structural issues.
            - **50–69**: Partial match; significant missing/incorrect fields; structure somewhat off.
            - **20–49**: Major structural/value divergence; only a small subset matches.
            - **1–19**: Unparseable JSON or almost entirely incorrect.

            ### Output format (strict)
            Return a JSON object exactly in this format:
            ```json
            {{{{
            "score": <integer 1-100>,
            "summary": "<1-3 sentences explaining the main mismatches and strengths>"
            }}}}
            ```

            Now evaluate:

            GROUND_TRUTH_JSON
            ```json
            {sample["answer"]}
            ```

            ASSISTANT_JSON
            ```json
            {sample["prediction"]}
            ```
        """

        try:
            completion = await client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": judge_prompt}]
            )
            
            content = completion.choices[0].message.content
            # Clean up markdown code blocks if present
            content = content.replace("```json", "").replace("```", "").strip()
            judge_response = json.loads(content)
            
            return {
                "score": judge_response["score"],
                "summary": judge_response["summary"],
                "error": None
            }
        except Exception as e:
            return {
                "score": None,
                "summary": None,
                "error": str(e)
            }

async def evaluate_all_samples(client, samples, max_concurrent=10):
    """Evaluate all samples with concurrency control."""
    semaphore = asyncio.Semaphore(max_concurrent)
    
    tasks = [evaluate_sample(client, sample, semaphore) for sample in samples]
    
    results = []
    for coro in tqdm.as_completed(tasks, total=len(tasks), desc="Evaluating samples"):
        result = await coro
        results.append(result)
    
    return results

async def main(args):
    # Load samples
    with open(args.input_path, "r") as f:
        samples = [json.loads(line) for line in f]
    
    print(f"Loaded {len(samples)} samples from {args.input_path}")
    
    # Initialize async OpenAI client
    client = AsyncOpenAI(
        api_key=args.api_key,
        base_url=args.base_url  # For OpenAI-compatible servers
    )
    
    # Process all samples asynchronously
    results = await evaluate_all_samples(
        client, 
        samples, 
        max_concurrent=args.max_concurrent
    )
    
    # Save results
    with open(args.output_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    
    # Print summary statistics
    successful = sum(1 for r in results if r["error"] is None)
    failed = len(results) - successful
    
    if successful > 0:
        scores = [r["score"] for r in results if r["error"] is None]
        avg_score = sum(scores) / len(scores)
        print(f"\n{'='*50}")
        print(f"Evaluation complete!")
        print(f"Total samples: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Average score: {avg_score:.2f}")
        print(f"Results saved to: {args.output_path}")
        print(f"{'='*50}")
    
    if failed > 0:
        print(f"\nErrors encountered in {failed} samples:")
        for i, result in enumerate(results):
            if result["error"]:
                print(f"  Sample {i}: {result['error']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Async JSON evaluation using OpenAI-like API")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input JSONL file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to output JSONL file")
    parser.add_argument("--api_key", type=str, default=None, help="API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--base_url", type=str, default=None, help="Base URL for OpenAI-compatible server")
    parser.add_argument("--max_concurrent", type=int, default=32, help="Maximum concurrent requests")
    parser.add_argument("--model", type=str, default="gpt-4o", help="Model name to use")
    
    args = parser.parse_args()
    
    asyncio.run(main(args))