import sys
import json
import random
import argparse
from tqdm import tqdm

sys.path.append("..")
sys.path.append("../opencompass")
from opencompass.models import LlamaShadowKV, LlamaYaShadowKV, LlamaShadowKVTopP, LlamaHiggs, HuggingFacewithChatTemplate


def parse_arguments(args=None):
    parser = argparse.ArgumentParser()
    # Model arguments
    parser.add_argument(
        "--model_class",
        type=str,
        choices=["huggingface", "llama_shadowkv", "llama_yashadowkv", "llama_shadowkv_topp", "llama_higgs_prune"],
        required=True
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True
    )
    parser.add_argument(
        "--max_seq_len",
        type=int
    )
    # Dataset arguments
    parser.add_argument(
        '--dataset_path', 
        type=str, 
        default=None, 
    )
    # Generation parameters
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_length", type=int, default=2048)
    # LlamaShadowKV
    parser.add_argument("--sparse-budget", type=int, required=False)
    # LlamaYaShadowKV
    parser.add_argument("--sparse-proportion", type=float, required=False)
    parser.add_argument("--local-proportion", type=float, required=False)
    parser.add_argument("--sink-proportion", type=float, required=False)
    parser.add_argument("--fp8-quantization", action="store_true")
    # LlamaShadowKVTopP
    parser.add_argument("--p", type=float, required=False)
    parser.add_argument("--gqa-type", type=str, required=False)
    parser.add_argument("--chunk-size", type=int, required=False)
    # Higgs Prune
    parser.add_argument("--sink-size", type=int, required=False)
    parser.add_argument("--recent-window-size", type=int, required=False)
    parser.add_argument("--retrieve-size", type=int, required=False)  # keeping your spelling
    parser.add_argument("--edenn-d", type=int, required=False)
    parser.add_argument("--edenn-n", type=int, required=False)
    # Output arguments
    parser.add_argument('--output_path', type=str, default="./outputs/")
    # Misc arguments
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument("--dtype", type=str, required=False)

    return parser.parse_args(args)


def build_model(args):
    if args.model_class == "huggingface":
        return HuggingFacewithChatTemplate(
            args.model_path,
            max_seq_len=args.max_seq_len
        )
    elif args.model_class == "llama_shadowkv":
        return LlamaShadowKV(
            args.model_path,
            sparse_budget=args.sparse_budget,
            max_seq_len=args.max_seq_len
        )
    elif args.model_class == "llama_yashadowkv":
        return LlamaYaShadowKV(
            args.model_path,
            sparse_proportion=args.sparse_proportion,
            local_proportion=args.local_proportion,
            sink_proportion=args.sink_proportion,
            chunk_size=args.chunk_size,
            max_seq_len=args.max_seq_len,
            dtype=args.dtype,
            fp8_quantization=args.fp8_quantization
        )
    elif args.model_class == "llama_shadowkv_topp":
        return LlamaShadowKVTopP(
            args.model_path,
            p=args.p,
            gqa_type=args.gqa_type,
            chunk_size=args.chunk_size,
            max_seq_len=args.max_seq_len,
            dtype=args.dtype,
        )
    elif args.model_class == "llama_higgs_prune":
        return LlamaHiggs(
            args.model_path,
            sink_size=args.sink_size,
            recent_window_size=args.recent_window_size,
            retrieve_size=args.retrieve_size,
            edenn_d=args.edenn_d,
            edenn_n=args.edenn_n,
            max_seq_len=args.max_seq_len,
            dtype=args.dtype,
        )


if __name__ == '__main__':
    args = parse_arguments()
    random.seed(args.seed)
    # Load dataset
    with open(args.dataset_path, 'r') as f:
        data = [json.loads(line) for line in f]
    # Load model
    model = build_model(args)
    # Generate
    for sample in tqdm(data, desc="Generating responses"):
        prediction = model.generate([sample['problem']], max_out_len=args.max_length, temperature=args.temperature)[0]
        result = {"prediction": prediction, "answer": sample['answer']}
        with open(args.output_path, 'a', encoding='utf-8') as fw:
            fw.write(json.dumps(result, ensure_ascii=False) + '\n')
