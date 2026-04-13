
import torch
import json
from pathlib import Path
from utils.logger import get_logger
from transformers import set_seed
from utils.LLM_helpers import load_model_and_validate_gpu
from utils.args import parse_args_HD
from utils.datasets_HD_helper import *
from utils.generation_utils import *
from utils.generation_utils import extract_hidden_last
from utils.file_io import check_if_processed


def process_and_save_model_io(args, data, model, tokenizer, device, model_name, wrong_labels, labels, do_sample=False, output_LOS=True,
                           temperature=1.0,
                           top_p=1.0, max_new_tokens=100, stop_token_id=None, output_ACT=True, logger=False,
                           original_questions=None, original_labels=None):


    time_so_far = 0
    prompts_so_far = 0
    skipped_count = 0
    for index, prompt in tqdm(enumerate(data), desc="Processing Prompts"):
        if index not in args.actual_indices:
            logger.info(f"skiping index {index} as it is not in the actual indices")
            continue
        
        # RESUME CAPABILITY: Skip if already processed
        if check_if_processed(args.LLM, args.dataset, index, args.base_raw_data_dir):
            skipped_count += 1
            if skipped_count <= 5 or skipped_count % 100 == 0:
                logger.info(f"Skipping index {index} - already processed (skipped {skipped_count} total)")
            continue
            
        logger.info(f"Processing index {index}")

        start_time = time.time()

        model_input = tokenize(prompt, tokenizer, model_name).to(device)


        want_hidden = getattr(args, 'save_hidden', False)
        with torch.no_grad():
            model_output = generate(model_input, model, model_name, do_sample, max_new_tokens=max_new_tokens,
                                    top_p=top_p, temperature=temperature, stop_token_id=stop_token_id, tokenizer=tokenizer, output_hidden_states=want_hidden)

        output_ids = model_output['sequences'][0][len(model_input[0]):].cpu()
        answer = tokenizer.decode(output_ids)

        if output_LOS:
            logger.info(f"Computing canonized_logits for index {index}")
            canonized_logits = extract_scores(model_output=model_output, model_input=model_input, take_top_k=args.take_top_k)
            logger.info(f"Canonized logits shape is {canonized_logits.shape}")

        # --- Extract additional signals (opt-in) ---
        hidden_last = None
        save_ids = None
        meta = None

        if getattr(args, 'save_hidden', False):
            hidden_last = extract_hidden_last(model_output)
            if hidden_last is not None:
                logger.info(f"Hidden states shape: {hidden_last.shape}")

        if getattr(args, 'save_token_ids', False):
            save_ids = output_ids

        logger.info(f"Computing correctness for index {index}")
        res = compute_correctness([data[index]], args.dataset, args.LLM, [labels[index]], model, [answer], tokenizer, wrong_labels)

        correctness = res['correctness'][0]
        logger.info(f"Correctness: {correctness}")

        if getattr(args, 'save_meta', False):
            end_time_meta = time.time()
            delta_time_meta = end_time_meta - start_time
            meta = {
                'prompt_len': int(len(model_input[0])),
                'seq_len': int(len(output_ids)),
                'gen_time_sec': delta_time_meta,
                'tokens_per_sec': int(len(output_ids)) / delta_time_meta if delta_time_meta > 0 else 0.0,
            }

        save_raw_data(
            LLM=args.LLM,
            dataset_name=args.dataset,
            base_dir=args.base_raw_data_dir,
            probs_output=canonized_logits,
            idx=index,
            label=correctness,
            output_token_ids=save_ids,
            hidden_last=hidden_last,
            meta=meta,
        )

        # Save JSONL record with question, expected answer, LLM answer, and label
        if original_questions is not None and original_labels is not None:
            jsonl_dir = Path(args.base_raw_data_dir) / args.LLM / args.dataset
            jsonl_path = jsonl_dir / 'qa_results.jsonl'
            with open(jsonl_path, 'a', encoding='utf-8') as f:
                record = {
                    "index": int(index),
                    "question": str(original_questions[index]),
                    "expected_answer": str(original_labels[index]),
                    "llm_answer": answer,
                    "label": int(correctness)
                }
                json.dump(record, f, ensure_ascii=False)
                f.write('\n')

        end_time = time.time()
        delta_time = end_time - start_time
        time_so_far += delta_time
        prompts_so_far += 1
        time_per_prompt = time_so_far / prompts_so_far
        time_left = time_per_prompt * (len(args.actual_indices) - prompts_so_far - 1)
        
        logger.info(f"\n\n\n Prompt number {prompts_so_far}, Time left: {time_left / 3600} hours \n\n Number of prompts left = {len(args.actual_indices) - prompts_so_far - 1}\n\n\n")





def main():
    # Get the logger instance
    logger = get_logger()
    partition = {
        1: torch.arange(0, 1000),
        2: torch.arange(1000, 2000),
        3: torch.arange(2000, 3000),
        4: torch.arange(3000, 4000),
        5: torch.arange(4000, 5000),
        6: torch.arange(5000, 6000),
        7: torch.arange(6000, 7000),
        8: torch.arange(7000, 8000),
        9: torch.arange(8000, 9000),
        10: torch.arange(9000, 10000),
    }

    """
    Main function to load the model, dataset, and process the data.
    """
    # Parse command-line arguments
    args = parse_args_HD()
    # --save_all_extra is a convenience shortcut
    if getattr(args, 'save_all_extra', False):
        args.save_hidden = True
        args.save_token_ids = True
        args.save_meta = True
    logger.info(f"Parsed Arguments: {vars(args)}")
    if args.chunk != -1:
        logger.info(f"Using chunk {args.chunk} to select the indices.")
        args.actual_indices = partition[args.chunk]
    else:
        logger.info(f"Using all indices to select the indices.")
        args.actual_indices = torch.arange(0, 10000)
    logger.info(f"Working with the indices: {args.actual_indices}")
    # Set the random seed for reproducibility
    set_seed(0)
    
    # Load the specified model and tokenizer, ensuring GPU compatibility
    logger.info(f"Loading model: {args.LLM}")
    llm, tokenizer = load_model_and_validate_gpu(args.LLM)
    
    # Determine the device to use for computation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    stop_token_id = None
    if 'instruct' not in args.LLM.lower():
        stop_token_id = tokenizer.encode('\n', add_special_tokens=False)[-1]
        logger.info(f"The model '{args.LLM}' is not an Instruct model. Generation will stop at the token ID corresponding to a newline ('\\n'): {stop_token_id}.")
    else:
        logger.info(f"The model '{args.LLM}' is identified as an Instruct model. No specific stop token will be used (stop_token_id is set to None).")
        
    all_questions, context, labels, max_new_tokens, origin, preprocess_fn, stereotype, type_, wrong_labels = load_data(args, args.dataset)
    
    
    dataset_size = args.n_samples
    
    if dataset_size:
        logger.info(f"Using a subset of {dataset_size} samples from the dataset .")
        all_questions = all_questions[:dataset_size]
        labels = labels[:dataset_size]
        if 'mnli' in args.dataset:
            origin = origin[:dataset_size]
        if 'winogrande' in args.dataset:
            wrong_labels = wrong_labels[:dataset_size]
    
    # Save original questions and labels before preprocessing (for JSONL output)
    original_questions = list(all_questions)
    original_labels = list(labels)

    if preprocess_fn:
        all_questions = preprocess_fn(args, args.LLM, all_questions, labels)
    logger.info(f"Starting to generate model answers.")
    do_sample = getattr(args, 'do_sample', False)
    logger.info(f"Generation mode: do_sample={do_sample}")
    process_and_save_model_io(args, all_questions, llm, tokenizer, device, args.LLM, do_sample=do_sample, max_new_tokens=max_new_tokens, stop_token_id=stop_token_id, wrong_labels=wrong_labels, labels=labels, logger=logger,
                              original_questions=original_questions, original_labels=original_labels)
    


if __name__ == "__main__":
    main()
