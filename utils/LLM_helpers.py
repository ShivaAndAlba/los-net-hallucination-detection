import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

def load_model_and_validate_gpu(model_path, tokenizer_path=None):
    if tokenizer_path is None:
        tokenizer_path = model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    print("Started loading model")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map='auto',
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        output_hidden_states=True
    )

    # Validate model is on GPU (not CPU)
    if hasattr(model, 'hf_device_map'):
        assert 'cpu' not in model.hf_device_map.values(), \
            f"Some layers on CPU! Device map: {model.hf_device_map}"
        print(f"Model loaded. Device map: {model.hf_device_map}")
    else:
        # Model fits on single GPU - no device_map needed
        device = next(model.parameters()).device
        assert device.type == 'cuda', f"Model is on {device}, expected cuda!"
        print(f"Model loaded on {device}")

    return model, tokenizer