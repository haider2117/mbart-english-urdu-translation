import argparse
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import torch


def load_model_and_tokenizer(model_name_or_path: str):
    tokenizer = MBart50TokenizerFast.from_pretrained(model_name_or_path)
    model = MBartForConditionalGeneration.from_pretrained(model_name_or_path)
    return model, tokenizer


def translate(sentence: str, model, tokenizer, device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tokenizer.src_lang = "en_XX"
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True).to(device)
    generated = model.generate(**inputs, forced_bos_token_id=tokenizer.lang_code_to_id["ur_PK"], max_length=128)
    return tokenizer.decode(generated[0], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Quick demo: English → Urdu using mBART-50")
    parser.add_argument("--sentence", type=str, required=True, help="English sentence to translate")
    parser.add_argument("--model_path", type=str, default="facebook/mbart-large-50-many-to-many-mmt",
                        help="Hugging Face model id or local path to a fine-tuned model")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model_path)
    output = translate(args.sentence, model, tokenizer)
    print("Input:", args.sentence)
    print("Prediction:", output)


if __name__ == "__main__":
    main()
