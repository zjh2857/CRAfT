import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

prompt_text = "I"
inputs = tokenizer(prompt_text, return_tensors='pt')
input_ids = inputs.input_ids
attention_mask = inputs.attention_mask

outputs = model.generate(
    input_ids,
    attention_mask=attention_mask,
    max_length=100,
    num_return_sequences=1,
    no_repeat_ngram_size=2,
    eos_token_id=tokenizer.eos_token_id,
    early_stopping=True
)

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(f"Prompt:\n{prompt_text}\n")
print(f"Autoregressive Generation:\n{generated_text}")
