import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer
from contextlib import contextmanager

# 1.         
model_name = 'bert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
#    eager         
model = BertModel.from_pretrained(model_name, attn_implementation="eager")

#           {layer_idx: denominator_tensor}
extracted_denominators = {}

@contextmanager
def capture_softmax_denominator(layer_idx):
    """
                    F.softmax      
    """
    original_softmax = F.softmax

    def patched_softmax(input, dim=-1, **kwargs):
        # input    Softmax     raw_scores
        #         float32   
        print(input.shape)
        scores_f32 = input.to(torch.float32)
        exp_scores = torch.exp(scores_f32)
        denominator = torch.sum(exp_scores, dim=dim)
        
        #       
        extracted_denominators[layer_idx] = denominator
        
        #      Softmax             
        return original_softmax(input, dim=dim, **kwargs)

    #    F.softmax
    F.softmax = patched_softmax
    try:
        yield
    finally:
        #    F.softmax
        F.softmax = original_softmax

# 2.   BERT      Monkey Patch
def patch_bert_layer(layer_idx):
    target_module = model.encoder.layer[layer_idx].attention.self
    original_forward = target_module.forward

    def new_forward(*args, **kwargs):
        #       forward        
        with capture_softmax_denominator(layer_idx):
            return original_forward(*args, **kwargs)
    
    target_module.forward = new_forward

# ---      ---

#          (    0     11  )
target_layers = [0, 11]
for idx in target_layers:
    patch_bert_layer(idx)

#     
text = "The quick brown fox jumps over  lazy dog."
inputs = tokenizer(text, return_tensors="pt")

#     
model.eval()
with torch.no_grad():
    model(**inputs)

#     
print("\n" + "="*60)
if not extracted_denominators:
    print("                   ")
else:
    for layer_idx, denom in extracted_denominators.items():
        print(f"   {layer_idx}    Softmax      ")
        print(f"      (Batch, Heads, Query_Len): {denom.shape}")
        
        #       Head    5   Token    
        #          Query Token       Attention        
        sample_values = denom[0, 0, :5].tolist()
        print(f"     5   Token      (Head 0):")
        for i, val in enumerate(sample_values):
            print(f"      Token {i}: {val:.4f}")
        print("-" * 60)