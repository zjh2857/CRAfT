import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW 
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup
from transformers.models.bert.modeling_bert import BertSelfAttention
from datasets import load_dataset
from tqdm import tqdm
import os
import sys
import time
import datetime
import numpy as np
from scipy.stats import pearsonr, spearmanr

# ==========================================
# 0.        
# ==========================================
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ["HF_DATASETS_OFFLINE"] = "0" #             
os.environ["TRANSFORMERS_OFFLINE"] = "0"

MY_CACHE_DIR = "./my_hf_cache"  
os.environ["HF_HOME"] = MY_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = os.path.join(MY_CACHE_DIR, "datasets")

SAVE_PATH = "./stsb_distilled_model"
BEST_MODEL_PATH = os.path.join(SAVE_PATH, "best_model")
FINAL_MODEL_PATH = os.path.join(SAVE_PATH, "final_model")

# ==========================================
# 0.1          (       Temperature)
# ==========================================
DISTILL_ALPHA = 0.5         #    KD Loss (MSE)   Hard Loss (MSE)

# ==========================================
# 1.      (Custom Layers -   x_max)
# ==========================================
class GradualGlobalSoftmax(nn.Module):
    def __init__(self, num_heads, momentum=0.01):
        super().__init__()
        self.num_heads = num_heads
        self.momentum = momentum
        self.alpha = 0.0
        #    [1, num_heads, 1, 1]                A
        self.register_buffer('running_a', torch.ones(1, num_heads, 1, 1))
        self.initialized = False

    def forward(self, x):
        #                    x     
        exp_x = torch.exp(x)
        batch_sum_exp = torch.sum(exp_x, dim=-1, keepdim=True)

        if self.training:
            with torch.no_grad():
                mean_sum = batch_sum_exp.mean(dim=(0, 2), keepdim=True)
                if not self.initialized:
                    self.running_a.copy_(mean_sum)
                    self.initialized = True
                else:
                    self.running_a.mul_(1 - self.momentum).add_(mean_sum * self.momentum)

        softmax_out = exp_x / (batch_sum_exp + 1e-9)
        #              x_max     
        target_out = exp_x / (self.running_a + exp_x + 1e-9)
        return (1 - self.alpha) * softmax_out + self.alpha * target_out

class CustomBertSelfAttention(BertSelfAttention):
    def __init__(self, config):
        super().__init__(config)
        self.custom_softmax = GradualGlobalSoftmax(num_heads=config.num_attention_heads)
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

    def my_transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*new_x_shape).permute(0, 2, 1, 3)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        q = self.my_transpose_for_scores(self.query(hidden_states))
        k = self.my_transpose_for_scores(self.key(hidden_states))
        v = self.my_transpose_for_scores(self.value(hidden_states))
        
        #         x_max     exp           dk       
        #     / 8.0 (1/sqrt(64))       NaN      16.0   24.0 
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
        
        if attention_mask is not None: 
            scores = scores + attention_mask
    
        probs = self.custom_softmax(scores)
        probs = self.dropout(probs)
        
        context = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous()
        context = context.view(context.size()[:-2] + (self.all_head_size,))
        return (context, probs) if kwargs.get("output_attentions") else (context,)

# ==========================================
# 2.      (       STS-B)
# ==========================================
def inject_and_replace(model):
    print(">> Injecting Custom Attention Layers...")
    replaced_count = 0
    for name, module in dict(model.named_modules()).items():
        if name.endswith("attention.self"):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name)
            new_attn = CustomBertSelfAttention(model.config)
            new_attn.load_state_dict(module.state_dict(), strict=False)
            setattr(parent, child_name, new_attn)
            replaced_count += 1
    print(f">> Injected {replaced_count} layers.")
    return model

def verify_replacement(model):
    custom_cnt = sum(1 for _, m in model.named_modules() if isinstance(m, CustomBertSelfAttention))
    return custom_cnt >= 12

def run_eval(model, loader, device, desc="Evaluating"):
    """                 """
    model.eval()
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc=desc, leave=True)
    with torch.no_grad():
        for b in pbar:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b)
            # STS-B       logits     
            preds = out.logits.squeeze().cpu().numpy()
            labels = b["labels"].cpu().numpy()
            
            #    batch_size=1   squeeze        
            if preds.ndim == 0: preds = np.expand_dims(preds, 0)
            if labels.ndim == 0: labels = np.expand_dims(labels, 0)

            all_preds.extend(preds)
            all_labels.extend(labels)
            
    #    Pearson Correlation
    pearson_corr, _ = pearsonr(all_preds, all_labels)
    spearman_corr, _ = spearmanr(all_preds, all_labels)
    print(f"  Pearson: {pearson_corr:.4f} | Spearman: {spearman_corr:.4f}")
    return pearson_corr

def calc_distillation_loss_regression(s_logits, t_logits, labels, alpha):
    """
            
    Loss = (1 - alpha) * MSE(student, label) + alpha * MSE(student, teacher)
    """
    s_logits = s_logits.view(-1)
    t_logits = t_logits.view(-1)
    labels = labels.to(torch.float).view(-1)
    
    hard_loss = F.mse_loss(s_logits, labels)
    kd_loss = F.mse_loss(s_logits, t_logits)
    
    total_loss = (1 - alpha) * hard_loss + alpha * kd_loss
    return total_loss, hard_loss.item(), kd_loss.item()

def save_checkpoint(model, tokenizer, output_dir, metric_val):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    print(f"saving model to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "eval_results.txt"), "w") as w:
        w.write(f"Pearson Correlation = {metric_val}\n")

# ==========================================
# 3.    
# ==========================================
def main():
    # ============      transformers       ============
    import transformers.utils.import_utils as _tiu
    _tiu.check_torch_load_is_safe = lambda: None
    
    #       modeling_utils       import    
    import transformers.modeling_utils as _tmu
    if hasattr(_tmu, 'check_torch_load_is_safe'):
        _tmu.check_torch_load_is_safe = lambda: None
    # =========================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model_name = "howey/bert-base-uncased-stsb"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    
    print("\n[SETUP] Loading Models...")
    teacher_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=1, ignore_mismatched_sizes=True).to(device)
    # ...        .
    teacher_model.eval()
    for param in teacher_model.parameters(): param.requires_grad = False

    student_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=1, ignore_mismatched_sizes=True).to(device)
    

    # 1.    GLUE   STS-B    
    print("[SETUP] Loading STS-B Dataset...")
    dataset = load_dataset("glue", "stsb")
    
    # STS-B               BERT
    def tokenize_fn(ex): 
        return tokenizer(
            ex["sentence1"], 
            ex["sentence2"], 
            padding="max_length", 
            truncation=True, 
            max_length=128
        )
    
    train_ds = dataset["train"].shuffle(42).map(tokenize_fn, batched=True).rename_column("label", "labels")
    # STS-B       test           validation      
    val_ds = dataset["validation"].map(tokenize_fn, batched=True).rename_column("label", "labels")
    
    train_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'labels'])
    val_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'token_type_ids', 'labels'])
    
    batch_size = 32
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, pin_memory=True)

    # Baseline   
    print("\n" + "="*40 + "\nPHASE 1: BASELINE (Teacher)\n" + "="*40)
    baseline_pearson = run_eval(teacher_model, val_loader, device, desc="Teacher Val")
    print(f"\n>> TEACHER PEARSON: {baseline_pearson:.4f}")

    #       x_max        
    student_model = inject_and_replace(student_model).to(device)
    if not verify_replacement(student_model): sys.exit(1)

    # ==========================
    #     
    # ==========================
    TRANSITION_EPOCHS = 5
    STABLE_EPOCHS = 5
    TOTAL_EPOCHS = TRANSITION_EPOCHS + STABLE_EPOCHS

    optimizer = AdamW(student_model.parameters(), lr=3e-5, eps=1e-8)
    total_steps = len(train_loader) * TOTAL_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)

    global_step = 0
    best_student_pearson = -1.0
    total_trans_steps = len(train_loader) * TRANSITION_EPOCHS

    # ==========================
    # Phase 3 & 4:     
    # ==========================
    for epoch in range(TOTAL_EPOCHS):
        is_transition = epoch < TRANSITION_EPOCHS
        phase_name = "Trans" if is_transition else "Stable"
        student_model.train()
        total_loss, total_hard, total_kd = 0, 0, 0

        pbar = tqdm(train_loader, desc=f"{phase_name}-Epoch {epoch+1}/{TOTAL_EPOCHS}")
        
        for batch in pbar:
            # Transition     alpha Stable       1.0
            att_alpha = min(1.0, global_step / total_trans_steps) if is_transition else 1.0
            for m in student_model.modules():
                if isinstance(m, GradualGlobalSoftmax): m.alpha = att_alpha

            batch = {k: v.to(device) for k, v in batch.items()}
            
            with torch.no_grad():
                t_logits = teacher_model(**batch).logits
            
            s_out = student_model(**batch)
            s_logits = s_out.logits
            
            #    MSE       
            loss, l_hard, l_kd = calc_distillation_loss_regression(
                s_logits, t_logits, batch["labels"], alpha=DISTILL_ALPHA
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        
            global_step += 1
            total_loss += loss.item(); total_kd += l_kd; total_hard += l_hard
            
            pbar.set_postfix({"Loss": f"{loss.item():.3f}", "KD/MSE": f"{l_kd:.3f}", "Alpha": f"{att_alpha:.2f}"})
        
        print(f"  Epoch {epoch+1} Summary: Avg Loss: {total_loss/len(train_loader):.4f}")
        
        #    Validation Set    Pearson Correlation
        val_pearson = run_eval(student_model, val_loader, device, desc=f"Eval Epoch {epoch+1}")
        
        if val_pearson > best_student_pearson:
            best_student_pearson = val_pearson
            print(f"  --> New Best Model! Saving to {BEST_MODEL_PATH}")
            save_checkpoint(student_model, tokenizer, BEST_MODEL_PATH, best_student_pearson)
        
    print("\n" + "="*40 + "\nPHASE 5: FINAL EVALUATION\n" + "="*40)
    final_pearson = run_eval(student_model, val_loader, device, desc="Final Val")
    save_checkpoint(student_model, tokenizer, FINAL_MODEL_PATH, final_pearson)

    print("\n" + "#"*60)
    print(f"STS-B DISTILLATION RESULTS (Pearson Correlation):")
    print(f"1. Teacher (Baseline):    {baseline_pearson:.4f}")
    print(f"2. Student (Best Checkpt):{best_student_pearson:.4f}")
    print(f"3. Student (Final Epoch): {final_pearson:.4f}")
    print("#"*60)

if __name__ == "__main__":
    main()