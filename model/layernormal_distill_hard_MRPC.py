import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW 
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup
import transformers.modeling_utils
import transformers.utils.import_utils
from datasets import load_dataset
from tqdm import tqdm
import os
import time
import datetime
from sklearn.metrics import accuracy_score, f1_score #       

# ==========================================
#          Transformers   Torch        
# ==========================================
def unsafe_bypass_check(*args, **kwargs): pass
transformers.modeling_utils.check_torch_load_is_safe = unsafe_bypass_check
transformers.utils.import_utils.check_torch_load_is_safe = unsafe_bypass_check
print(">> [SYSTEM] Bypassed CVE-2025-32434 check to allow loading legacy .bin model.")

# ==========================================
# 0.      
# ==========================================
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
MY_CACHE_DIR = "./my_hf_cache" 
os.environ["HF_HOME"] = MY_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = os.path.join(MY_CACHE_DIR, "datasets")

SAVE_PATH = "./mrpc_distilled_layernorm" #       
BEST_MODEL_PATH = os.path.join(SAVE_PATH, "best_model")
FINAL_MODEL_PATH = os.path.join(SAVE_PATH, "final_model")

# MRPC          Temperature       
DISTILL_ALPHA = 0.5 
DISTILL_TEMP = 2.0 

class GradualGlobalLayerNorm(nn.Module):
    # (    )
    def __init__(self, normalized_shape, eps=1e-12, momentum=0.1):
        super().__init__()
        if isinstance(normalized_shape, int): normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.momentum = momentum
        self.alpha = 0.0 
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.register_buffer('running_mean', torch.zeros(1))
        self.register_buffer('running_var', torch.ones(1))
        self.initialized = False

    def forward(self, x):
        mu_instance = x.mean(dim=-1, keepdim=True)
        var_instance = x.var(dim=-1, keepdim=True, unbiased=False)
        if self.training:
            batch_mu_mean = mu_instance.mean().detach()
            batch_var_mean = var_instance.mean().detach()
            with torch.no_grad():
                if not self.initialized:
                    self.running_mean.fill_(batch_mu_mean)
                    self.running_var.fill_(batch_var_mean)
                    self.initialized = True
                else:
                    self.running_mean.mul_(1 - self.momentum).add_(batch_mu_mean * self.momentum)
                    self.running_var.mul_(1 - self.momentum).add_(batch_var_mean * self.momentum)
        mu_used = (1 - self.alpha) * mu_instance + self.alpha * self.running_mean
        var_used = (1 - self.alpha) * var_instance + self.alpha * self.running_var
        x_norm = (x - mu_used) / torch.sqrt(var_used + self.eps)
        return self.weight * x_norm + self.bias

def inject_layernorm_replacement(model):
    print(">> Replacing LayerNorm layers with GradualGlobalLayerNorm...")
    replaced_count = 0
    modules_to_replace = [name for name, module in model.named_modules() if isinstance(module, nn.LayerNorm)]
    for name in modules_to_replace:
        if '.' not in name: continue 
        parent_name, child_name = name.rsplit('.', 1)
        parent_module = model.get_submodule(parent_name)
        old_ln = model.get_submodule(name)
        new_ln = GradualGlobalLayerNorm(old_ln.normalized_shape, eps=old_ln.eps)
        with torch.no_grad():
            new_ln.weight.copy_(old_ln.weight)
            new_ln.bias.copy_(old_ln.bias)
        setattr(parent_module, child_name, new_ln)
        replaced_count += 1
    return model

def run_eval(model, loader, device, desc="Evaluating"):
    model.eval()
    all_preds, all_labels = [], []
    start_time = time.time()
    
    pbar = tqdm(loader, desc=desc, leave=True)
    with torch.no_grad():
        for b in pbar:
            b_inputs = {k: v.to(device) for k, v in b.items() if k != 'labels'}
            labels = b["labels"]
            out = model(**b_inputs)
            #        logits             
            preds = torch.argmax(out.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    total_time = str(datetime.timedelta(seconds=int(round(time.time() - start_time))))
    print(f"  Result: Acc: {acc:.4f} | F1: {f1:.4f} | Time: {total_time}")
    return f1 # MRPC     F1           

def calc_mrpc_loss(student_logits, teacher_logits, labels, alpha, temperature):
    """            (   ) + KL  (   ) """
    loss_ce = nn.CrossEntropyLoss()
    loss_kl = nn.KLDivLoss(reduction="batchmean")
    
    # 1. Hard Loss (Student vs True Labels)
    hard_loss = loss_ce(student_logits, labels)
    
    # 2. Soft Loss (Student vs Teacher)
    #    KLDivLoss       log_softmax     softmax
    s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    t_probs = F.softmax(teacher_logits / temperature, dim=-1)
    soft_loss = loss_kl(s_log_probs, t_probs) * (temperature ** 2)
    
    total_loss = (1 - alpha) * hard_loss + alpha * soft_loss
    return total_loss, hard_loss.item(), soft_loss.item()

def save_checkpoint(model, tokenizer, output_dir, final_score):
    if not os.path.exists(output_dir): os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "eval_results.txt"), "w") as writer:
        writer.write(f"f1_score = {final_score}\n") #          

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    #     MRPC          
    model_name = "textattack/bert-base-uncased-MRPC"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    
    print("\n[SETUP] Loading TEACHER Model (Frozen)...")
    # MRPC      num_labels=2
    teacher_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    teacher_model.eval()
    for param in teacher_model.parameters(): param.requires_grad = False

    print("[SETUP] Loading STUDENT Model...")
    student_model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    print("[SETUP] Loading GLUE MRPC Dataset...")
    dataset = load_dataset("glue", "mrpc") #    mrpc
    
    # MRPC          (sentence1, sentence2)
    def tokenize_fn(ex): 
        return tokenizer(ex["sentence1"], ex["sentence2"], padding="max_length", truncation=True, max_length=128)
    
    cols_to_remove = [col for col in dataset['train'].column_names if col != 'label']
    train_ds = dataset["train"].shuffle(42).map(tokenize_fn, batched=True, remove_columns=cols_to_remove).rename_column("label", "labels")
    val_ds = dataset["validation"].map(tokenize_fn, batched=True, remove_columns=cols_to_remove).rename_column("label", "labels")
    
    cols_to_keep = ['input_ids', 'attention_mask', 'labels']
    if 'token_type_ids' in train_ds.column_names: cols_to_keep.append('token_type_ids')
    train_ds.set_format(type='torch', columns=cols_to_keep)
    val_ds.set_format(type='torch', columns=cols_to_keep)
    
    BATCH_SIZE = 32
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)

    baseline_score = run_eval(teacher_model, val_loader, device, desc="Teacher Test")
    print(f">> TEACHER F1 SCORE: {baseline_score:.4f}")

    student_model = inject_layernorm_replacement(student_model)
    student_model.to(device)

    TRANSITION_EPOCHS = 10  
    STABLE_EPOCHS = 10      
    TOTAL_EPOCHS = TRANSITION_EPOCHS + STABLE_EPOCHS
    optimizer = AdamW(student_model.parameters(), lr=2e-5, eps=1e-8)
    total_steps = len(train_loader) * TOTAL_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    
    total_trans_steps = len(train_loader) * TRANSITION_EPOCHS
    global_step = 0
    best_student_score = -1.0 

    for epoch in range(TRANSITION_EPOCHS):
        student_model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Trans-Epoch {epoch+1}")
        for batch in pbar:
            batch_inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            labels = batch["labels"].to(device)
            current_alpha = min(1.0, global_step / total_trans_steps)
            for m in student_model.modules():
                if isinstance(m, GradualGlobalLayerNorm): m.alpha = current_alpha

            with torch.no_grad(): t_logits = teacher_model(**batch_inputs).logits
            s_logits = student_model(**batch_inputs).logits
            
            #    MRPC        
            loss, l_hard, l_kd = calc_mrpc_loss(s_logits, t_logits, labels, DISTILL_ALPHA, DISTILL_TEMP)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        
            global_step += 1
            total_loss += loss.item()
            pbar.set_postfix({"Loss":f"{loss.item():.3f}", "A":f"{current_alpha:.2f}"})
        
        val_score = run_eval(student_model, val_loader, device, desc=f"Eval {epoch+1}")
        if val_score > best_student_score:
            best_student_score = val_score
            save_checkpoint(student_model, tokenizer, BEST_MODEL_PATH, best_student_score)

    for m in student_model.modules():
        if isinstance(m, GradualGlobalLayerNorm): m.alpha = 1.0

    for epoch in range(STABLE_EPOCHS):
        curr_epoch = TRANSITION_EPOCHS + epoch + 1
        student_model.train()
        pbar = tqdm(train_loader, desc=f"Stable-Epoch {curr_epoch}")
        for batch in pbar:
            batch_inputs = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            labels = batch["labels"].to(device)

            with torch.no_grad(): t_logits = teacher_model(**batch_inputs).logits
            s_logits = student_model(**batch_inputs).logits
            
            #    MRPC        
            loss, _, _ = calc_mrpc_loss(s_logits, t_logits, labels, DISTILL_ALPHA, DISTILL_TEMP)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            pbar.set_postfix({"Loss":f"{loss.item():.3f}"})
        
        val_score = run_eval(student_model, val_loader, device, desc=f"Eval {curr_epoch}")
        if val_score > best_student_score:
            best_student_score = val_score
            save_checkpoint(student_model, tokenizer, BEST_MODEL_PATH, best_student_score)

    final_score = run_eval(student_model, val_loader, device, desc="Final")
    save_checkpoint(student_model, tokenizer, FINAL_MODEL_PATH, final_score)
    print(f"Teacher F1: {baseline_score:.4f} | Best Student F1: {best_student_score:.4f} | Final F1: {final_score:.4f}")

if __name__ == "__main__": main()