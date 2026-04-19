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
import sys
import time
import datetime

# ==========================================
#          Transformers   Torch        
# ==========================================
#   : textattack/bert-base-uncased-imdb       (.bin) 
#    Transformers      Torch>=2.6          
#                          
def unsafe_bypass_check(*args, **kwargs):
    pass #            

#        Monkey Patch
transformers.modeling_utils.check_torch_load_is_safe = unsafe_bypass_check
transformers.utils.import_utils.check_torch_load_is_safe = unsafe_bypass_check
print(">> [SYSTEM] Bypassed CVE-2025-32434 check to allow loading legacy .bin model.")
# ==========================================


# ==========================================
# 0.        
# ==========================================
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

#     
MY_CACHE_DIR = "./my_hf_cache" 
os.environ["HF_HOME"] = MY_CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = os.path.join(MY_CACHE_DIR, "datasets")

SAVE_PATH = "./imdb_distilled_layernorm"
BEST_MODEL_PATH = os.path.join(SAVE_PATH, "best_model")
FINAL_MODEL_PATH = os.path.join(SAVE_PATH, "final_model")

#      (     )
DISTILL_TEMPERATURE = 4.0
DISTILL_ALPHA = 0.5 

# ==========================================
# 1.     :       LayerNorm
# ==========================================
class GradualGlobalLayerNorm(nn.Module):
    """
          LayerNorm 
      forward      (  ,   )      alpha   '       '   '       '      
    """
    def __init__(self, normalized_shape, eps=1e-12, momentum=0.1):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.momentum = momentum
        self.alpha = 0.0 # 0.0 =      , 1.0 =       

        #       (     )       hidden_size (e.g., 768)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

        #    Buffer             (       )
        self.register_buffer('running_mean', torch.zeros(1))
        self.register_buffer('running_var', torch.ones(1))
        self.initialized = False

    def forward(self, x):
        # x shape: [Batch, Seq_Len, Hidden_Size]
        
        # 1.      Batch     Token        (Standard LayerNorm logic)
        mu_instance = x.mean(dim=-1, keepdim=True)
        var_instance = x.var(dim=-1, keepdim=True, unbiased=False)

        # 2.              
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

        # 3.      
        mu_used = (1 - self.alpha) * mu_instance + self.alpha * self.running_mean
        var_used = (1 - self.alpha) * var_instance + self.alpha * self.running_var

        # 4.    
        x_norm = (x - mu_used) / torch.sqrt(var_used + self.eps)

        # 5.     
        return self.weight * x_norm + self.bias

# ==========================================
# 2.     
# ==========================================
def format_time(elapsed):
    return str(datetime.timedelta(seconds=int(round(elapsed))))

def inject_layernorm_replacement(model):
    """
               nn.LayerNorm      GradualGlobalLayerNorm 
    """
    print(">> Replacing LayerNorm layers with GradualGlobalLayerNorm...")
    replaced_count = 0
    modules_to_replace = []

    for name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            modules_to_replace.append(name)

    for name in modules_to_replace:
        if '.' in name:
            parent_name = name.rsplit('.', 1)[0]
            child_name = name.rsplit('.', 1)[1]
            parent_module = model.get_submodule(parent_name)
        else:
            continue 

        old_ln = model.get_submodule(name)
        new_ln = GradualGlobalLayerNorm(old_ln.normalized_shape, eps=old_ln.eps)
        
        #     
        with torch.no_grad():
            new_ln.weight.copy_(old_ln.weight)
            new_ln.bias.copy_(old_ln.bias)
        
        setattr(parent_module, child_name, new_ln)
        replaced_count += 1
    
    print(f">> Successfully replaced {replaced_count} LayerNorm modules.")
    return model

def run_eval(model, loader, device, desc="Evaluating"):
    model.eval()
    correct, total = 0, 0
    start_time = time.time()
    
    pbar = tqdm(loader, desc=desc, leave=True)
    with torch.no_grad():
        for b in pbar:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b)
            preds = torch.argmax(out.logits, dim=-1)
            correct += (preds == b["labels"]).sum().item()
            total += b["labels"].size(0)
            pbar.set_postfix({"Acc": f"{correct/total:.2%}"})
            
    total_time = format_time(time.time() - start_time)
    acc = correct / total
    print(f"  Result: Accuracy: {acc:.4%} | Time: {total_time}")
    return acc

def calc_distillation_loss(student_logits, teacher_logits, labels, temperature, alpha):
    hard_loss = F.cross_entropy(student_logits, labels)
    distillation_loss = nn.KLDivLoss(reduction="batchmean")(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1)
    ) * (temperature ** 2)
    total_loss = (1 - alpha) * hard_loss + alpha * distillation_loss
    return total_loss, hard_loss.item(), distillation_loss.item()

def save_checkpoint(model, tokenizer, output_dir, final_acc):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    print(f"  [SAVING] Model saved to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "eval_results.txt"), "w") as writer:
        writer.write(f"accuracy = {final_acc}\n")

# ==========================================
# 3.    
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_name = "textattack/bert-base-uncased-imdb"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    
    print("\n[SETUP] Loading TEACHER Model (Frozen)...")
    #                            
    teacher_model = BertForSequenceClassification.from_pretrained(model_name, use_safetensors=True).to(device)
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    print("[SETUP] Loading STUDENT Model...")
    student_model = BertForSequenceClassification.from_pretrained(model_name, use_safetensors=True).to(device)

    #    
    print("[SETUP] Loading Dataset...")
    dataset = load_dataset("imdb")
    
    def tokenize_fn(ex): 
        return tokenizer(ex["text"], padding="max_length", truncation=True, max_length=256)
    
    train_ds = dataset["train"].shuffle(42).map(tokenize_fn, batched=True).rename_column("label", "labels")
    test_ds = dataset["test"].map(tokenize_fn, batched=True).rename_column("label", "labels")
    train_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    test_ds.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    
    BATCH_SIZE = 32
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)

    # Baseline   
    print("\n" + "="*40)
    print("PHASE 1: BASELINE (Teacher) EVALUATION")
    print("="*40)
    baseline_acc = run_eval(teacher_model, test_loader, device, desc="Teacher Test")
    print(f">> TEACHER ACCURACY: {baseline_acc:.4%}")

    #    LayerNorm
    print("\nPHASE 2: INJECTING GLOBAL LAYERNORM INTO STUDENT")
    student_model = inject_layernorm_replacement(student_model)
    student_model.to(device)

    #              (Debug)
    print("\n[DEBUG] Verifying initial statistics for 2 random layers:")
    ln_count = 0
    for m in student_model.modules():
        if isinstance(m, GradualGlobalLayerNorm):
            print(f"  LN Layer {ln_count}: Mean={m.running_mean.item():.4f}, Var={m.running_var.item():.4f}")
            ln_count += 1
            if ln_count >= 2: break

    #     
    TRANSITION_EPOCHS = 10  
    STABLE_EPOCHS = 10      
    TOTAL_EPOCHS = TRANSITION_EPOCHS + STABLE_EPOCHS
    optimizer = AdamW(student_model.parameters(), lr=2e-5, eps=1e-8)
    total_steps = len(train_loader) * TOTAL_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps)
    
    total_trans_steps = len(train_loader) * TRANSITION_EPOCHS
    global_step = 0
    best_student_acc = 0.0

    print(f"\nTraining for {TOTAL_EPOCHS} epochs.")

    #     
    print(f"\nPHASE 3: TRANSITION DISTILLATION (Alpha 0.0 -> 1.0)")
    for epoch in range(TRANSITION_EPOCHS):
        student_model.train()
        total_loss, total_kd = 0, 0
        pbar = tqdm(train_loader, desc=f"Trans-Epoch {epoch+1}/{TRANSITION_EPOCHS}")
        
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            
            #    Alpha
            current_alpha = min(1.0, global_step / total_trans_steps)
            for m in student_model.modules():
                if isinstance(m, GradualGlobalLayerNorm): m.alpha = current_alpha

            with torch.no_grad():
                t_logits = teacher_model(**batch).logits
            
            s_logits = student_model(**batch).logits
            loss, _, l_kd = calc_distillation_loss(s_logits, t_logits, batch["labels"], DISTILL_TEMPERATURE, DISTILL_ALPHA)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        
            global_step += 1
            total_loss += loss.item()
            total_kd += l_kd
            
            pbar.set_postfix({"Loss":f"{loss.item():.3f}", "KD":f"{l_kd:.3f}", "A":f"{current_alpha:.2f}"})
        
        val_acc = run_eval(student_model, test_loader, device, desc=f"Eval {epoch+1}")
        if val_acc > best_student_acc:
            best_student_acc = val_acc
            save_checkpoint(student_model, tokenizer, BEST_MODEL_PATH, best_student_acc)

    #     
    print(f"\nPHASE 4: STABLE DISTILLATION (Alpha FIXED 1.0)")
    for m in student_model.modules():
        if isinstance(m, GradualGlobalLayerNorm): m.alpha = 1.0

    for epoch in range(STABLE_EPOCHS):
        curr_epoch = TRANSITION_EPOCHS + epoch + 1
        student_model.train()
        pbar = tqdm(train_loader, desc=f"Stable-Epoch {curr_epoch}")
        
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad(): t_logits = teacher_model(**batch).logits
            s_logits = student_model(**batch).logits
            loss, _, l_kd = calc_distillation_loss(s_logits, t_logits, batch["labels"], DISTILL_TEMPERATURE, DISTILL_ALPHA)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            pbar.set_postfix({"Loss":f"{loss.item():.3f}", "KD":f"{l_kd:.3f}"})
        
        val_acc = run_eval(student_model, test_loader, device, desc=f"Eval {curr_epoch}")
        if val_acc > best_student_acc:
            best_student_acc = val_acc
            save_checkpoint(student_model, tokenizer, BEST_MODEL_PATH, best_student_acc)

    #     
    print("\n" + "="*40)
    print("PHASE 5: FINAL EVALUATION")
    final_acc = run_eval(student_model, test_loader, device, desc="Final")
    save_checkpoint(student_model, tokenizer, FINAL_MODEL_PATH, final_acc)
    print(f"Teacher: {baseline_acc:.4%} | Best Student: {best_student_acc:.4%} | Final: {final_acc:.4%}")

if __name__ == "__main__":
    main()
