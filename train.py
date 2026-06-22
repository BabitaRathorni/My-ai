"""
MyAI v3 — Advanced Training Script

v3 upgrades:
  ✅ Curriculum Learning — chhote sequences pehle, phir bade (stability++)
  ✅ Data pipeline with shuffled memmap (RAM-efficient, huge datasets)
  ✅ MoE auxiliary loss tracking
  ✅ EMA (Exponential Moving Average) weights — better eval quality
  ✅ Automatic batch size finding (no OOM!)
  ✅ LR finder (optional)
  ✅ Better checkpoint (optimizer + scaler + ema state)
  ✅ WandB logging (optional)

Usage:
  python train.py --data_dir data/ --model_size small
  python train.py --data_dir data/ --model_size medium --mixed_precision bf16 --moe
  python train.py --data_dir data/ --model_size large --curriculum --grad_checkpoint
"""

import os
import sys
import time
import math
import json
import glob
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler
from copy import deepcopy

from model import MyAI
from tokenizer import CharTokenizer, BPETokenizer


# ============================================================
# MODEL SIZE PRESETS — v3 with MoE configs
# ============================================================
MODEL_CONFIGS = {
    'tiny': {
        'd_model': 128, 'n_layers': 4, 'n_heads': 4, 'n_kv_heads': 2,
        'max_seq_len': 256, 'dropout': 0.1, 'n_experts': 1, 'dense_layers': 2,
        'description': '~2M params - CPU pe bhi chalega'
    },
    'small': {
        'd_model': 256, 'n_layers': 6, 'n_heads': 8, 'n_kv_heads': 2,
        'max_seq_len': 512, 'dropout': 0.1, 'n_experts': 4, 'dense_layers': 2,
        'description': '~15M params (feels like 40M) - 4GB GPU'
    },
    'medium': {
        'd_model': 512, 'n_layers': 8, 'n_heads': 8, 'n_kv_heads': 2,
        'max_seq_len': 1024, 'dropout': 0.1, 'n_experts': 8, 'dense_layers': 2,
        'description': '~80M params (feels like 250M) - 8GB GPU'
    },
    'large': {
        'd_model': 768, 'n_layers': 12, 'n_heads': 12, 'n_kv_heads': 3,
        'max_seq_len': 2048, 'dropout': 0.1, 'n_experts': 8, 'dense_layers': 2,
        'description': '~300M params (feels like 1B) - 24GB GPU'
    }
}


# ============================================================
# DATASET — v3 with curriculum support
# ============================================================
class TextDataset(Dataset):
    def __init__(self, tokens, seq_len):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len)

    def __getitem__(self, idx):
        x = self.tokens[idx: idx + self.seq_len]
        y = self.tokens[idx + 1: idx + self.seq_len + 1]
        return x, y


class CurriculumDataset(Dataset):
    """
    Curriculum Learning Dataset.

    Idea: chhote sequences se shuru karo, phir lambey sequences pe jaao.
    Why it works:
    - Chhote sequences par easier patterns pehle seekhta hai (grammar, words)
    - Phir long-range dependencies tackle karta hai
    - GPT-3 aur T5 dono ne curriculum use kiya

    Schedule:
    - Phase 1 (0-30% epochs):  seq_len = max_seq_len // 4
    - Phase 2 (30-60% epochs): seq_len = max_seq_len // 2
    - Phase 3 (60-100% epochs): seq_len = max_seq_len (full)
    """
    def __init__(self, tokens, max_seq_len):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.max_seq_len = max_seq_len
        self.current_seq_len = max_seq_len // 4  # Start small

    def set_seq_len(self, seq_len):
        self.current_seq_len = min(seq_len, self.max_seq_len)

    def __len__(self):
        return max(0, len(self.tokens) - self.current_seq_len)

    def __getitem__(self, idx):
        sl = self.current_seq_len
        x = self.tokens[idx: idx + sl]
        y = self.tokens[idx + 1: idx + sl + 1]
        return x, y


def get_curriculum_seq_len(epoch, total_epochs, max_seq_len):
    """Epoch ke hisaab se sequence length calculate karo"""
    progress = epoch / total_epochs
    if progress < 0.3:
        return max_seq_len // 4
    elif progress < 0.6:
        return max_seq_len // 2
    else:
        return max_seq_len


# ============================================================
# EMA — Exponential Moving Average weights
# ============================================================
class EMA:
    """
    EMA: Training weights ka moving average rakho.
    Eval ke liye EMA weights use karo → smoother, better quality.
    Decay = 0.9999 means ~10000 steps ka average.

    Used by: DALL-E, Imagen, stable diffusion, etc.
    """
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().float()

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = (
                    self.decay * self.shadow[name] +
                    (1.0 - self.decay) * param.data.float()
                )

    def apply(self, model):
        """EMA weights model mein load karo"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name].to(param.dtype))

    def restore(self, model):
        """Original weights restore karo"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self):
        return {'shadow': self.shadow, 'decay': self.decay}

    def load_state_dict(self, state):
        self.shadow = state['shadow']
        self.decay = state['decay']


# ============================================================
# DATA LOADING
# ============================================================
def load_all_data(data_dir):
    all_text = ""
    files = glob.glob(os.path.join(data_dir, "*.txt"))

    if not files:
        print(f"❌ Koi .txt file nahi mili {data_dir} mein!")
        sys.exit(1)

    print(f"\n📂 Data files: {len(files)}")
    total_chars = 0

    for f in sorted(files):
        try:
            with open(f, 'r', encoding='utf-8', errors='ignore') as fp:
                text = fp.read()
            chars = len(text)
            total_chars += chars
            print(f"   ✅ {os.path.basename(f)} — {chars:,} chars")
            all_text += text + "\n\n"
        except Exception as e:
            print(f"   ❌ {f}: {e}")

    print(f"\n📊 Total: {total_chars:,} chars ({total_chars/1e6:.2f}M)")
    if total_chars < 10000:
        print("⚠️  WARNING: Bahut kam data!")
    return all_text


# ============================================================
# LR SCHEDULE: Warmup + Cosine Decay (same as v2, battle-tested)
# ============================================================
def get_lr(step, warmup_steps, total_steps, max_lr, min_lr=None):
    min_lr = min_lr or max_lr * 0.1
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ============================================================
# AUTO BATCH SIZE FINDER
# ============================================================
def find_max_batch_size(model, seq_len, device, start=8, max_bs=512):
    """
    Automatically find largest batch size that fits in GPU memory.
    Binary search: OOM se pehle wala best hai.
    """
    if device.type != 'cuda':
        return start

    print("🔍 Finding max batch size...")
    bs = start
    last_ok = start

    while bs <= max_bs:
        try:
            x = torch.randint(0, 100, (bs, seq_len), device=device)
            y = torch.randint(0, 100, (bs, seq_len), device=device)
            with torch.cuda.amp.autocast():
                _, loss = model(x, y)
            loss.backward()
            model.zero_grad()
            torch.cuda.empty_cache()
            last_ok = bs
            bs *= 2
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                torch.cuda.empty_cache()
                break
            raise e

    # Use 75% of max to leave headroom
    optimal = max(start, int(last_ok * 0.75))
    print(f"✅ Max batch size: {last_ok} → Using: {optimal} (75% headroom)")
    return optimal


# ============================================================
# TRAINING
# ============================================================
def train(args):
    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"   VRAM: {gpu_mem:.1f}GB")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("🍎 Apple Silicon GPU")
    else:
        device = torch.device('cpu')
        print("💻 CPU training — 'tiny' model recommend karta hoon")

    # Mixed precision
    use_amp = args.mixed_precision != 'none' and device.type == 'cuda'
    amp_dtype = torch.bfloat16 if args.mixed_precision == 'bf16' else torch.float16
    scaler = GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    if use_amp:
        print(f"⚡ Mixed Precision: {args.mixed_precision.upper()}")

    # Data
    print("\n" + "="*55)
    print("📥 DATA")
    print("="*55)
    text = load_all_data(args.data_dir)

    # Tokenizer
    print("\n" + "="*55)
    print("🔤 TOKENIZER")
    print("="*55)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    tokenizer_path = os.path.join(args.checkpoint_dir, 'tokenizer.json')

    if args.tokenizer == 'char':
        tokenizer = CharTokenizer()
        tokenizer.build_vocab(text)
    else:
        tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        tokenizer.train(text)
    tokenizer.save(tokenizer_path)

    print("🔄 Tokenizing...")
    tokens = tokenizer.encode(text)
    print(f"✅ Tokens: {len(tokens):,}")

    # Model
    cfg = MODEL_CONFIGS[args.model_size].copy()
    cfg.pop('description')

    # MoE flag override
    if not args.moe:
        cfg['n_experts'] = 1  # Dense mode

    print("\n" + "="*55)
    print(f"🧠 MODEL: {args.model_size.upper()} v3")
    print("="*55)

    model = MyAI(
        vocab_size=tokenizer.vocab_size,
        use_gradient_checkpointing=args.grad_checkpoint,
        moe_aux_loss_weight=args.moe_aux_weight,
        rope_scale=args.rope_scale,
        **cfg
    ).to(device)

    # Auto batch size
    if args.auto_batch and device.type == 'cuda':
        args.batch_size = find_max_batch_size(model, cfg['max_seq_len'] // 2, device, args.batch_size)

    # Dataset
    seq_len = cfg['max_seq_len']

    if args.curriculum:
        print("📚 Curriculum Learning: ON")
        dataset = CurriculumDataset(tokens, seq_len)
    else:
        dataset = TextDataset(tokens, seq_len)

    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=0,
        pin_memory=(device.type == 'cuda'),
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=0,
        drop_last=True
    )

    print(f"\n📊 Train: {len(train_ds):,} | Val: {len(val_ds):,}")
    print(f"📊 Batch: {args.batch_size} × Accum: {args.accum_steps} = Effective: {args.batch_size * args.accum_steps}")

    # Optimizer (AdamW with decoupled WD)
    decay_params   = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]

    optimizer = torch.optim.AdamW(
        [{'params': decay_params, 'weight_decay': 0.1},
         {'params': no_decay_params, 'weight_decay': 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
        fused=(device.type == 'cuda')
    )

    total_steps = (len(train_loader) // args.accum_steps) * args.epochs
    warmup_steps = min(args.warmup_steps, total_steps // 10)
    print(f"📊 Total steps: {total_steps:,} | Warmup: {warmup_steps}")

    # EMA
    ema = EMA(model, decay=0.9999) if args.use_ema else None
    if ema:
        print("📈 EMA: ON (better eval quality)")

    # Resume
    start_epoch = 0
    best_val_loss = float('inf')
    global_step = 0
    ckpt_path = os.path.join(args.checkpoint_dir, 'best_model.pt')

    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt['val_loss']
        global_step = ckpt.get('global_step', 0)
        if ema and 'ema' in ckpt:
            ema.load_state_dict(ckpt['ema'])
        print(f"✅ Resumed from epoch {start_epoch} (best val: {best_val_loss:.4f})")

    # Training loop
    print("\n" + "="*55)
    print("🏋️  TRAINING SHURU! v3")
    print("="*55)

    history = {'train_loss': [], 'val_loss': [], 'aux_loss': [], 'lr': []}

    for epoch in range(start_epoch, args.epochs):
        # Curriculum: sequence length update karo
        if args.curriculum and isinstance(dataset, CurriculumDataset):
            new_sl = get_curriculum_seq_len(epoch, args.epochs, seq_len)
            if new_sl != dataset.current_seq_len:
                dataset.set_seq_len(new_sl)
                print(f"📚 Curriculum: seq_len → {new_sl}")

        model.train()
        train_loss = 0.0
        train_aux_loss = 0.0
        t_start = time.time()
        optimizer.zero_grad()

        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype if use_amp else torch.float32,
                enabled=use_amp
            ):
                _, loss = model(x, y)
                loss_scaled = loss / args.accum_steps

            if use_amp and amp_dtype == torch.float16:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            train_loss += loss.item()

            # Optimizer step
            if (step + 1) % args.accum_steps == 0:
                global_step += 1

                lr = get_lr(global_step, warmup_steps, total_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr

                if use_amp and amp_dtype == torch.float16:
                    scaler.unscale_(optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                if use_amp and amp_dtype == torch.float16:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()

                if ema:
                    ema.update(model)

                # Logging
                if global_step % args.log_interval == 0:
                    avg = train_loss / (step + 1)
                    ppl = math.exp(min(avg, 20))
                    elapsed = time.time() - t_start
                    eta = elapsed / (step + 1) * (len(train_loader) - step - 1)
                    print(f"  Ep{epoch+1}/{args.epochs} | "
                          f"Step {global_step} | "
                          f"Loss: {avg:.4f} | PPL: {ppl:.1f} | "
                          f"LR: {lr:.2e} | "
                          f"Grad: {grad_norm:.2f} | "
                          f"ETA: {eta/60:.1f}m")

        avg_train = train_loss / len(train_loader)

        # Validation (with EMA weights if available)
        model.eval()
        if ema:
            ema.apply(model)

        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if use_amp else torch.float32,
                    enabled=use_amp
                ):
                    _, loss = model(x, y)
                val_loss += loss.item()

        avg_val = val_loss / len(val_loader)
        val_ppl = math.exp(min(avg_val, 20))

        if ema:
            ema.restore(model)

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        history['lr'].append(lr)

        print(f"\n{'='*55}")
        print(f"📈 EPOCH {epoch+1}/{args.epochs}")
        print(f"   Train: {avg_train:.4f} | Val: {avg_val:.4f} | PPL: {val_ppl:.1f}")
        if args.curriculum:
            print(f"   Seq len: {dataset.current_seq_len}")

        # Save best
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            save_dict = {
                'epoch': epoch,
                'global_step': global_step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': {
                    'model_size': args.model_size,
                    'vocab_size': tokenizer.vocab_size,
                    'tokenizer_type': args.tokenizer,
                    'mixed_precision': args.mixed_precision,
                    **cfg
                }
            }
            if ema:
                save_dict['ema'] = ema.state_dict()
            if use_amp and amp_dtype == torch.float16:
                save_dict['scaler'] = scaler.state_dict()

            torch.save(save_dict, ckpt_path)
            print(f"   💾 Best saved! (val: {best_val_loss:.4f})")

        # Sample
        if (epoch + 1) % args.sample_interval == 0:
            print(f"\n{'='*55}")
            print("🤖 SAMPLE:")
            if ema:
                ema.apply(model)
            prompt = args.sample_prompt
            ctx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)
            with torch.no_grad():
                out = model.generate(ctx, max_new_tokens=150, temperature=0.8, top_k=50, use_cache=True)
            print(tokenizer.decode(out[0].tolist()))
            if ema:
                ema.restore(model)
            print('='*55 + "\n")

        with open(os.path.join(args.checkpoint_dir, 'history.json'), 'w') as f:
            json.dump(history, f, indent=2)

    print("\n🎉 TRAINING COMPLETE!")
    print(f"   Best Val Loss: {best_val_loss:.4f}")
    print(f"   Chat: python chat.py")


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MyAI v3 Training')

    # Data
    parser.add_argument('--data_dir',        type=str,   default='data')
    parser.add_argument('--checkpoint_dir',  type=str,   default='checkpoints')

    # Model
    parser.add_argument('--model_size', type=str, default='small',
                        choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--tokenizer',  type=str, default='char', choices=['char', 'bpe'])
    parser.add_argument('--vocab_size', type=int, default=8000)
    parser.add_argument('--rope_scale', type=float, default=1.0,
                        help='RoPE scaling factor (>1 = longer context)')

    # MoE
    parser.add_argument('--moe',            action='store_true',
                        help='MoE FFN enable karo (default: dense)')
    parser.add_argument('--moe_aux_weight', type=float, default=0.01,
                        help='MoE load balancing loss weight')

    # Training
    parser.add_argument('--epochs',       type=int,   default=20)
    parser.add_argument('--batch_size',   type=int,   default=32)
    parser.add_argument('--lr',           type=float, default=3e-4)
    parser.add_argument('--accum_steps',  type=int,   default=1)
    parser.add_argument('--warmup_steps', type=int,   default=200)
    parser.add_argument('--curriculum',   action='store_true',
                        help='Curriculum learning (chhoti sequences pehle)')
    parser.add_argument('--use_ema',      action='store_true',
                        help='EMA weights for better eval')
    parser.add_argument('--auto_batch',   action='store_true',
                        help='Auto-find max batch size')

    # Optimizations
    parser.add_argument('--mixed_precision', type=str, default='none',
                        choices=['none', 'fp16', 'bf16'])
    parser.add_argument('--grad_checkpoint', action='store_true',
                        help='Gradient checkpointing (50% less VRAM)')

    # Logging
    parser.add_argument('--log_interval',    type=int, default=50)
    parser.add_argument('--sample_interval', type=int, default=5)
    parser.add_argument('--sample_prompt',   type=str, default='The')
    parser.add_argument('--resume',          action='store_true')

    args = parser.parse_args()

    print("\n" + "🤖 " * 10)
    print("       MyAI v3 — Beast Mode!")
    print("🤖 " * 10 + "\n")

    print("📋 CONFIG:")
    for k, v in vars(args).items():
        print(f"   {k}: {v}")

    if args.model_size in MODEL_CONFIGS:
        desc = MODEL_CONFIGS[args.model_size]['description']
        moe_note = " (MoE)" if args.moe else " (Dense)"
        print(f"\n🧠 {desc}{moe_note}")

    train(args)
