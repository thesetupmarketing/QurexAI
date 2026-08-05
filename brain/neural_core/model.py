import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self._norm(x.float()).type_as(x) * self.weight

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # Reshape for complex multiplication
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.view(1, xq_.shape[1], 1, xq_.shape[-1])
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        # Adjust hidden dim to match parameter count of standard FFN
        hidden_dim = int(2 * hidden_dim / 3)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))

class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = dim // n_heads
        self.attn_dropout = dropout

        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, freqs_cis, mask, cache=None):
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        if cache is not None:
            k_cache, v_cache = cache
            xk = torch.cat([k_cache, xk], dim=1)
            xv = torch.cat([v_cache, xv], dim=1)
            new_cache = (xk, xv)
        else:
            new_cache = (xk, xv)

        keys = xk.repeat_interleave(self.n_rep, dim=2)
        values = xv.repeat_interleave(self.n_rep, dim=2)

        # Ensure contiguous memory for FlashAttention-2 (prevents slow Math fallback)
        xq = xq.transpose(1, 2).contiguous()
        keys = keys.transpose(1, 2).contiguous()
        values = values.transpose(1, 2).contiguous()

        # Use dropout only during training to prevent overfitting
        dp = self.attn_dropout if self.training else 0.0

        # FlashAttention-2 Kernel
        output = F.scaled_dot_product_attention(
            xq, keys, values,
            attn_mask=None,
            dropout_p=dp,
            is_causal=(seqlen > 1)
        )

        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.resid_dropout(self.wo(output)), new_cache

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads, dropout=dropout)
        self.feed_forward = SwiGLU(dim, hidden_dim, dropout=dropout)
        self.attention_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x, freqs_cis, mask, cache=None):
        h, new_cache = self.attention(self.attention_norm(x), freqs_cis, mask, cache)
        x = x + h
        x = x + self.feed_forward(self.ffn_norm(x))
        return x, new_cache

class QurexNeuralCore(nn.Module):
    """
    QurexAI Neural Core — Advanced Llama-3 Style Architecture.
    100% built from scratch with PyTorch.
    Features: RoPE, SwiGLU, RMSNorm, GQA, KV Caching, Dropout.
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 768,
        hidden_dim: int = 3072,
        num_layers: int = 12,
        nhead: int = 12,
        max_seq_len: int = 1024,
        dropout: float = 0.15,
        vision_dim: int = 768,  # Default to 768 for ViT-B/32 hidden dimension
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        self.tok_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.embed_dropout = nn.Dropout(dropout)
        
        # Grouped Query Attention (4 KV heads if nhead is at least 4)
        n_kv_heads = nhead // 2 if nhead >= 2 else nhead
        
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, hidden_dim, nhead, n_kv_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = RMSNorm(embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Vision Projector: maps CLIP visual features to the LLM's text embedding dimension
        self.vision_projector = nn.Linear(vision_dim, embed_dim, bias=False)

        # Weight tying is disabled to match the latest Llama-3 architectural standards

        # Precompute RoPE frequencies for a much longer context window (x8)
        # to accommodate 197 vision patches + prompt + long generation
        freqs_cis = precompute_freqs_cis(embed_dim // nhead, max_seq_len * 8)
        self.register_buffer("freqs_cis", freqs_cis)

        self._init_weights()

    def _init_weights(self):
        # Fix: Proper standard deviation for Transformer embeddings to prevent massive initial loss (213 -> 8)
        nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=0.02)
        for name, p in self.named_parameters():
            if p.dim() > 1 and "tok_embeddings" not in name:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor, image_features: torch.Tensor = None, start_pos: int = 0, caches=None, return_caches: bool = False):
        bsz, seqlen = x.shape
        h = self.tok_embeddings(x)
        h = self.embed_dropout(h)
        
        # ── VLM (Vision-Language) Feature Injection ──
        if image_features is not None:
            # Project vision features to text dimension: (bsz, num_patches, vision_dim) -> (bsz, num_patches, embed_dim)
            img_embeds = self.vision_projector(image_features)
            # Prepend vision embeddings to text embeddings
            h = torch.cat([img_embeds, h], dim=1)
            # Update sequence length
            seqlen = h.shape[1]
        
        # ── NEFTune (Noise Embedding Fine-Tuning) ──
        # Prevents rigid memorization by injecting microscopic noise
        if self.training:
            noise_alpha = 5.0
            dims = h.size(1) * h.size(2)
            noise = (torch.rand_like(h) * 2 - 1) * (noise_alpha / math.sqrt(dims))
            h = h + noise
        
        # Clamp start_pos to valid range to prevent out-of-bounds on freqs_cis
        max_pos = self.freqs_cis.shape[0]
        safe_start = min(start_pos, max_pos - seqlen)
        safe_start = max(safe_start, 0)
        freqs_cis = self.freqs_cis[safe_start : safe_start + seqlen]
        
        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=x.device)
            mask = torch.triu(mask, diagonal=1)

        new_caches = []
        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            
            # Gradient checkpointing during training — saves ~60% VRAM
            # by not storing intermediate activations (recomputes them in backward pass)
            # Disabled during inference (when using KV caches)
            if self.training and caches is None:
                # checkpoint requires a function that doesn't return tuples with None
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        out, _ = module(*inputs, None)
                        return out
                    return custom_forward
                
                h = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    h, freqs_cis, mask,
                    use_reentrant=False,
                )
                new_caches.append(None)
            else:
                h, new_cache = layer(h, freqs_cis, mask, cache)
                new_caches.append(new_cache)

        h = self.norm(h)
        logits = self.output(h)
        
        if return_caches:
            return logits, new_caches
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        image_features: torch.Tensor = None,
        max_new_tokens: int = 100,
        eos_id: int = 2,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_sequences: list = None,
    ) -> list[int]:
        self.eval()
        bsz, seqlen = input_ids.shape
        
        # Safety: clamp prompt length to what the model can handle
        max_prompt = self.max_seq_len
        if seqlen > max_prompt:
            input_ids = input_ids[:, -max_prompt:]
            seqlen = max_prompt
        
        # 1. Process prompt (and optional image), get KV cache
        logits, caches = self.forward(input_ids, image_features=image_features, return_caches=True)
        
        # Setup present_mask for repetition penalty
        present_mask = torch.zeros((1, self.vocab_size), dtype=torch.bool, device=input_ids.device)
        # We do NOT mark input_ids (prompt tokens) as present!
        # This prevents the model from hallucinating by being penalized for its own system prompt vocabulary.
        
        next_logits_first = logits[:, -1, :].clone()
        if repetition_penalty != 1.0:
            next_logits_first = torch.where(
                present_mask,
                torch.where(
                    next_logits_first > 0,
                    next_logits_first / repetition_penalty,
                    next_logits_first * repetition_penalty,
                ),
                next_logits_first
            )
            
        next_token = self._sample(next_logits_first, temperature, top_k, top_p)
        
        generated_ids = [next_token.item()]
        present_mask[0, next_token.item()] = True
        
        current_token = next_token
        num_patches = image_features.shape[1] if image_features is not None else 0
        start_pos = seqlen + num_patches
        
        # Pre-compute the max stop sequence length for the rolling buffer check
        max_stop_len = 0
        if stop_sequences:
            max_stop_len = max(len(seq) for seq in stop_sequences if seq)
        
        # 2. Fast generation loop with KV cache
        for _ in range(max_new_tokens - 1):
            if current_token.item() == eos_id:
                break
            
            # Safety: stop if we've exceeded the RoPE range
            if start_pos >= self.freqs_cis.shape[0] - 1:
                break
            
            # Check for stop sequences (multi-token patterns like <|im_end|>)
            if stop_sequences and len(generated_ids) >= 2:
                for stop_seq in stop_sequences:
                    if not stop_seq:
                        continue
                    seq_len = len(stop_seq)
                    if len(generated_ids) >= seq_len:
                        if generated_ids[-seq_len:] == stop_seq:
                            # Remove the stop sequence tokens from the output
                            generated_ids = generated_ids[:-seq_len]
                            return input_ids[0].tolist() + generated_ids
                
            logits, caches = self.forward(current_token, start_pos=start_pos, caches=caches, return_caches=True)
            next_logits = logits[:, -1, :].clone()
            
            # Repetition penalty
            if repetition_penalty != 1.0:
                next_logits = torch.where(
                    present_mask,
                    torch.where(
                        next_logits > 0,
                        next_logits / repetition_penalty,
                        next_logits * repetition_penalty,
                    ),
                    next_logits
                )
                
            current_token = self._sample(next_logits, temperature, top_k, top_p)
            generated_ids.append(current_token.item())
            present_mask[0, current_token.item()] = True
            start_pos += 1
            
        return input_ids[0].tolist() + generated_ids

    def _sample(self, logits, temperature, top_k, top_p):
        logits = logits / max(temperature, 1e-8)
        
        if top_k > 0:
            topk_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = torch.where(logits < topk_vals[:, -1:], float('-inf'), logits)
            
        if top_p > 0.0 and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, sorted_indices, sorted_indices_to_remove)
            logits = torch.where(indices_to_remove, float('-inf'), logits)
            
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

def save_model(model: QurexNeuralCore, filepath: str):
    torch.save(model.state_dict(), filepath)

def load_model(
    filepath: str,
    vocab_size: int,
    embed_dim: int = 768,
    hidden_dim: int = 3072,
    num_layers: int = 12,
    nhead: int = 12,
    max_seq_len: int = 1024,
    dropout: float = 0.0,
    vision_dim: int = 768,
) -> QurexNeuralCore:
    # Use dropout=0.0 at inference — dropout is only needed during training
    model = QurexNeuralCore(vocab_size, embed_dim, hidden_dim, num_layers, nhead, max_seq_len, dropout=dropout, vision_dim=vision_dim)
    state = torch.load(filepath, map_location="cpu", weights_only=True)
    # strict=False because architecture may have changed (added dropout layers etc.)
    if "freqs_cis" in state and state["freqs_cis"].shape != model.freqs_cis.shape:
        del state["freqs_cis"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model
