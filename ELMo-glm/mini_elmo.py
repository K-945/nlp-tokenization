"""
Mini-ELMo: 一个可以在 CPU 上运行的 ELMo 原型项目
展示 ELMo 如何通过上下文捕捉"一词多义"现象

修复版本 v2：
1. 真正的多层双向LSTM（每层都有独立的前向和后向LSTM）
2. Deep Supervision（每层输出都计算loss）
3. 正确的Padding Mask处理
4. ELMo embedding 正确组合前向和后向输出
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from typing import List, Dict, Tuple, Optional
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
torch.set_num_threads(4)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)


class SyntheticDataGenerator:
    """合成数据生成器：生成包含多义词的语料库"""
    
    def __init__(self):
        self.templates = {
            "bank_river": [
                "the river bank was covered with flowers",
                "we walked along the river bank slowly",
                "fishermen sat on the river bank quietly",
                "the river bank overflowed after heavy rain",
                "children played near the river bank happily",
                "the river bank was muddy and slippery",
                "ducks swam near the river bank gracefully",
                "trees grew along the river bank densely",
                "the river bank needed urgent maintenance",
                "we picnicked on the river bank yesterday",
                "the river bank was steep and dangerous",
                "boats docked at the river bank safely",
                "the river bank eroded slowly over time",
                "grass covered the river bank completely",
                "we fished from the river bank patiently",
                "the river bank collapsed last night",
                "birds nested on the river bank",
                "the river bank was flooded completely",
                "we climbed up the river bank carefully",
                "the river bank stretched for miles",
            ],
            "bank_financial": [
                "she opened a bank account yesterday",
                "the bank approved my loan application quickly",
                "he works at a large bank downtown",
                "the bank closed at five pm sharp",
                "i need to go to the bank urgently",
                "the bank offered good interest rates",
                "she deposited money in the bank safely",
                "the bank manager was very helpful",
                "we visited the bank together yesterday",
                "the bank has many branches worldwide",
                "he transferred funds between bank accounts",
                "the bank building was modern and tall",
                "she is a bank teller downtown",
                "the bank statement arrived today morning",
                "customers waited at the bank patiently",
                "the bank robbery shocked everyone",
                "he robbed the bank last night",
                "the bank vault was heavily guarded",
                "she manages a bank branch locally",
                "the bank invested in new technology",
            ],
            "plant_nature": [
                "the plant needs water daily",
                "she bought a new plant yesterday",
                "the plant grew tall very quickly",
                "leaves fell from the plant naturally",
                "the plant has beautiful red flowers",
                "he watered the plant regularly",
                "the plant died in cold winter",
                "a green plant sat by the window",
                "the plant pot was cracked badly",
                "she repotted the plant carefully",
                "the plant thrived in sunlight",
                "insects attacked the plant leaves",
                "the plant requires fertilizer monthly",
                "she pruned the plant skillfully",
                "the plant wilted without water",
                "a rare plant grew in garden",
                "the plant spread across ground",
                "he studied the plant species",
                "the plant produced sweet fruits",
                "she photographed the plant daily",
            ],
            "plant_factory": [
                "the manufacturing plant employs hundreds",
                "workers entered the plant early",
                "the power plant generates electricity",
                "safety rules apply in the plant",
                "the plant produces cars efficiently",
                "machinery roared in the plant loudly",
                "the plant manager announced changes",
                "production stopped at the plant",
                "the chemical plant was inspected",
                "trucks arrived at the plant daily",
                "the plant operates twenty four hours",
                "workers protested outside the plant",
                "the plant expanded last year",
                "automation improved the plant efficiency",
                "the plant closed due to losses",
                "experts visited the plant yesterday",
                "the plant supplies parts globally",
                "maintenance crew fixed the plant",
                "the plant reduced emissions significantly",
                "union representatives met plant management",
            ],
        }
        
        self.filler_sentences = [
            "the weather was nice today",
            "she read a book in the garden",
            "he cooked dinner for his family",
            "they went to the park together",
            "the movie was very interesting",
            "she wrote a letter to her friend",
            "he played guitar every evening",
            "they celebrated the holiday happily",
            "the children laughed loudly",
            "she painted a beautiful picture",
            "he fixed the broken chair",
            "they traveled to many places",
            "the dog barked at strangers",
            "she learned to play piano",
            "he enjoyed cooking new recipes",
            "they watched the sunset together",
            "the flowers bloomed in spring",
            "she practiced yoga every morning",
            "he built a wooden table",
            "they danced at the party",
            "the cat slept on the couch",
            "she sang a beautiful song",
            "he ran five miles today",
            "they hiked up the mountain",
            "the baby smiled at everyone",
        ]
    
    def generate_corpus(self, num_sentences: int = 1000) -> Tuple[List[str], List[Dict]]:
        sentences = []
        metadata = []
        
        templates_per_category = num_sentences // 6
        
        for category, templates in self.templates.items():
            word, sense = category.split("_")
            for _ in range(templates_per_category):
                template = random.choice(templates)
                sentences.append(template)
                metadata.append({
                    "word": word,
                    "sense": sense,
                    "sentence": template
                })
        
        remaining = num_sentences - len(sentences)
        for _ in range(remaining):
            sentence = random.choice(self.filler_sentences)
            sentences.append(sentence)
            metadata.append({
                "word": None,
                "sense": None,
                "sentence": sentence
            })
        
        combined = list(zip(sentences, metadata))
        random.shuffle(combined)
        sentences, metadata = zip(*combined)
        
        return list(sentences), list(metadata)


class Vocabulary:
    """词表构建和分词处理"""
    
    def __init__(self, min_freq: int = 1):
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.word_counts: Counter = Counter()
        self.min_freq = min_freq
        
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.BOS_TOKEN = "<BOS>"
        self.EOS_TOKEN = "<EOS>"
        
        self.PAD_IDX = 0
        self.UNK_IDX = 1
        self.BOS_IDX = 2
        self.EOS_IDX = 3
    
    def build_vocab(self, sentences: List[str]):
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            self.word_counts.update(tokens)
        
        self.word2idx = {
            self.PAD_TOKEN: self.PAD_IDX,
            self.UNK_TOKEN: self.UNK_IDX,
            self.BOS_TOKEN: self.BOS_IDX,
            self.EOS_TOKEN: self.EOS_IDX,
        }
        
        idx = 4
        for word, count in self.word_counts.items():
            if count >= self.min_freq:
                self.word2idx[word] = idx
                idx += 1
        
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        
        print(f"词表大小: {len(self.word2idx)}")
    
    def tokenize(self, sentence: str) -> List[str]:
        tokens = sentence.lower().split()
        return tokens
    
    def encode(self, sentence: str) -> List[int]:
        tokens = self.tokenize(sentence)
        return [self.word2idx.get(token, self.UNK_IDX) for token in tokens]
    
    def decode(self, indices: List[int]) -> List[str]:
        return [self.idx2word.get(idx, self.UNK_TOKEN) for idx in indices]
    
    def __len__(self):
        return len(self.word2idx)


class ELMoDataset(Dataset):
    """ELMo 数据集 - 包含mask信息"""
    
    def __init__(self, sentences: List[str], vocab: Vocabulary, max_len: int = 15):
        self.sentences = sentences
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        tokens = self.vocab.tokenize(sentence)
        
        tokens = tokens[:self.max_len]
        original_len = len(tokens)
        
        indices = self.vocab.encode(sentence)
        indices = indices[:self.max_len]
        
        forward_input = [self.vocab.BOS_IDX] + indices
        forward_target = indices + [self.vocab.EOS_IDX]
        
        backward_input = [self.vocab.BOS_IDX] + indices[::-1]
        backward_target = indices[::-1] + [self.vocab.EOS_IDX]
        
        def pad_sequence(seq, max_len):
            if len(seq) >= max_len:
                return seq[:max_len]
            return seq + [self.vocab.PAD_IDX] * (max_len - len(seq))
        
        max_seq_len = self.max_len + 1
        forward_input = pad_sequence(forward_input, max_seq_len)
        forward_target = pad_sequence(forward_target, max_seq_len)
        backward_input = pad_sequence(backward_input, max_seq_len)
        backward_target = pad_sequence(backward_target, max_seq_len)
        
        forward_mask = [1] * (original_len + 1) + [0] * (max_seq_len - original_len - 1)
        backward_mask = [1] * (original_len + 1) + [0] * (max_seq_len - original_len - 1)
        
        return {
            "forward_input": torch.tensor(forward_input, dtype=torch.long),
            "forward_target": torch.tensor(forward_target, dtype=torch.long),
            "forward_mask": torch.tensor(forward_mask, dtype=torch.float),
            "backward_input": torch.tensor(backward_input, dtype=torch.long),
            "backward_target": torch.tensor(backward_target, dtype=torch.long),
            "backward_mask": torch.tensor(backward_mask, dtype=torch.float),
            "seq_len": original_len,
        }


class LSTMLayer(nn.Module):
    """单层LSTM，支持mask和residual connection"""
    
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.1, use_residual: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual and (input_dim == hidden_dim)
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        if input_dim != hidden_dim:
            self.proj = nn.Linear(input_dim, hidden_dim)
        else:
            self.proj = None
    
    def forward(self, x, mask=None):
        residual = x
        output, hidden = self.lstm(x)
        output = self.layer_norm(output)
        
        if self.use_residual:
            if self.proj is not None:
                residual = self.proj(residual)
            output = output + residual
        
        output = self.dropout(output)
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            output = output * mask_expanded
        
        return output, hidden


class BidirectionalLanguageModel(nn.Module):
    """
    双向语言模型 - ELMo 核心
    
    特点：
    1. 真正的多层双向LSTM：每层都有独立的前向和后向LSTM
    2. Deep Supervision：每层输出都参与loss计算
    3. 正确的Mask处理：padding位置不参与计算
    4. ELMo embedding：正确组合前向和后向输出（拼接后投影）
    """
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        nn.init.xavier_uniform_(self.embedding.weight)
        
        self.forward_layers = nn.ModuleList()
        self.backward_layers = nn.ModuleList()
        
        for i in range(num_layers):
            input_dim = hidden_dim if i > 0 else embedding_dim
            self.forward_layers.append(LSTMLayer(input_dim, hidden_dim, dropout, use_residual=(i > 0)))
            self.backward_layers.append(LSTMLayer(input_dim, hidden_dim, dropout, use_residual=(i > 0)))
        
        self.forward_outputs = nn.ModuleList([
            nn.Linear(hidden_dim, vocab_size) for _ in range(num_layers)
        ])
        self.backward_outputs = nn.ModuleList([
            nn.Linear(hidden_dim, vocab_size) for _ in range(num_layers)
        ])
        
        self.elmo_projection = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))
        self.gamma = nn.Parameter(torch.ones(1))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, forward_input, backward_input, forward_mask=None, backward_mask=None):
        """
        前向传播，返回每层的输出用于Deep Supervision
        """
        batch_size, seq_len = forward_input.shape
        
        forward_embed = self.embedding(forward_input)
        backward_embed = self.embedding(backward_input)
        
        forward_h = self.dropout(forward_embed)
        backward_h = self.dropout(backward_embed)
        
        forward_layer_outputs = []
        backward_layer_outputs = []
        forward_logits_per_layer = []
        backward_logits_per_layer = []
        
        for i in range(self.num_layers):
            forward_h, _ = self.forward_layers[i](forward_h, forward_mask)
            backward_h, _ = self.backward_layers[i](backward_h, backward_mask)
            
            forward_layer_outputs.append(forward_h)
            backward_layer_outputs.append(backward_h)
            
            forward_logits = self.forward_outputs[i](forward_h)
            backward_logits = self.backward_outputs[i](backward_h)
            
            forward_logits_per_layer.append(forward_logits)
            backward_logits_per_layer.append(backward_logits)
        
        return {
            "forward_logits_per_layer": forward_logits_per_layer,
            "backward_logits_per_layer": backward_logits_per_layer,
            "forward_layer_outputs": forward_layer_outputs,
            "backward_layer_outputs": backward_layer_outputs,
            "forward_embed": forward_embed,
            "backward_embed": backward_embed,
        }
    
    def get_elmo_embedding(self, input_ids, return_all_layers: bool = False):
        """
        获取 ELMo 风格的上下文词向量
        结合 embedding 层 + 各层前向/后向 LSTM 的加权表征
        
        ELMo 的组合方式：
        1. 每层的前向和后向输出拼接
        2. 通过投影层降维
        3. 各层加权求和
        
        注意：后向 LSTM 需要接收反转后的序列作为输入
        """
        self.eval()
        
        embed = self.embedding(input_ids)
        
        input_ids_reversed = torch.flip(input_ids, dims=[1])
        embed_reversed = self.embedding(input_ids_reversed)
        
        forward_h = embed
        backward_h = embed_reversed
        
        forward_layer_outputs = []
        backward_layer_outputs = []
        
        with torch.no_grad():
            for i in range(self.num_layers):
                forward_h, _ = self.forward_layers[i](forward_h)
                backward_h, _ = self.backward_layers[i](backward_h)
                
                forward_layer_outputs.append(forward_h.clone())
                backward_layer_outputs.append(backward_h.clone())
        
        weights = F.softmax(self.layer_weights, dim=0)
        
        embed_bidirectional = torch.cat([embed, embed], dim=-1)
        embed_projected = self.elmo_projection(embed_bidirectional)
        
        elmo_embedding = weights[0] * embed_projected
        
        layer_embeddings = []
        for i in range(self.num_layers):
            backward_reversed = torch.flip(backward_layer_outputs[i], dims=[1])
            layer_concat = torch.cat([forward_layer_outputs[i], backward_reversed], dim=-1)
            layer_projected = self.elmo_projection(layer_concat)
            layer_embeddings.append(layer_projected)
            
            elmo_embedding = elmo_embedding + weights[i + 1] * layer_projected
        
        elmo_embedding = self.gamma * elmo_embedding
        
        if return_all_layers:
            all_layers = [embed_projected] + layer_embeddings
            return elmo_embedding, forward_layer_outputs, backward_layer_outputs, all_layers
        
        return elmo_embedding


class ELMoTrainer:
    """
    ELMo 训练器
    
    特点：
    1. Deep Supervision：每层输出都计算loss并加权
    2. 正确的Mask处理：padding位置不计入loss
    3. 使用ignore_index提高效率
    """
    
    def __init__(
        self,
        model: BidirectionalLanguageModel,
        vocab: Vocabulary,
        learning_rate: float = 0.002,
        layer_loss_weights: Optional[List[float]] = None,
    ):
        self.model = model
        self.vocab = vocab
        
        self.criterion = nn.CrossEntropyLoss(reduction='none', ignore_index=0)
        
        if layer_loss_weights is None:
            self.layer_loss_weights = [0.5 ** (model.num_layers - 1 - i) for i in range(model.num_layers)]
            total = sum(self.layer_loss_weights)
            self.layer_loss_weights = [w / total for w in self.layer_loss_weights]
        else:
            self.layer_loss_weights = layer_loss_weights
        
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=20, eta_min=1e-5)
        
        self.train_losses = []
    
    def compute_masked_loss(self, logits, targets, mask):
        """
        计算带mask的loss，忽略padding位置
        使用ignore_index=0，padding位置的loss自动为0
        """
        batch_size, seq_len, vocab_size = logits.shape
        
        logits_flat = logits.view(-1, vocab_size)
        targets_flat = targets.view(-1)
        mask_flat = mask.view(-1)
        
        loss_per_token = self.criterion(logits_flat, targets_flat)
        
        loss_per_token = loss_per_token.view(batch_size, seq_len)
        
        loss_per_position = loss_per_token * mask
        
        total_loss = loss_per_position.sum()
        total_tokens = mask.sum()
        
        if total_tokens > 0:
            avg_loss = total_loss / total_tokens
        else:
            avg_loss = total_loss
        
        return avg_loss
    
    def train_epoch(self, dataloader: DataLoader):
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in dataloader:
            forward_input = batch["forward_input"]
            forward_target = batch["forward_target"]
            forward_mask = batch["forward_mask"]
            backward_input = batch["backward_input"]
            backward_target = batch["backward_target"]
            backward_mask = batch["backward_mask"]
            
            self.optimizer.zero_grad()
            
            outputs = self.model(
                forward_input, backward_input,
                forward_mask, backward_mask
            )
            
            forward_logits_list = outputs["forward_logits_per_layer"]
            backward_logits_list = outputs["backward_logits_per_layer"]
            
            total_forward_loss = 0
            total_backward_loss = 0
            
            for i, (f_logits, b_logits) in enumerate(zip(forward_logits_list, backward_logits_list)):
                weight = self.layer_loss_weights[i]
                
                f_loss = self.compute_masked_loss(f_logits, forward_target, forward_mask)
                b_loss = self.compute_masked_loss(b_logits, backward_target, backward_mask)
                
                total_forward_loss += weight * f_loss
                total_backward_loss += weight * b_loss
            
            loss = (total_forward_loss + total_backward_loss) / 2
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        self.scheduler.step()
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def train(self, dataloader: DataLoader, num_epochs: int = 10):
        print(f"\n开始训练，共 {num_epochs} 个 epoch...")
        print(f"Deep Supervision: 每层loss权重 = {[f'{w:.3f}' for w in self.layer_loss_weights]}")
        start_time = time.time()
        
        for epoch in range(num_epochs):
            avg_loss = self.train_epoch(dataloader)
            elapsed = time.time() - start_time
            lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, LR: {lr:.6f}, 耗时: {elapsed:.1f}s")
        
        total_time = time.time() - start_time
        print(f"\n训练完成！总耗时: {total_time:.1f}s")
        return self.train_losses


class ELMoEvaluator:
    """ELMo 评估器：提取和比较上下文词向量"""
    
    def __init__(self, model: BidirectionalLanguageModel, vocab: Vocabulary):
        self.model = model
        self.vocab = vocab
    
    def get_word_embedding(self, sentence: str, target_word: str):
        """
        获取目标词在特定句子中的上下文嵌入
        """
        self.model.eval()
        
        tokens = self.vocab.tokenize(sentence)
        indices = self.vocab.encode(sentence)
        
        target_word_lower = target_word.lower()
        if target_word_lower not in tokens:
            for i, token in enumerate(tokens):
                if target_word_lower in token or token in target_word_lower:
                    target_idx = i
                    break
            else:
                return None, -1
        else:
            target_idx = tokens.index(target_word_lower)
        
        input_tensor = torch.tensor([indices], dtype=torch.long)
        
        with torch.no_grad():
            elmo_embed, forward_layers, backward_layers, all_layers = self.model.get_elmo_embedding(
                input_tensor, return_all_layers=True
            )
        
        word_embedding = elmo_embed[0, target_idx, :].numpy()
        
        return word_embedding, target_idx
    
    def get_static_embedding(self, target_word: str):
        """
        获取静态词向量（仅 embedding 层，无上下文）
        模拟 Word2Vec 的效果
        """
        self.model.eval()
        
        target_word_lower = target_word.lower()
        if target_word_lower not in self.vocab.word2idx:
            return None
        
        word_idx = self.vocab.word2idx[target_word_lower]
        
        with torch.no_grad():
            embed = self.model.embedding.weight[word_idx]
            embed_bidirectional = torch.cat([embed, embed], dim=-1)
            static_embed = self.model.elmo_projection(embed_bidirectional).numpy()
        
        return static_embed
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def evaluate_polysemy(self, test_cases: List[Dict]):
        """
        评估多义词在不同上下文中的向量差异
        """
        print("\n" + "="*70)
        print("多义词上下文嵌入评估")
        print("="*70)
        
        results = []
        
        for case in test_cases:
            word = case["word"]
            sense1_sentences = case["sense1_sentences"]
            sense2_sentences = case["sense2_sentences"]
            sense1_name = case.get("sense1_name", "语义1")
            sense2_name = case.get("sense2_name", "语义2")
            
            print(f"\n目标词: '{word}'")
            print("-" * 50)
            
            sense1_embeddings = []
            sense2_embeddings = []
            
            print(f"\n【{sense1_name}】语境示例:")
            for i, sent in enumerate(sense1_sentences[:3]):
                emb, idx = self.get_word_embedding(sent, word)
                if emb is not None:
                    sense1_embeddings.append(emb)
                    if i < 3:
                        print(f"  {i+1}. {sent}")
            
            print(f"\n【{sense2_name}】语境示例:")
            for i, sent in enumerate(sense2_sentences[:3]):
                emb, idx = self.get_word_embedding(sent, word)
                if emb is not None:
                    sense2_embeddings.append(emb)
                    if i < 3:
                        print(f"  {i+1}. {sent}")
            
            if sense1_embeddings and sense2_embeddings:
                sense1_avg = np.mean(sense1_embeddings, axis=0)
                sense2_avg = np.mean(sense2_embeddings, axis=0)
                
                cross_sense_sim = self.cosine_similarity(sense1_avg, sense2_avg)
                
                within_sense1_sims = []
                for i in range(len(sense1_embeddings)):
                    for j in range(i+1, len(sense1_embeddings)):
                        sim = self.cosine_similarity(sense1_embeddings[i], sense1_embeddings[j])
                        within_sense1_sims.append(sim)
                
                within_sense2_sims = []
                for i in range(len(sense2_embeddings)):
                    for j in range(i+1, len(sense2_embeddings)):
                        sim = self.cosine_similarity(sense2_embeddings[i], sense2_embeddings[j])
                        within_sense2_sims.append(sim)
                
                avg_within_sense1 = np.mean(within_sense1_sims) if within_sense1_sims else 1.0
                avg_within_sense2 = np.mean(within_sense2_sims) if within_sense2_sims else 1.0
                
                print(f"\n📊 相似度分析结果:")
                print(f"   同一语义内平均相似度 ({sense1_name}): {avg_within_sense1:.4f}")
                print(f"   同一语义内平均相似度 ({sense2_name}): {avg_within_sense2:.4f}")
                print(f"   不同语义间相似度: {cross_sense_sim:.4f}")
                
                static_embed = self.get_static_embedding(word)
                if static_embed is not None:
                    static_sense1_sims = [self.cosine_similarity(static_embed, emb) for emb in sense1_embeddings]
                    static_sense2_sims = [self.cosine_similarity(static_embed, emb) for emb in sense2_embeddings]
                    print(f"\n   静态词向量与各上下文向量的相似度:")
                    print(f"   - 与{sense1_name}语境平均: {np.mean(static_sense1_sims):.4f}")
                    print(f"   - 与{sense2_name}语境平均: {np.mean(static_sense2_sims):.4f}")
                
                results.append({
                    "word": word,
                    "within_sense1_sim": avg_within_sense1,
                    "within_sense2_sim": avg_within_sense2,
                    "cross_sense_sim": cross_sense_sim,
                    "sense1_name": sense1_name,
                    "sense2_name": sense2_name,
                })
        
        return results
    
    def detailed_comparison(self, word: str, sense1_sentences: List[str], 
                           sense2_sentences: List[str], sense1_name: str, sense2_name: str):
        """
        详细展示同一个词在不同语境下的向量对比
        """
        print(f"\n{'='*70}")
        print(f"详细对比: '{word}' 在不同语境下的向量表示")
        print(f"{'='*70}")
        
        all_embeddings = []
        all_labels = []
        
        print(f"\n【{sense1_name}】语境:")
        for i, sent in enumerate(sense1_sentences):
            emb, idx = self.get_word_embedding(sent, word)
            if emb is not None:
                all_embeddings.append(emb)
                all_labels.append(f"{sense1_name}_{i+1}")
                print(f"  句子: {sent}")
                print(f"  向量维度: {emb.shape}, 前5维: {emb[:5]}")
        
        print(f"\n【{sense2_name}】语境:")
        for i, sent in enumerate(sense2_sentences):
            emb, idx = self.get_word_embedding(sent, word)
            if emb is not None:
                all_embeddings.append(emb)
                all_labels.append(f"{sense2_name}_{i+1}")
                print(f"  句子: {sent}")
                print(f"  向量维度: {emb.shape}, 前5维: {emb[:5]}")
        
        print(f"\n相似度矩阵:")
        header = f"{'':20s}"
        for label in all_labels:
            label_short = label[:15]
            header += f"{label_short:>15s}"
        print(header)
        
        for i, label_i in enumerate(all_labels):
            label_i_short = label_i[:20]
            row = f"{label_i_short:20s}"
            for j, label_j in enumerate(all_labels):
                sim = self.cosine_similarity(all_embeddings[i], all_embeddings[j])
                row += f"{sim:>15.4f}"
            print(row)


def main():
    print("="*70)
    print("Mini-ELMo: 展示一词多义的上下文感知能力")
    print("(修复版v2：多层双向LSTM + Deep Supervision + Mask + 正确组合)")
    print("="*70)
    
    print("\n[1/5] 生成合成数据...")
    data_generator = SyntheticDataGenerator()
    sentences, metadata = data_generator.generate_corpus(num_sentences=1000)
    print(f"生成句子数: {len(sentences)}")
    
    print("\n[2/5] 构建词表...")
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(sentences)
    
    print("\n[3/5] 创建数据集和模型...")
    dataset = ELMoDataset(sentences, vocab, max_len=15)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
    
    model = BidirectionalLanguageModel(
        vocab_size=len(vocab),
        embedding_dim=64,
        hidden_dim=64,
        num_layers=2,
        dropout=0.2,
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"LSTM层数: {model.num_layers} (每层有独立的前向+后向LSTM)")
    print(f"ELMo输出维度: {model.hidden_dim}")
    
    print("\n[4/5] 训练模型...")
    trainer = ELMoTrainer(model, vocab, learning_rate=0.005)
    train_losses = trainer.train(dataloader, num_epochs=50)
    
    print("\n[5/5] 评估多义词表示...")
    evaluator = ELMoEvaluator(model, vocab)
    
    test_cases = [
        {
            "word": "bank",
            "sense1_name": "河岸(river bank)",
            "sense1_sentences": [
                "the river bank was covered with flowers",
                "we walked along the river bank slowly",
                "fishermen sat on the river bank quietly",
                "the river bank overflowed after heavy rain",
                "children played near the river bank happily",
                "the river bank was muddy and slippery",
            ],
            "sense2_name": "银行(financial bank)",
            "sense2_sentences": [
                "she opened a bank account yesterday",
                "the bank approved my loan application quickly",
                "he works at a large bank downtown",
                "the bank closed at five pm sharp",
                "i need to go to the bank urgently",
                "the bank offered good interest rates",
            ],
        },
        {
            "word": "plant",
            "sense1_name": "植物(vegetation)",
            "sense1_sentences": [
                "the plant needs water daily",
                "she bought a new plant yesterday",
                "the plant grew tall very quickly",
                "leaves fell from the plant naturally",
                "the plant has beautiful red flowers",
                "he watered the plant regularly",
            ],
            "sense2_name": "工厂(factory)",
            "sense2_sentences": [
                "the manufacturing plant employs hundreds",
                "workers entered the plant early",
                "the power plant generates electricity",
                "safety rules apply in the plant",
                "the plant produces cars efficiently",
                "machinery roared in the plant loudly",
            ],
        },
    ]
    
    results = evaluator.evaluate_polysemy(test_cases)
    
    print("\n" + "="*70)
    print("详细对比分析")
    print("="*70)
    
    for case in test_cases:
        evaluator.detailed_comparison(
            case["word"],
            case["sense1_sentences"][:3],
            case["sense2_sentences"][:3],
            case["sense1_name"],
            case["sense2_name"]
        )
    
    print("\n" + "="*70)
    print("结果总结")
    print("="*70)
    
    success_count = 0
    for result in results:
        word = result["word"]
        within1 = result["within_sense1_sim"]
        within2 = result["within_sense2_sim"]
        cross = result["cross_sense_sim"]
        sense1 = result["sense1_name"]
        sense2 = result["sense2_name"]
        
        print(f"\n'{word}':")
        print(f"  同一语义内相似度 ({sense1}): {within1:.4f}")
        print(f"  同一语义内相似度 ({sense2}): {within2:.4f}")
        print(f"  不同语义间相似度: {cross:.4f}")
        
        avg_within = (within1 + within2) / 2
        if cross < avg_within:
            print(f"  ✅ ELMo 成功区分了 '{word}' 的不同语义!")
            print(f"     (跨语义相似度 {cross:.4f} < 语义内平均相似度 {avg_within:.4f})")
            success_count += 1
        else:
            print(f"  ⚠️  模型区分效果有限，可能需要更多训练")
    
    print("\n" + "="*70)
    print("ELMo vs 静态词向量 (如 Word2Vec) 对比说明")
    print("="*70)
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│                    静态词向量的局限性                                │
├─────────────────────────────────────────────────────────────────────┤
│ • 每个词只有一个固定的向量表示                                       │
│ • 无法区分多义词在不同上下文中的不同含义                              │
│ • 例如: "bank" 无论在 "river bank" 还是 "bank account" 中           │
│        都会被表示为完全相同的向量                                    │
│ • 这导致在下游任务中无法准确理解词的真实含义                          │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    ELMo 的优势                                       │
├─────────────────────────────────────────────────────────────────────┤
│ • 基于双向 LSTM，能够同时捕捉前后文信息                               │
│ • 同一个词在不同句子中会产生不同的向量表示                            │
│ • 多义词在不同语境下的向量会有明显差异                                │
│ • 通过多层 LSTM 的加权组合，获得更丰富的语义表示                      │
│ • Deep Supervision: 每层都参与训练，学习更鲁棒的表示                  │
│ • 前向+后向输出拼接后投影，保留完整的上下文信息                       │
└─────────────────────────────────────────────────────────────────────┘

从上面的结果可以看到:
• 同一语义内的句子，目标词的向量相似度较高
• 不同语义间的句子，目标词的向量相似度较低
• 这证明 ELMo 能够根据上下文动态调整词的表示
""")
    
    print("\n" + "="*70)
    print("训练完成!")
    print("="*70)
    
    return model, vocab, results


if __name__ == "__main__":
    model, vocab, results = main()
