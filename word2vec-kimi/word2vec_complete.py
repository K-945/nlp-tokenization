"""
Word2Vec 完整实现项目
包含 CBOW 和 Skip-Gram 模型，使用负采样优化
"""

import numpy as np
import random
from collections import Counter
from typing import List, Tuple, Dict, Set
import time


# ==================== 1. 数据生成模块 ====================

class DataGenerator:
    """生成模拟文本语料库"""
    
    def __init__(self, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        # 定义主题词汇
        self.fruits = ['apple', 'banana', 'orange', 'grape', 'mango', 'peach', 'pear', 'cherry', 'lemon', 'lime']
        self.colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'pink', 'white', 'black', 'brown']
        self.actions = ['eat', 'like', 'love', 'buy', 'sell', 'grow', 'pick', 'taste', 'enjoy', 'prefer']
        self.descriptors = ['sweet', 'sour', 'fresh', 'ripe', 'delicious', 'juicy', 'tasty', 'healthy', 'organic', 'natural']
        self.locations = ['market', 'store', 'garden', 'orchard', 'farm', 'kitchen', 'table', 'basket', 'plate', 'bowl']
        
    def generate_sentence(self) -> str:
        """随机生成一个句子"""
        templates = [
            f"i {random.choice(self.actions)} {random.choice(self.descriptors)} {random.choice(self.fruits)}",
            f"the {random.choice(self.fruits)} is {random.choice(self.descriptors)} and {random.choice(self.colors)}",
            f"she {random.choice(self.actions)} the {random.choice(self.colors)} {random.choice(self.fruits)} from the {random.choice(self.locations)}",
            f"we {random.choice(self.actions)} {random.choice(self.fruits)} at the {random.choice(self.locations)}",
            f"the {random.choice(self.colors)} {random.choice(self.fruits)} tastes {random.choice(self.descriptors)}",
            f"they {random.choice(self.actions)} {random.choice(self.descriptors)} {random.choice(self.fruits)} every day",
            f"my favorite {random.choice(self.fruits)} is {random.choice(self.colors)} and {random.choice(self.descriptors)}",
            f"he bought a {random.choice(self.colors)} {random.choice(self.fruits)} from the {random.choice(self.locations)}",
            f"the {random.choice(self.fruits)} in the {random.choice(self.locations)} is very {random.choice(self.descriptors)}",
            f"people {random.choice(self.actions)} to {random.choice(self.actions)} {random.choice(self.fruits)}",
            f"{random.choice(self.fruits)} is more {random.choice(self.descriptors)} than {random.choice(self.fruits)}",
            f"i prefer {random.choice(self.colors)} {random.choice(self.fruits)} over {random.choice(self.colors)} ones",
            f"the {random.choice(self.locations)} sells {random.choice(self.descriptors)} {random.choice(self.fruits)}",
            f"eating {random.choice(self.fruits)} makes me feel {random.choice(self.descriptors)}",
            f"{random.choice(self.colors)} fruits like {random.choice(self.fruits)} are {random.choice(self.descriptors)}",
        ]
        return random.choice(templates)
    
    def generate_corpus(self, num_sentences: int = 500) -> List[str]:
        """生成语料库"""
        return [self.generate_sentence() for _ in range(num_sentences)]


# ==================== 2. 预处理模块 ====================

class Vocabulary:
    """词典类：管理词到索引的映射"""
    
    def __init__(self):
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.word_freq: Counter = Counter()
        self.total_words = 0
        
    def build_vocab(self, sentences: List[str], min_freq: int = 1):
        """从句子列表构建词典"""
        for sentence in sentences:
            self.word_freq.update(sentence.split())
        
        idx = 0
        for word, freq in self.word_freq.items():
            if freq >= min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        self.total_words = sum(self.word_freq[word] for word in self.word2idx.keys())
        print(f"词典大小: {len(self.word2idx)}, 总词数: {self.total_words}")
        
    def get_idx(self, word: str) -> int:
        return self.word2idx.get(word, -1)
    
    def get_word(self, idx: int) -> str:
        return self.idx2word.get(idx, "<UNK>")
    
    def __len__(self):
        return len(self.word2idx)


class Preprocessor:
    """预处理类：下采样和生成训练对"""
    
    def __init__(self, vocab: Vocabulary, window_size: int = 2, subsample_threshold: float = 1e-3):
        self.vocab = vocab
        self.window_size = window_size
        self.subsample_threshold = subsample_threshold
        # 预计算丢弃概率
        self.discard_probs = {}
        for word, freq in vocab.word_freq.items():
            f = freq / vocab.total_words
            self.discard_probs[word] = 1 - np.sqrt(subsample_threshold / f) if f > subsample_threshold else 0
        
    def subsample(self, words: List[str]) -> List[str]:
        """下采样：减少高频词的出现频率"""
        return [w for w in words if random.random() > self.discard_probs.get(w, 0)]
    
    def generate_cbow_pairs(self, sentences: List[str]) -> List[Tuple[List[int], int]]:
        """生成CBOW训练对: (上下文词索引列表, 中心词索引)"""
        pairs = []
        for sentence in sentences:
            words = self.subsample(sentence.split())
            word_indices = [self.vocab.get_idx(w) for w in words]
            word_indices = [idx for idx in word_indices if idx != -1]
            
            for i in range(len(word_indices)):
                context = [word_indices[j] for j in range(max(0, i - self.window_size), 
                                                          min(len(word_indices), i + self.window_size + 1)) if j != i]
                if context:
                    pairs.append((context, word_indices[i]))
        return pairs
    
    def generate_skipgram_pairs(self, sentences: List[str]) -> List[Tuple[int, int]]:
        """生成Skip-Gram训练对: (中心词索引, 上下文词索引)"""
        pairs = []
        for sentence in sentences:
            words = self.subsample(sentence.split())
            word_indices = [self.vocab.get_idx(w) for w in words]
            word_indices = [idx for idx in word_indices if idx != -1]
            
            for i in range(len(word_indices)):
                for j in range(max(0, i - self.window_size), min(len(word_indices), i + self.window_size + 1)):
                    if j != i:
                        pairs.append((word_indices[i], word_indices[j]))
        return pairs


# ==================== 3. 模型实现模块 ====================

class NegativeSampling:
    """负采样器"""
    
    def __init__(self, vocab: Vocabulary, negative_samples: int = 5, power: float = 0.75):
        self.vocab = vocab
        self.negative_samples = negative_samples
        # 预计算采样表
        freqs = np.array([vocab.word_freq.get(vocab.get_word(i), 0) ** power for i in range(len(vocab))])
        self.probs = freqs / freqs.sum()
        
    def get_negative_samples(self, batch_size: int, positive_indices: np.ndarray) -> np.ndarray:
        """获取负样本"""
        negatives = np.random.choice(len(self.vocab), size=(batch_size, self.negative_samples), p=self.probs)
        return negatives


class CBOWModel:
    """CBOW模型实现"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, learning_rate: float = 0.025):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lr = learning_rate
        
        # Xavier初始化
        limit = np.sqrt(6.0 / (vocab_size + embedding_dim))
        self.W_in = np.random.uniform(-limit, limit, (vocab_size, embedding_dim))
        self.W_out = np.random.uniform(-limit, limit, (vocab_size, embedding_dim))
        
    def train_batch(self, context_indices: List[List[int]], center_indices: np.ndarray, 
                    negative_samples: np.ndarray) -> float:
        """训练一个批次"""
        batch_size = len(context_indices)
        
        # 计算上下文向量（平均值）
        context_vecs = np.array([self.W_in[ctx].mean(axis=0) if ctx else np.zeros(self.embedding_dim) 
                                  for ctx in context_indices])
        
        # 正样本梯度
        pos_out = self.W_out[center_indices]
        pos_score = np.sum(context_vecs * pos_out, axis=1)
        pos_sig = 1.0 / (1.0 + np.exp(-np.clip(pos_score, -10, 10)))
        pos_grad = (pos_sig - 1.0).reshape(-1, 1)
        
        # 更新正样本输出权重
        self.W_out[center_indices] -= self.lr * pos_grad * context_vecs
        
        # 负样本梯度
        neg_out = self.W_out[negative_samples]  # (batch, neg, dim)
        neg_score = np.sum(context_vecs[:, np.newaxis, :] * neg_out, axis=2)
        neg_sig = 1.0 / (1.0 + np.exp(-np.clip(neg_score, -10, 10)))
        neg_grad = neg_sig
        
        # 更新负样本输出权重
        for i in range(batch_size):
            self.W_out[negative_samples[i]] -= self.lr * neg_grad[i][:, np.newaxis] * context_vecs[i]
        
        # 更新输入权重
        pos_in_grad = pos_grad * pos_out
        neg_in_grad = np.sum(neg_grad[:, :, np.newaxis] * neg_out, axis=1)
        in_grad = pos_in_grad + neg_in_grad
        
        for i, ctx in enumerate(context_indices):
            if ctx:
                self.W_in[ctx] -= self.lr * in_grad[i] / len(ctx)
        
        # 返回损失（近似）
        loss = -np.sum(np.log(pos_sig + 1e-10)) - np.sum(np.log(1 - neg_sig + 1e-10))
        return loss
    
    def get_embeddings(self) -> np.ndarray:
        return self.W_in


class SkipGramModel:
    """Skip-Gram模型实现"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, learning_rate: float = 0.025):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lr = learning_rate
        
        limit = np.sqrt(6.0 / (vocab_size + embedding_dim))
        self.W_in = np.random.uniform(-limit, limit, (vocab_size, embedding_dim))
        self.W_out = np.random.uniform(-limit, limit, (vocab_size, embedding_dim))
        
    def train_batch(self, center_indices: np.ndarray, context_indices: np.ndarray,
                    negative_samples: np.ndarray) -> float:
        """训练一个批次"""
        batch_size = len(center_indices)
        center_vecs = self.W_in[center_indices]
        
        # 正样本梯度
        pos_out = self.W_out[context_indices]
        pos_score = np.sum(center_vecs * pos_out, axis=1)
        pos_sig = 1.0 / (1.0 + np.exp(-np.clip(pos_score, -10, 10)))
        pos_grad = (pos_sig - 1.0).reshape(-1, 1)
        
        self.W_out[context_indices] -= self.lr * pos_grad * center_vecs
        
        # 负样本梯度
        neg_out = self.W_out[negative_samples]
        neg_score = np.sum(center_vecs[:, np.newaxis, :] * neg_out, axis=2)
        neg_sig = 1.0 / (1.0 + np.exp(-np.clip(neg_score, -10, 10)))
        neg_grad = neg_sig
        
        for i in range(batch_size):
            self.W_out[negative_samples[i]] -= self.lr * neg_grad[i][:, np.newaxis] * center_vecs[i]
        
        # 更新输入权重
        pos_center_grad = pos_grad * pos_out
        neg_center_grad = np.sum(neg_grad[:, :, np.newaxis] * neg_out, axis=1)
        self.W_in[center_indices] -= self.lr * (pos_center_grad + neg_center_grad)
        
        loss = -np.sum(np.log(pos_sig + 1e-10)) - np.sum(np.log(1 - neg_sig + 1e-10))
        return loss
    
    def get_embeddings(self) -> np.ndarray:
        return self.W_in


# ==================== 4. 训练器模块 ====================

class Trainer:
    """模型训练器"""
    
    def __init__(self, neg_sampler: NegativeSampling, batch_size: int = 128):
        self.neg_sampler = neg_sampler
        self.batch_size = batch_size
        
    def train_cbow(self, model: CBOWModel, pairs: List[Tuple[List[int], int]], epochs: int = 10, 
                   initial_lr: float = 0.025, min_lr: float = 0.001) -> float:
        """训练CBOW模型，带学习率衰减"""
        print(f"训练CBOW: {len(pairs)}对, {epochs}epochs")
        start = time.time()
        
        for epoch in range(epochs):
            # 学习率衰减
            decay = (initial_lr - min_lr) * (epoch / epochs)
            model.lr = initial_lr - decay
            
            random.shuffle(pairs)
            total_loss = 0
            n_batches = 0
            
            for i in range(0, len(pairs) - self.batch_size, self.batch_size):
                batch = pairs[i:i + self.batch_size]
                contexts = [p[0] for p in batch]
                centers = np.array([p[1] for p in batch])
                negs = self.neg_sampler.get_negative_samples(self.batch_size, centers)
                
                loss = model.train_batch(contexts, centers, negs)
                total_loss += loss
                n_batches += 1
            
            avg_loss = total_loss / n_batches if n_batches > 0 else 0
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {model.lr:.4f}")
        
        elapsed = time.time() - start
        print(f"CBOW训练完成: {elapsed:.2f}秒")
        return elapsed
    
    def train_skipgram(self, model: SkipGramModel, pairs: List[Tuple[int, int]], epochs: int = 10,
                       initial_lr: float = 0.025, min_lr: float = 0.001) -> float:
        """训练Skip-Gram模型，带学习率衰减"""
        print(f"训练Skip-Gram: {len(pairs)}对, {epochs}epochs")
        start = time.time()
        
        for epoch in range(epochs):
            # 学习率衰减
            decay = (initial_lr - min_lr) * (epoch / epochs)
            model.lr = initial_lr - decay
            
            random.shuffle(pairs)
            total_loss = 0
            n_batches = 0
            
            for i in range(0, len(pairs) - self.batch_size, self.batch_size):
                batch = pairs[i:i + self.batch_size]
                centers = np.array([p[0] for p in batch])
                contexts = np.array([p[1] for p in batch])
                negs = self.neg_sampler.get_negative_samples(self.batch_size, contexts)
                
                loss = model.train_batch(centers, contexts, negs)
                total_loss += loss
                n_batches += 1
            
            avg_loss = total_loss / n_batches if n_batches > 0 else 0
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, LR: {model.lr:.4f}")
        
        elapsed = time.time() - start
        print(f"Skip-Gram训练完成: {elapsed:.2f}秒")
        return elapsed


# ==================== 5. 评测与可视化模块 ====================

class Evaluator:
    """模型评测器"""
    
    def __init__(self, embeddings: np.ndarray, vocab: Vocabulary):
        self.embeddings = embeddings
        self.vocab = vocab
        # 归一化向量
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.norm_embeddings = embeddings / (norms + 1e-8)
        
    def cosine_similarity(self, word1: str, word2: str) -> float:
        """计算余弦相似度"""
        idx1, idx2 = self.vocab.get_idx(word1), self.vocab.get_idx(word2)
        if idx1 == -1 or idx2 == -1:
            return 0.0
        return float(np.dot(self.norm_embeddings[idx1], self.norm_embeddings[idx2]))
    
    def find_similar(self, word: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """查找相似词"""
        idx = self.vocab.get_idx(word)
        if idx == -1:
            return []
        
        sims = np.dot(self.norm_embeddings, self.norm_embeddings[idx])
        top_indices = np.argsort(sims)[::-1][1:top_k+1]
        return [(self.vocab.get_word(i), float(sims[i])) for i in top_indices]
    
    def pca_visualize(self, words: List[str] = None, n_components: int = 2):
        """PCA降维可视化"""
        if words is None:
            words = [self.vocab.get_word(i) for i in range(min(20, len(self.vocab)))]
        
        indices = [self.vocab.get_idx(w) for w in words if self.vocab.get_idx(w) != -1]
        valid_words = [w for w in words if self.vocab.get_idx(w) != -1]
        
        if len(indices) < 2:
            print("词汇不足")
            return
        
        vecs = self.embeddings[indices]
        
        # PCA
        mean = vecs.mean(axis=0)
        centered = vecs - mean
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = eigvals.argsort()[::-1][:n_components]
        components = eigvecs[:, idx].real
        reduced = np.dot(centered, components)
        
        print(f"\nPCA 2D坐标:")
        print("-" * 45)
        for i, word in enumerate(valid_words):
            print(f"{word:12s}: ({reduced[i,0]:7.4f}, {reduced[i,1]:7.4f})")
        
        return reduced, valid_words


# ==================== 主程序 ====================

def main():
    print("=" * 60)
    print("Word2Vec 训练与评测项目")
    print("=" * 60)
    
    # 1. 生成数据
    print("\n[1/5] 生成模拟语料库...")
    data_gen = DataGenerator(seed=42)
    corpus = data_gen.generate_corpus(num_sentences=2000)  # 增加数据量
    print(f"生成 {len(corpus)} 个句子")
    for s in corpus[:3]:
        print(f"  - {s}")
    
    # 2. 构建词典
    print("\n[2/5] 构建词典...")
    vocab = Vocabulary()
    vocab.build_vocab(corpus, min_freq=2)
    
    # 3. 预处理
    print("\n[3/5] 预处理数据...")
    preprocessor = Preprocessor(vocab, window_size=2)
    cbow_pairs = preprocessor.generate_cbow_pairs(corpus)
    skipgram_pairs = preprocessor.generate_skipgram_pairs(corpus)
    print(f"CBOW训练对: {len(cbow_pairs)}, Skip-Gram训练对: {len(skipgram_pairs)}")
    
    # 4. 训练
    print("\n[4/5] 训练模型...")
    embedding_dim = 50  # 增加向量维度
    neg_sampler = NegativeSampling(vocab, negative_samples=15)  # 增加负采样数量
    trainer = Trainer(neg_sampler, batch_size=256)
    
    # CBOW - 更多训练轮数
    cbow_model = CBOWModel(len(vocab), embedding_dim, learning_rate=0.025)
    cbow_time = trainer.train_cbow(cbow_model, cbow_pairs, epochs=30, initial_lr=0.05, min_lr=0.001)
    
    # Skip-Gram - 更多训练轮数
    skipgram_model = SkipGramModel(len(vocab), embedding_dim, learning_rate=0.025)
    skipgram_time = trainer.train_skipgram(skipgram_model, skipgram_pairs, epochs=30, initial_lr=0.05, min_lr=0.001)
    
    # 5. 评测
    print("\n[5/5] 模型评测...")
    
    # 测试词对
    test_pairs = [
        ("apple", "banana"), ("apple", "orange"),
        ("red", "green"), ("red", "apple"),
        ("sweet", "sour"), ("eat", "like"),
        ("market", "store"), ("apple", "market"),
    ]
    
    # CBOW评测
    print("\n" + "=" * 50)
    print("CBOW模型评测")
    print("=" * 50)
    eval_cbow = Evaluator(cbow_model.get_embeddings(), vocab)
    
    print("\n余弦相似度:")
    print("-" * 35)
    for w1, w2 in test_pairs:
        sim = eval_cbow.cosine_similarity(w1, w2)
        print(f"{w1:10s} - {w2:10s}: {sim:7.4f}")
    
    print("\n相似词查询:")
    print("-" * 35)
    for word in ["apple", "red", "sweet", "eat"]:
        print(f"'{word}'的相似词:")
        for w, s in eval_cbow.find_similar(word, 5):
            print(f"  {w:12s}: {s:.4f}")
    
    pca_words = ['apple', 'banana', 'orange', 'grape', 'mango',
                 'red', 'green', 'blue', 'yellow', 'purple',
                 'sweet', 'sour', 'fresh', 'eat', 'like', 'market', 'store']
    eval_cbow.pca_visualize(pca_words)
    
    # Skip-Gram评测
    print("\n" + "=" * 50)
    print("Skip-Gram模型评测")
    print("=" * 50)
    eval_sg = Evaluator(skipgram_model.get_embeddings(), vocab)
    
    print("\n余弦相似度:")
    print("-" * 35)
    for w1, w2 in test_pairs:
        sim = eval_sg.cosine_similarity(w1, w2)
        print(f"{w1:10s} - {w2:10s}: {sim:7.4f}")
    
    print("\n相似词查询:")
    print("-" * 35)
    for word in ["apple", "red", "sweet", "eat"]:
        print(f"'{word}'的相似词:")
        for w, s in eval_sg.find_similar(word, 5):
            print(f"  {w:12s}: {s:.4f}")
    
    eval_sg.pca_visualize(pca_words)
    
    # 总结
    print("\n" + "=" * 50)
    print("训练总结")
    print("=" * 50)
    print(f"CBOW训练时间:    {cbow_time:.2f}秒")
    print(f"Skip-Gram训练时间: {skipgram_time:.2f}秒")
    print(f"总训练时间:      {cbow_time + skipgram_time:.2f}秒")
    
    return cbow_model, skipgram_model, vocab


if __name__ == "__main__":
    main()
