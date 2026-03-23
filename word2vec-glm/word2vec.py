"""
Word2Vec 训练与评测项目
包含 CBOW 和 Skip-Gram 模型实现，支持负采样
"""

import numpy as np
import re
from collections import Counter, defaultdict
import random
from typing import List, Tuple, Dict
import math


def sigmoid(x):
    """Sigmoid 激活函数"""
    return 1.0 / (1.0 + math.exp(-max(-500, min(500, x))))


class CorpusGenerator:
    """生成模拟文本语料库"""
    
    def __init__(self):
        self.corpus = []
    
    def generate(self) -> List[List[str]]:
        sentences = [
            "苹果是红色的水果味道甜",
            "香蕉是黄色的水果味道软",
            "橙子是橙色的水果味道酸",
            "葡萄是紫色的水果味道甜",
            "西瓜是绿色的水果味道甜",
            "草莓是红色的水果味道酸甜",
            "蓝色的天空广阔无垠",
            "红色的花朵鲜艳美丽",
            "绿色的树叶充满生机",
            "黄色的阳光温暖明亮",
            "白色的云朵漂浮在空中",
            "黑色的夜晚宁静神秘",
            "科学家研究自然的奥秘",
            "物理学家探索物质的本质",
            "化学家分析元素的性质",
            "生物学家研究生命的规律",
            "数学家解决复杂的问题",
            "天文学家观察星空的奥秘",
            "地球围绕太阳旋转形成一年四季",
            "月亮围绕地球旋转影响潮汐变化",
            "水果富含维生素对身体有益",
            "红色苹果和绿色苹果味道不同",
            "黄色香蕉是常见的水果零食",
            "紫色葡萄可以酿造美味的葡萄酒",
            "西瓜在夏天是解渴的最佳选择",
            "草莓蛋糕是受欢迎的甜点",
            "春天花朵盛开五彩缤纷",
            "夏天阳光强烈天气炎热",
            "秋天树叶变黄收获季节",
            "冬天雪花飘落天气寒冷",
            "科学实验需要严谨的态度",
            "物理定律描述自然现象",
            "化学反应产生新的物质",
            "生物进化适应环境变化",
            "数学公式表达数量关系",
        ]
        
        for sentence in sentences:
            words = list(sentence)
            self.corpus.append(words)
        
        return self.corpus
    
    def get_corpus(self) -> List[List[str]]:
        if not self.corpus:
            self.generate()
        return self.corpus


class Vocabulary:
    """词典构建与词频统计"""
    
    def __init__(self, min_count: int = 1):
        self.word2idx = {}
        self.idx2word = {}
        self.word_counts = Counter()
        self.total_words = 0
        self.min_count = min_count
    
    def build(self, corpus: List[List[str]]) -> None:
        for sentence in corpus:
            for word in sentence:
                self.word_counts[word] += 1
                self.total_words += 1
        
        self.word2idx = {}
        self.idx2word = {}
        
        idx = 0
        for word, count in self.word_counts.items():
            if count >= self.min_count:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"词典大小: {len(self.word2idx)}")
        print(f"总词数: {self.total_words}")
    
    def __len__(self):
        return len(self.word2idx)
    
    def word_to_index(self, word: str) -> int:
        return self.word2idx.get(word, -1)
    
    def index_to_word(self, idx: int) -> str:
        return self.idx2word.get(idx, "")


class Subsampler:
    """下采样 (Subsampling) 处理高频词"""
    
    def __init__(self, t: float = 1e-5):
        self.t = t
        self.keep_prob = {}
    
    def build(self, vocab: Vocabulary) -> None:
        total_words = vocab.total_words
        for word, count in vocab.word_counts.items():
            frequency = count / total_words
            prob = (math.sqrt(frequency / self.t) + 1) * (self.t / frequency)
            self.keep_prob[word] = min(prob, 1.0)
    
    def should_keep(self, word: str) -> bool:
        if word not in self.keep_prob:
            return True
        return random.random() < self.keep_prob[word]


class Word2VecDataset:
    """生成训练对 (Pairs)"""
    
    def __init__(self, corpus: List[List[str]], vocab: Vocabulary, 
                 window_size: int = 2, subsampler: Subsampler = None):
        self.corpus = corpus
        self.vocab = vocab
        self.window_size = window_size
        self.subsampler = subsampler
        self.pairs = []
        self.generate_pairs()
    
    def generate_pairs(self) -> None:
        for sentence in self.corpus:
            indices = [self.vocab.word_to_index(w) for w in sentence]
            indices = [idx for idx in indices if idx != -1]
            
            for i, center_idx in enumerate(indices):
                context_start = max(0, i - self.window_size)
                context_end = min(len(indices), i + self.window_size + 1)
                
                for j in range(context_start, context_end):
                    if i != j:
                        context_idx = indices[j]
                        context_word = self.vocab.index_to_word(context_idx)
                        
                        if self.subsampler is None or self.subsampler.should_keep(context_word):
                            self.pairs.append((center_idx, context_idx))
    
    def get_pairs(self) -> List[Tuple[int, int]]:
        return self.pairs
    
    def get_cbow_data(self) -> List[Tuple[int, List[int]]]:
        cbow_data = defaultdict(list)
        for center_idx, context_idx in self.pairs:
            cbow_data[center_idx].append(context_idx)
        return [(center, contexts) for center, contexts in cbow_data.items()]
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[int, int]:
        return self.pairs[idx]


class NegativeSampler:
    """负采样器 - 使用一元分布 (unigram distribution)"""
    
    def __init__(self, vocab: Vocabulary, k: int = 5):
        self.vocab = vocab
        self.k = k
        self.table = self._build_table()
    
    def _build_table(self) -> np.ndarray:
        vocab_size = len(self.vocab)
        power = 0.75
        weights = []
        
        for idx in range(vocab_size):
            word = self.vocab.index_to_word(idx)
            count = self.vocab.word_counts.get(word, 1)
            weights.append(count ** power)
        
        weights = np.array(weights, dtype=np.float32)
        weights = weights / weights.sum()
        
        table_size = int(1e8)
        table = np.random.choice(vocab_size, size=table_size, p=weights)
        return table
    
    def sample(self, positive_word: int, num_negative: int = None) -> List[int]:
        if num_negative is None:
            num_negative = self.k
        
        negative_samples = []
        while len(negative_samples) < num_negative:
            idx = random.randint(0, len(self.table) - 1)
            neg_word = self.table[idx]
            if neg_word != positive_word:
                negative_samples.append(neg_word)
        
        return negative_samples


class CBOWModel:
    """CBOW (Continuous Bag-of-Words) 模型"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, learning_rate: float = 0.01):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        
        self.W_in = np.random.randn(vocab_size, embedding_dim) * 0.1
        self.W_out = np.random.randn(vocab_size, embedding_dim) * 0.1
        
        self._build_optimizer()
    
    def _build_optimizer(self):
        self.m_W_in = np.zeros_like(self.W_in)
        self.m_W_out = np.zeros_like(self.W_out)
    
    def _clip_gradient(self, grad: np.ndarray, max_norm: float = 5.0) -> np.ndarray:
        norm = np.linalg.norm(grad)
        if norm > max_norm:
            grad = grad * (max_norm / norm)
        return grad
    
    def forward(self, center_word: int, context_words: List[int]) -> Tuple[float, np.ndarray, int]:
        if not context_words:
            return 0.0, np.zeros(self.embedding_dim), -1
        
        context_embeddings = []
        for ctx_word in context_words:
            context_embeddings.append(self.W_in[ctx_word])
        
        context_vector = np.mean(context_embeddings, axis=0)
        
        positive_score = np.dot(context_vector, self.W_out[center_word])
        positive_loss = -math.log(sigmoid(positive_score) + 1e-10)
        
        return positive_loss, context_vector, center_word
    
    def backward(self, center_word: int, context_vector: np.ndarray, 
                 negative_samples: List[int]) -> None:
        grad_pos = (sigmoid(np.dot(context_vector, self.W_out[center_word])) - 1) * context_vector
        
        grad_neg_sum = np.zeros(self.embedding_dim)
        for neg_word in negative_samples:
            grad_neg = sigmoid(np.dot(context_vector, self.W_out[neg_word])) * context_vector
            grad_neg_sum += grad_neg
        
        grad_out = grad_pos + grad_neg_sum
        
        self.W_out[center_word] -= self.learning_rate * grad_pos
        
        for neg_word in negative_samples:
            self.W_out[neg_word] -= self.learning_rate * sigmoid(np.dot(context_vector, self.W_out[neg_word])) * context_vector
        
        grad_in = np.zeros(self.embedding_dim)
        for ctx_idx in range(len(self.W_in)):
            grad_in += sigmoid(np.dot(self.W_in[ctx_idx], self.W_out[center_word])) * self.W_out[center_word]
        
        for neg_word in negative_samples:
            grad_in += sigmoid(np.dot(context_vector, self.W_out[neg_word])) * self.W_out[neg_word]
        
        grad_in = grad_in / max(1, len(context_words)) if 'context_words' in dir() else grad_in
        
        for ctx_word in context_words:
            self.W_in[ctx_word] -= self.learning_rate * grad_in / max(1, len(context_words))
    
    def train_step(self, center_word: int, context_words: List[int], 
                   negative_samples: List[int]) -> float:
        if not context_words:
            return 0.0
        
        context_embeddings = [self.W_in[ctx] for ctx in context_words]
        context_vector = np.mean(context_embeddings, axis=0)
        
        pos_score = np.dot(context_vector, self.W_out[center_word])
        pos_sigmoid = sigmoid(pos_score)
        pos_loss = -math.log(pos_sigmoid + 1e-10)
        
        neg_loss = 0.0
        for neg_word in negative_samples:
            neg_score = np.dot(context_vector, self.W_out[neg_word])
            neg_loss -= math.log(sigmoid(-neg_score) + 1e-10)
        
        total_loss = pos_loss + neg_loss
        
        grad_pos = (pos_sigmoid - 1) * context_vector
        grad_pos = self._clip_gradient(grad_pos)
        
        self.W_out[center_word] -= self.learning_rate * grad_pos
        
        for neg_word in negative_samples:
            neg_score = np.dot(context_vector, self.W_out[neg_word])
            neg_grad = sigmoid(neg_score) * context_vector
            neg_grad = self._clip_gradient(neg_grad)
            self.W_out[neg_word] -= self.learning_rate * neg_grad
        
        grad_context = np.zeros(self.embedding_dim)
        grad_context += (pos_sigmoid - 1) * self.W_out[center_word]
        for neg_word in negative_samples:
            neg_score = np.dot(context_vector, self.W_out[neg_word])
            grad_context += sigmoid(neg_score) * self.W_out[neg_word]
        
        grad_context /= len(context_words)
        grad_context = self._clip_gradient(grad_context)
        
        for ctx_word in context_words:
            self.W_in[ctx_word] -= self.learning_rate * grad_context
        
        return total_loss
    
    def get_embeddings(self) -> np.ndarray:
        return self.W_in.copy()


class SkipGramModel:
    """Skip-Gram 模型"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, learning_rate: float = 0.01):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        
        self.W_in = np.random.randn(vocab_size, embedding_dim) * 0.1
        self.W_out = np.random.randn(vocab_size, embedding_dim) * 0.1
    
    def forward(self, center_word: int) -> np.ndarray:
        return self.W_in[center_word]
    
    def _clip_gradient(self, grad: np.ndarray, max_norm: float = 5.0) -> np.ndarray:
        norm = np.linalg.norm(grad)
        if norm > max_norm:
            grad = grad * (max_norm / norm)
        return grad
    
    def train_step(self, center_word: int, context_words: List[int], 
                   negative_samples: List[int]) -> float:
        context_word = context_words[0] if context_words else center_word
        center_embedding = self.W_in[center_word]
        
        pos_score = np.dot(center_embedding, self.W_out[context_word])
        pos_sigmoid = sigmoid(pos_score)
        pos_loss = -math.log(pos_sigmoid + 1e-10)
        
        neg_loss = 0.0
        for neg_word in negative_samples:
            neg_score = np.dot(center_embedding, self.W_out[neg_word])
            neg_loss -= math.log(sigmoid(-neg_score) + 1e-10)
        
        total_loss = pos_loss + neg_loss
        
        grad_pos = (pos_sigmoid - 1) * center_embedding
        grad_pos = self._clip_gradient(grad_pos)
        self.W_out[context_word] -= self.learning_rate * grad_pos
        
        for neg_word in negative_samples:
            neg_score = np.dot(center_embedding, self.W_out[neg_word])
            neg_grad = sigmoid(neg_score) * center_embedding
            neg_grad = self._clip_gradient(neg_grad)
            self.W_out[neg_word] -= self.learning_rate * neg_grad
        
        grad_in = (pos_sigmoid - 1) * self.W_out[context_word]
        for neg_word in negative_samples:
            neg_score = np.dot(center_embedding, self.W_out[neg_word])
            grad_in += sigmoid(neg_score) * self.W_out[neg_word]
        
        grad_in = self._clip_gradient(grad_in)
        self.W_in[center_word] -= self.learning_rate * grad_in
        
        return total_loss
    
    def get_embeddings(self) -> np.ndarray:
        return self.W_in.copy()


class Trainer:
    """训练器"""
    
    def __init__(self, model, vocab: Vocabulary, negative_sampler: NegativeSampler, 
                 pairs: List[Tuple[int, int]], epochs: int = 50, batch_size: int = 1):
        self.model = model
        self.vocab = vocab
        self.negative_sampler = negative_sampler
        self.pairs = pairs
        self.epochs = epochs
        self.batch_size = batch_size
    
    def train(self, verbose: bool = True) -> List[float]:
        losses = []
        
        for epoch in range(self.epochs):
            random.shuffle(self.pairs)
            epoch_loss = 0.0
            num_steps = 0
            
            for center_word, context_word in self.pairs:
                negative_samples = self.negative_sampler.sample(context_word)
                
                loss = self.model.train_step(center_word, [context_word], negative_samples)
                epoch_loss += loss
                num_steps += 1
            
            avg_loss = epoch_loss / max(1, num_steps)
            losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
        return losses


class CBOWTrainer:
    """CBOW 专用训练器 - 收集所有上下文词预测中心词"""
    
    def __init__(self, model, vocab: Vocabulary, negative_sampler: NegativeSampler, 
                 cbow_data: List[Tuple[int, List[int]]], epochs: int = 50):
        self.model = model
        self.vocab = vocab
        self.negative_sampler = negative_sampler
        self.cbow_data = cbow_data
        self.epochs = epochs
    
    def train(self, verbose: bool = True) -> List[float]:
        losses = []
        
        for epoch in range(self.epochs):
            random.shuffle(self.cbow_data)
            epoch_loss = 0.0
            num_steps = 0
            
            for center_word, context_words in self.cbow_data:
                negative_samples = self.negative_sampler.sample(center_word, num_negative=5)
                
                loss = self.model.train_step(center_word, context_words, negative_samples)
                epoch_loss += loss
                num_steps += 1
            
            avg_loss = epoch_loss / max(1, num_steps)
            losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
        return losses


class Evaluator:
    """评测与可视化"""
    
    def __init__(self, embeddings: np.ndarray, vocab: Vocabulary):
        self.embeddings = embeddings
        self.vocab = vocab
    
    def cosine_similarity(self, word1: str, word2: str) -> float:
        idx1 = self.vocab.word_to_index(word1)
        idx2 = self.vocab.word_to_index(word2)
        
        if idx1 == -1 or idx2 == -1:
            print(f"词 '{word1}' 或 '{word2}' 不在词典中")
            return 0.0
        
        vec1 = self.embeddings[idx1]
        vec2 = self.embeddings[idx2]
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def compute_similarities(self, word_pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], float]:
        results = {}
        for word1, word2 in word_pairs:
            sim = self.cosine_similarity(word1, word2)
            results[(word1, word2)] = sim
            print(f"'{word1}' 与 '{word2}' 的余弦相似度: {sim:.4f}")
        return results
    
    def pca_visualization(self, target_words: List[str] = None) -> None:
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            print("请安装 scikit-learn: pip install scikit-learn")
            return
        
        if target_words is None:
            target_words = list(self.vocab.word2idx.keys())[:20]
        
        word_indices = []
        words = []
        for word in target_words:
            idx = self.vocab.word_to_index(word)
            if idx != -1:
                word_indices.append(idx)
                words.append(word)
        
        if not words:
            print("没有找到目标词")
            return
        
        vectors = self.embeddings[word_indices]
        
        n_components = min(2, vectors.shape[0], vectors.shape[1])
        pca = PCA(n_components=n_components)
        vectors_2d = pca.fit_transform(vectors)
        
        print("\n=== PCA 2D 可视化坐标 ===")
        print(f"解释方差比: {pca.explained_variance_ratio_}")
        print(f"{'词语':<10} {'X':<12} {'Y':<12}")
        print("-" * 34)
        for i, word in enumerate(words):
            x = vectors_2d[i, 0] if n_components > 0 else 0
            y = vectors_2d[i, 1] if n_components > 1 else 0
            print(f"{word:<10} {x:<12.4f} {y:<12.4f}")
        
        return vectors_2d, words
    
    def tsne_visualization(self, target_words: List[str] = None) -> None:
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            print("请安装 scikit-learn: pip install scikit-learn")
            return
        
        if target_words is None:
            target_words = list(self.vocab.word2idx.keys())[:20]
        
        word_indices = []
        words = []
        for word in target_words:
            idx = self.vocab.word_to_index(word)
            if idx != -1:
                word_indices.append(idx)
                words.append(word)
        
        if not words:
            print("没有找到目标词")
            return
        
        vectors = self.embeddings[word_indices]
        
        n_samples = min(len(words), 30)
        if n_samples < 2:
            print("样本太少，无法进行 t-SNE 降维")
            return
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, n_samples - 1))
        vectors_2d = tsne.fit_transform(vectors[:n_samples])
        
        print("\n=== t-SNE 2D 可视化坐标 ===")
        print(f"{'词语':<10} {'X':<12} {'Y':<12}")
        print("-" * 34)
        for i, word in enumerate(words[:n_samples]):
            x = vectors_2d[i, 0]
            y = vectors_2d[i, 1]
            print(f"{word:<10} {x:<12.4f} {y:<12.4f}")
        
        return vectors_2d, words[:n_samples]


def main():
    print("=" * 60)
    print("Word2Vec 训练与评测项目")
    print("=" * 60)
    
    print("\n[1] 数据生成")
    corpus_gen = CorpusGenerator()
    corpus = corpus_gen.generate()
    print(f"生成了 {len(corpus)} 个句子")
    print(f"示例句子: {corpus[0]}")
    
    print("\n[2] 预处理 - 构建词典")
    vocab = Vocabulary(min_count=1)
    vocab.build(corpus)
    
    print("\n[3] 下采样处理")
    subsampler = Subsampler(t=1e-5)
    subsampler.build(vocab)
    
    print("\n[4] 生成训练对")
    dataset = Word2VecDataset(corpus, vocab, window_size=2, subsampler=subsampler)
    pairs = dataset.get_pairs()
    cbow_data = dataset.get_cbow_data()
    print(f"训练对数量: {len(pairs)}")
    print(f"CBOW 训练样本数: {len(cbow_data)}")
    
    print("\n[5] 负采样器初始化")
    negative_sampler = NegativeSampler(vocab, k=5)
    
    EMBEDDING_DIM = 30
    LEARNING_RATE = 0.025
    EPOCHS = 30
    
    print("\n" + "=" * 60)
    print("[6] 训练 CBOW 模型")
    print("=" * 60)
    cbow_model = CBOWModel(len(vocab), EMBEDDING_DIM, LEARNING_RATE)
    cbow_trainer = CBOWTrainer(cbow_model, vocab, negative_sampler, cbow_data, epochs=EPOCHS)
    cbow_losses = cbow_trainer.train(verbose=True)
    cbow_embeddings = cbow_model.get_embeddings()
    
    print("\n" + "=" * 60)
    print("[7] 训练 Skip-Gram 模型")
    print("=" * 60)
    sg_model = SkipGramModel(len(vocab), EMBEDDING_DIM, LEARNING_RATE)
    sg_trainer = Trainer(sg_model, vocab, negative_sampler, pairs, epochs=EPOCHS)
    sg_losses = sg_trainer.train(verbose=True)
    sg_embeddings = sg_model.get_embeddings()
    
    print("\n" + "=" * 60)
    print("[8] 评测与可视化")
    print("=" * 60)
    
    print("\n--- CBOW 模型评测 ---")
    cbow_evaluator = Evaluator(cbow_embeddings, vocab)
    
    word_pairs = [
        ("苹", "果"),
        ("红", "黄"),
        ("科", "学"),
        ("天", "地"),
        ("夏", "冬"),
    ]
    cbow_evaluator.compute_similarities(word_pairs)
    cbow_evaluator.pca_visualization()
    
    print("\n--- Skip-Gram 模型评测 ---")
    sg_evaluator = Evaluator(sg_embeddings, vocab)
    
    sg_evaluator.compute_similarities(word_pairs)
    sg_evaluator.pca_visualization()
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    
    return cbow_embeddings, sg_embeddings, vocab


if __name__ == "__main__":
    cbow_embeddings, sg_embeddings, vocab = main()
