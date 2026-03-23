"""
Word2Vec 训练与评测项目
包含：数据生成、预处理、CBOW/Skip-Gram模型实现（含负采样）、训练、评测与可视化
"""

import random
import math
import numpy as np
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import time

# =============================================================================
# 1. 数据生成模块：生成模拟文本语料库
# =============================================================================
def generate_corpus(save_path: str = "corpus.txt") -> List[List[str]]:
    """
    生成一个关于水果和颜色的模拟文本语料库
    返回：分词后的句子列表
    """
    # 定义词汇表
    fruits = [
        "apple", "banana", "orange", "grape", "strawberry", "blueberry",
        "mango", "pineapple", "watermelon", "peach", "pear", "cherry"
    ]
    
    colors = [
        "red", "green", "yellow", "orange", "blue", "purple", "pink", "white", "black"
    ]
    
    actions = [
        "is", "tastes", "smells", "looks", "feels"
    ]
    
    adjectives = [
        "sweet", "sour", "fresh", "ripe", "juicy", "crispy", "soft", "delicious"
    ]
    
    other_words = [
        "the", "a", "an", "and", "or", "but", "very", "really", "quite",
        "eat", "like", "love", "enjoy", "fruit", "color"
    ]
    
    # 生成句子模板
    templates = [
        "The {fruit} is {color}.",
        "{fruit} is a {color} fruit.",
        "{fruit} tastes {adj}.",
        "I like to eat {fruit}.",
        "{fruit} and {fruit} are {adj}.",
        "The {color} {fruit} is {adj}.",
        "{fruit} looks {adj}.",
        "{adj} {fruit} is very popular.",
    ]
    
    # 生成句子
    sentences = []
    for _ in range(500):  # 生成500个句子
        template = random.choice(templates)
        
        # 填充模板
        if "{fruit}" in template:
            while "{fruit}" in template:
                template = template.replace("{fruit}", random.choice(fruits), 1)
        
        if "{color}" in template:
            template = template.replace("{color}", random.choice(colors))
        
        if "{adj}" in template:
            template = template.replace("{adj}", random.choice(adjectives))
        
        # 分词（简单按空格和标点分割）
        sentence = template.lower().replace(".", " .").replace(",", " ,").split()
        sentences.append(sentence)
    
    # 保存到文件
    with open(save_path, "w", encoding="utf-8") as f:
        for sent in sentences:
            f.write(" ".join(sent) + "\n")
    
    print(f"生成了 {len(sentences)} 个句子，保存到 {save_path}")
    return sentences

# =============================================================================
# 2. 数据预处理模块：Dataset 类
# =============================================================================
class Dataset:
    def __init__(self, sentences: List[List[str]], min_count: int = 2, 
                 window_size: int = 3, subsample_threshold: float = 1e-3):
        """
        初始化数据集
        参数:
            sentences: 分词后的句子列表
            min_count: 最小词频，低于此值的词将被替换为 <UNK>
            window_size: 上下文窗口大小
            subsample_threshold: 下采样阈值
        """
        self.sentences = sentences
        self.min_count = min_count
        self.window_size = window_size
        self.subsample_threshold = subsample_threshold
        
        # 构建词典
        self.word2idx, self.idx2word, self.word_counts = self._build_vocab()
        self.vocab_size = len(self.word2idx)
        
        # 下采样
        self.subsampled_sentences = self._subsample()
        
        # 计算负采样分布
        self.noise_dist = self._build_noise_distribution()
    
    def _build_vocab(self) -> Tuple[Dict[str, int], List[str], Dict[str, int]]:
        """构建词典"""
        # 统计词频
        word_counts = Counter()
        for sent in self.sentences:
            word_counts.update(sent)
        
        # 过滤低频词，添加 <UNK>
        word2idx = {"<UNK>": 0}
        idx2word = ["<UNK>"]
        
        for word, count in word_counts.items():
            if count >= self.min_count:
                word2idx[word] = len(idx2word)
                idx2word.append(word)
        
        # 更新词频统计（包含UNK）
        new_word_counts = {"<UNK>": 0}
        for word, count in word_counts.items():
            if count >= self.min_count:
                new_word_counts[word] = count
            else:
                new_word_counts["<UNK>"] += count
        
        return word2idx, idx2word, new_word_counts
    
    def _subsample(self) -> List[List[str]]:
        """下采样：丢弃高频词"""
        total_words = sum(self.word_counts.values())
        subsampled = []
        
        for sent in self.sentences:
            new_sent = []
            for word in sent:
                # 转换为UNK（如果不在词典中）
                if word not in self.word2idx:
                    word = "<UNK>"
                
                # 计算保留概率
                word_count = self.word_counts.get(word, 0)
                if word_count == 0:
                    continue
                
                # Word2Vec 下采样公式
                z = word_count / total_words
                keep_prob = (math.sqrt(z / self.subsample_threshold) + 1) * (self.subsample_threshold / z)
                keep_prob = min(keep_prob, 1.0)  # 概率不超过1
                
                if random.random() < keep_prob:
                    new_sent.append(word)
            
            if new_sent:  # 只保留非空句子
                subsampled.append(new_sent)
        
        return subsampled
    
    def _build_noise_distribution(self) -> np.ndarray:
        """构建负采样的噪声分布（词频的0.75次方）"""
        counts = np.array([self.word_counts[word] for word in self.idx2word])
        dist = counts ** 0.75
        dist = dist / dist.sum()
        return dist
    
    def get_negative_samples(self, exclude_idx: int, num_samples: int = 5) -> List[int]:
        """生成负样本"""
        samples = []
        while len(samples) < num_samples:
            idx = np.random.choice(self.vocab_size, p=self.noise_dist)
            if idx != exclude_idx:
                samples.append(idx)
        return samples
    
    def generate_training_pairs(self, model_type: str = "skipgram") -> List[Tuple[List[int], int, int]]:
        """
        生成训练对
        参数:
            model_type: "cbow" 或 "skipgram"
        返回:
            训练对列表，每个元素为 (上下文词索引列表/中心词索引, 目标词索引, 标签:1=正样本,0=负样本)
        """
        training_pairs = []
        
        for sent in self.subsampled_sentences:
            # 转换为索引
            sent_idx = [self.word2idx.get(word, 0) for word in sent]
            sent_len = len(sent_idx)
            
            for i, center_word in enumerate(sent_idx):
                # 动态窗口大小（1到window_size之间随机）
                current_window = random.randint(1, self.window_size)
                start = max(0, i - current_window)
                end = min(sent_len, i + current_window + 1)
                
                # 获取上下文词
                context = []
                for j in range(start, end):
                    if j != i:
                        context.append(sent_idx[j])
                
                if not context:
                    continue
                
                if model_type == "skipgram":
                    # Skip-Gram: 用中心词预测上下文词（每个上下文词作为一个正样本）
                    for ctx_word in context:
                        # 正样本
                        training_pairs.append(([center_word], ctx_word, 1))
                        # 负样本
                        for neg_word in self.get_negative_samples(ctx_word):
                            training_pairs.append(([center_word], neg_word, 0))
                
                elif model_type == "cbow":
                    # CBOW: 用上下文词预测中心词
                    # 正样本
                    training_pairs.append((context, center_word, 1))
                    # 负样本
                    for neg_word in self.get_negative_samples(center_word):
                        training_pairs.append((context, neg_word, 0))
        
        print(f"生成了 {len(training_pairs)} 个训练对")
        return training_pairs

# =============================================================================
# 3. 模型实现：CBOW 和 Skip-Gram
# =============================================================================
class Word2VecModel:
    def __init__(self, vocab_size: int, embed_dim: int = 30):
        """
        初始化 Word2Vec 模型
        参数:
            vocab_size: 词汇表大小
            embed_dim: 词向量维度
        """
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # 初始化词向量（随机）
        # W1: 输入向量矩阵 (vocab_size, embed_dim)
        self.W1 = np.random.uniform(-0.5 / embed_dim, 0.5 / embed_dim, (vocab_size, embed_dim))
        # W2: 输出向量矩阵 (vocab_size, embed_dim) - 用于负采样
        self.W2 = np.random.uniform(-0.5 / embed_dim, 0.5 / embed_dim, (vocab_size, embed_dim))
    
    def get_word_vector(self, word_idx: int) -> np.ndarray:
        """获取指定词的向量（使用W1）"""
        return self.W1[word_idx]
    
    def get_all_vectors(self) -> np.ndarray:
        """获取所有词向量（使用W1）"""
        return self.W1.copy()
    
    def save_vectors(self, path: str, idx2word: List[str]):
        """保存词向量到文件"""
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"{len(idx2word)} {self.embed_dim}\n")
            for idx, word in enumerate(idx2word):
                vec_str = " ".join([f"{x:.6f}" for x in self.W1[idx]])
                f.write(f"{word} {vec_str}\n")


class CBOW(Word2VecModel):
    def __init__(self, vocab_size: int, embed_dim: int = 30):
        super().__init__(vocab_size, embed_dim)
    
    def forward(self, context_indices: List[int]) -> np.ndarray:
        """
        前向传播：计算上下文词向量的平均值
        返回: (embed_dim,)
        """
        # 平均上下文向量
        h = np.mean(self.W1[context_indices], axis=0)
        return h
    
    def backward(self, context_indices: List[int], target_idx: int, label: int, 
                 lr: float = 0.01) -> float:
        """
        反向传播：使用负采样损失更新参数
        返回: 损失值
        """
        # 前向计算
        h = self.forward(context_indices)
        
        # 保存原始W2值（用于计算W1的梯度，遵循链式法则）
        w2_old = self.W2[target_idx].copy()
        
        # 计算分数
        score = np.dot(h, w2_old)
        
        # sigmoid函数
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
        
        # 计算预测值和损失
        pred = sigmoid(score)
        loss = -(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8))
        
        # 计算梯度
        grad = pred - label
        
        # 更新W2
        self.W2[target_idx] -= lr * grad * h
        
        # 更新W1（所有上下文词）- 使用原始的W2值计算梯度
        for ctx_idx in context_indices:
            self.W1[ctx_idx] -= lr * grad * w2_old / len(context_indices)
        
        return loss


class SkipGram(Word2VecModel):
    def __init__(self, vocab_size: int, embed_dim: int = 30):
        super().__init__(vocab_size, embed_dim)
    
    def forward(self, center_idx: int) -> np.ndarray:
        """
        前向传播：获取中心词向量
        返回: (embed_dim,)
        """
        return self.W1[center_idx]
    
    def backward(self, center_idx: int, target_idx: int, label: int, 
                 lr: float = 0.01) -> float:
        """
        反向传播：使用负采样损失更新参数
        返回: 损失值
        """
        # 前向计算
        h = self.forward(center_idx)
        
        # 保存原始W2值（用于计算W1的梯度，遵循链式法则）
        w2_old = self.W2[target_idx].copy()
        
        # 计算分数
        score = np.dot(h, w2_old)
        
        # sigmoid函数
        def sigmoid(x):
            return 1 / (1 + np.exp(-x))
        
        # 计算预测值和损失
        pred = sigmoid(score)
        loss = -(label * np.log(pred + 1e-8) + (1 - label) * np.log(1 - pred + 1e-8))
        
        # 计算梯度
        grad = pred - label
        
        # 更新W2
        self.W2[target_idx] -= lr * grad * h
        
        # 更新W1 - 使用原始的W2值计算梯度
        self.W1[center_idx] -= lr * grad * w2_old
        
        return loss

# =============================================================================
# 4. 训练器：Trainer 类
# =============================================================================
class Trainer:
    def __init__(self, model, dataset: Dataset, lr: float = 0.01, 
                 batch_size: int = 128, epochs: int = 5):
        """
        初始化训练器
        参数:
            model: CBOW 或 SkipGram 模型实例
            dataset: Dataset 实例
            lr: 学习率
            batch_size: 批量大小
            epochs: 训练轮数
        """
        self.model = model
        self.dataset = dataset
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.model_type = "cbow" if isinstance(model, CBOW) else "skipgram"
    
    def train(self) -> List[float]:
        """训练模型"""
        # 生成训练对
        training_pairs = self.dataset.generate_training_pairs(self.model_type)
        total_batches = len(training_pairs) // self.batch_size
        
        print(f"开始训练 {self.model_type.upper()} 模型...")
        print(f"词汇表大小: {self.dataset.vocab_size}")
        print(f"训练对数量: {len(training_pairs)}")
        print(f"每轮批次数量: {total_batches}")
        
        start_time = time.time()
        epoch_losses = []
        
        for epoch in range(self.epochs):
            # 打乱训练数据
            random.shuffle(training_pairs)
            total_loss = 0.0
            batch_loss = 0.0
            
            for i in range(0, len(training_pairs), self.batch_size):
                batch = training_pairs[i:i + self.batch_size]
                
                for inputs, target, label in batch:
                    if self.model_type == "cbow":
                        loss = self.model.backward(inputs, target, label, self.lr)
                    else:  # skipgram
                        loss = self.model.backward(inputs[0], target, label, self.lr)
                    
                    batch_loss += loss
                
                # 每100个批次打印一次
                if (i // self.batch_size + 1) % 100 == 0:
                    avg_loss = batch_loss / (self.batch_size * 100)
                    print(f"Epoch {epoch + 1}/{self.epochs}, "
                          f"Batch {i // self.batch_size + 1}/{total_batches}, "
                          f"Average Loss: {avg_loss:.4f}")
                    total_loss += batch_loss
                    batch_loss = 0.0
            
            # 计算本轮平均损失
            total_loss += batch_loss
            avg_epoch_loss = total_loss / len(training_pairs)
            epoch_losses.append(avg_epoch_loss)
            
            print(f"Epoch {epoch + 1}/{self.epochs} 完成，平均损失: {avg_epoch_loss:.4f}")
            
            # 学习率衰减
            self.lr *= 0.9
        
        end_time = time.time()
        print(f"训练完成！耗时: {end_time - start_time:.2f} 秒")
        
        return epoch_losses

# =============================================================================
# 5. 评测与可视化模块
# =============================================================================
class Evaluator:
    def __init__(self, model, idx2word: List[str], word2idx: Dict[str, int]):
        self.model = model
        self.idx2word = idx2word
        self.word2idx = word2idx
    
    def cosine_similarity(self, word1: str, word2: str) -> Optional[float]:
        """计算两个词的余弦相似度"""
        if word1 not in self.word2idx or word2 not in self.word2idx:
            print(f"警告: '{word1}' 或 '{word2}' 不在词汇表中")
            return None
        
        vec1 = self.model.get_word_vector(self.word2idx[word1])
        vec2 = self.model.get_word_vector(self.word2idx[word2])
        
        # 计算余弦相似度
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def most_similar(self, word: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """查找最相似的词"""
        if word not in self.word2idx:
            print(f"警告: '{word}' 不在词汇表中")
            return []
        
        target_vec = self.model.get_word_vector(self.word2idx[word])
        similarities = []
        
        for idx, w in enumerate(self.idx2word):
            if w == word or w == "<UNK>":
                continue
            
            vec = self.model.get_word_vector(idx)
            sim = np.dot(target_vec, vec) / (np.linalg.norm(target_vec) * np.linalg.norm(vec))
            similarities.append((w, sim))
        
        # 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]
    
    def visualize_embeddings(self, words: Optional[List[str]] = None, 
                             save_path: Optional[str] = None):
        """使用PCA降维并可视化词向量"""
        # 获取所有词向量
        all_vectors = self.model.get_all_vectors()
        
        # 如果指定了词，只显示这些词
        if words:
            indices = [self.word2idx[w] for w in words if w in self.word2idx]
            vectors = all_vectors[indices]
            display_words = [self.idx2word[idx] for idx in indices]
        else:
            # 排除UNK，随机选择一些词显示
            indices = [i for i, w in enumerate(self.idx2word) if w != "<UNK>"]
            if len(indices) > 50:  # 最多显示50个词
                indices = random.sample(indices, 50)
            vectors = all_vectors[indices]
            display_words = [self.idx2word[idx] for idx in indices]
        
        # PCA降维到2D
        pca = PCA(n_components=2, random_state=42)
        vectors_2d = pca.fit_transform(vectors)
        
        # 绘制散点图
        plt.figure(figsize=(12, 8))
        plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.7)
        
        # 添加标签
        for i, word in enumerate(display_words):
            plt.annotate(word, (vectors_2d[i, 0], vectors_2d[i, 1]), 
                         fontsize=10, alpha=0.8)
        
        plt.title("Word Embeddings Visualization (PCA)", fontsize=14)
        plt.xlabel("PC1", fontsize=12)
        plt.ylabel("PC2", fontsize=12)
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"可视化图已保存到 {save_path}")
        
        plt.show()
        
        # 打印坐标
        print("\n词向量2D坐标:")
        for word, (x, y) in zip(display_words, vectors_2d):
            print(f"{word}: ({x:.4f}, {y:.4f})")

# =============================================================================
# 主函数：整合所有模块
# =============================================================================
def main():
    print("=" * 60)
    print("Word2Vec 训练与评测项目")
    print("=" * 60)
    
    # 1. 生成语料库
    print("\n[1/6] 生成模拟语料库...")
    sentences = generate_corpus()
    
    # 2. 数据预处理
    print("\n[2/6] 数据预处理...")
    dataset = Dataset(sentences, min_count=2, window_size=3, subsample_threshold=1e-3)
    print(f"词汇表大小: {dataset.vocab_size}")
    print(f"词典示例（前20个）: {dataset.idx2word[:20]}")
    
    # 3. 训练CBOW模型
    print("\n" + "=" * 60)
    print("[3/6] 训练CBOW模型...")
    print("=" * 60)
    
    cbow_model = CBOW(vocab_size=dataset.vocab_size, embed_dim=30)
    cbow_trainer = Trainer(cbow_model, dataset, lr=0.02, batch_size=64, epochs=5)
    cbow_losses = cbow_trainer.train()
    cbow_model.save_vectors("cbow_vectors.txt", dataset.idx2word)
    
    # 4. 训练Skip-Gram模型
    print("\n" + "=" * 60)
    print("[4/6] 训练Skip-Gram模型...")
    print("=" * 60)
    
    skipgram_model = SkipGram(vocab_size=dataset.vocab_size, embed_dim=30)
    skipgram_trainer = Trainer(skipgram_model, dataset, lr=0.02, batch_size=64, epochs=5)
    skipgram_losses = skipgram_trainer.train()
    skipgram_model.save_vectors("skipgram_vectors.txt", dataset.idx2word)
    
    # 5. 评测模型
    print("\n" + "=" * 60)
    print("[5/6] 模型评测...")
    print("=" * 60)
    
    cbow_evaluator = Evaluator(cbow_model, dataset.idx2word, dataset.word2idx)
    skipgram_evaluator = Evaluator(skipgram_model, dataset.idx2word, dataset.word2idx)
    
    # 测试词对
    test_pairs = [
        ("apple", "banana"),
        ("red", "green"),
        ("apple", "red"),
        ("sweet", "juicy"),
        ("fruit", "color")
    ]
    
    print("\n词对余弦相似度比较:")
    print(f"{'词对':<25} {'CBOW':<10} {'Skip-Gram':<10}")
    print("-" * 45)
    
    for w1, w2 in test_pairs:
        cbow_sim = cbow_evaluator.cosine_similarity(w1, w2) or 0
        skip_sim = skipgram_evaluator.cosine_similarity(w1, w2) or 0
        print(f"{w1} - {w2:<15} {cbow_sim:<10.4f} {skip_sim:<10.4f}")
    
    # 查找相似词
    print("\nCBOW模型 - 'apple'的相似词:")
    for word, sim in cbow_evaluator.most_similar("apple", top_n=5):
        print(f"  {word}: {sim:.4f}")
    
    print("\nSkip-Gram模型 - 'apple'的相似词:")
    for word, sim in skipgram_evaluator.most_similar("apple", top_n=5):
        print(f"  {word}: {sim:.4f}")
    
    # 6. 可视化
    print("\n" + "=" * 60)
    print("[6/6] 词向量可视化...")
    print("=" * 60)
    
    # 选择一些关键词进行可视化
    display_words = [
        "apple", "banana", "orange", "grape", "strawberry",
        "red", "green", "yellow", "blue", "purple",
        "sweet", "sour", "juicy", "fresh", "ripe",
        "fruit", "color", "eat", "like"
    ]
    
    print("\nCBOW词向量可视化:")
    cbow_evaluator.visualize_embeddings(
        words=[w for w in display_words if w in dataset.word2idx],
        save_path="cbow_visualization.png"
    )
    
    print("\nSkip-Gram词向量可视化:")
    skipgram_evaluator.visualize_embeddings(
        words=[w for w in display_words if w in dataset.word2idx],
        save_path="skipgram_visualization.png"
    )
    
    print("\n" + "=" * 60)
    print("项目完成！")
    print("=" * 60)
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(cbow_losses) + 1), cbow_losses, marker='o', label='CBOW')
    plt.plot(range(1, len(skipgram_losses) + 1), skipgram_losses, marker='s', label='Skip-Gram')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig('loss_comparison.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
