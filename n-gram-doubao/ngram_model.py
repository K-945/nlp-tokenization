import random
import math
from collections import defaultdict


def generate_corpus(num_sentences=150):
    """Generate a simulated corpus about weather and daily conversations."""
    subjects = [
        "我", "你", "他", "她", "我们", "你们", "他们", "今天", "明天", "昨天",
        "天气", "太阳", "月亮", "星星", "云", "雨", "雪", "风", "温度", "空气"
    ]
    verbs = [
        "是", "去", "看", "听", "说", "吃", "喝", "走", "跑", "喜欢",
        "觉得", "希望", "想要", "感觉", "看起来", "变成", "持续", "开始", "结束"
    ]
    adjectives = [
        "好的", "坏的", "美丽的", "丑陋的", "快乐的", "悲伤的", "温暖的", "寒冷的",
        "炎热的", "凉爽的", "晴朗的", "多云的", "下雨的", "下雪的", "刮风的"
    ]
    nouns = [
        "公园", "学校", "家里", "办公室", "超市", "餐厅", "电影院", "商场",
        "早上", "下午", "晚上", "春天", "夏天", "秋天", "冬天", "明天", "昨天"
    ]
    endings = ["。", "！", "？"]
    
    corpus = []
    for _ in range(num_sentences):
        sentence = []
        # Random sentence structure
        structure = random.choice([
            [subjects, verbs, adjectives, endings],
            [subjects, verbs, nouns, endings],
            [subjects, verbs, adjectives, nouns, endings],
            [subjects, adjectives, verbs, endings],
            [adjectives, subjects, verbs, endings]
        ])
        
        for word_list in structure:
            sentence.append(random.choice(word_list))
        
        corpus.append("".join(sentence))
    
    return corpus


def tokenize(text):
    """Simple tokenization for Chinese text (character-level)."""
    return list(text)


class NGramModel:
    def __init__(self, n=2, smoothing="add1"):
        """
        Initialize the N-Gram model.
        
        Args:
            n: Order of the N-Gram (2 for bigram, 3 for trigram, etc.)
            smoothing: Smoothing technique ("add1" for Laplace smoothing)
        """
        self.n = n
        self.smoothing = smoothing
        self.ngram_counts = defaultdict(int)
        self.context_counts = defaultdict(int)
        self.vocab = set()
        self.vocab_size = 0
        
    def train(self, corpus):
        """Train the model on the given corpus."""
        print(f"Training {self.n}-Gram model...")
        
        for sentence in corpus:
            tokens = tokenize(sentence)
            self.vocab.update(tokens)
            
            # Add padding tokens for context
            padded_tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
            
            for i in range(len(padded_tokens) - self.n + 1):
                ngram = tuple(padded_tokens[i:i+self.n])
                context = tuple(padded_tokens[i:i+self.n-1])
                
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
        
        self.vocab_size = len(self.vocab)
        print(f"Training complete. Vocabulary size: {self.vocab_size}")
        print(f"Number of unique {self.n}-grams: {len(self.ngram_counts)}")
    
    def get_probability(self, word, context):
        """
        Calculate the conditional probability P(word | context) with smoothing.
        
        Args:
            word: The target word
            context: Tuple of previous (n-1) words
            
        Returns:
            Probability value
        """
        ngram = context + (word,)
        ngram_count = self.ngram_counts.get(ngram, 0)
        context_count = self.context_counts.get(context, 0)
        
        if self.smoothing == "add1":
            # Add-1 (Laplace) smoothing
            return (ngram_count + 1) / (context_count + self.vocab_size)
        else:
            # No smoothing
            if context_count == 0:
                return 0.0
            return ngram_count / context_count
    
    def predict_next_word(self, context, top_k=5):
        """
        Predict the next most probable words given the context.
        
        Args:
            context: Tuple of previous (n-1) words
            top_k: Number of top predictions to return
            
        Returns:
            List of (word, probability) tuples sorted by probability
        """
        # Ensure context has the right length
        if len(context) < self.n - 1:
            context = ("<s>",) * (self.n - 1 - len(context)) + context
        elif len(context) > self.n - 1:
            context = context[-(self.n - 1):]
        
        probabilities = []
        for word in self.vocab:
            prob = self.get_probability(word, context)
            probabilities.append((word, prob))
        
        # Sort by probability descending
        probabilities.sort(key=lambda x: x[1], reverse=True)
        return probabilities[:top_k]
    
    def generate_text(self, max_length=50, start_context=None):
        """
        Generate text using the trained model.
        
        Args:
            max_length: Maximum length of generated text
            start_context: Optional starting context
            
        Returns:
            Generated text string
        """
        if start_context is None:
            context = ("<s>",) * (self.n - 1)
        else:
            context = tuple(tokenize(start_context))
            if len(context) < self.n - 1:
                context = ("<s>",) * (self.n - 1 - len(context)) + context
            elif len(context) > self.n - 1:
                context = context[-(self.n - 1):]
        
        generated = list(context)
        generated_text = []
        
        for _ in range(max_length):
            predictions = self.predict_next_word(context, top_k=10)
            if not predictions:
                break
            
            # Sample from top predictions (weighted by probability)
            words, probs = zip(*predictions)
            total_prob = sum(probs)
            normalized_probs = [p / total_prob for p in probs]
            
            next_word = random.choices(words, weights=normalized_probs, k=1)[0]
            
            if next_word == "</s>":
                break
            
            generated_text.append(next_word)
            generated.append(next_word)
            context = tuple(generated[-(self.n - 1):])
        
        return "".join(generated_text)
    
    def calculate_perplexity(self, test_corpus):
        """
        Calculate perplexity on the test corpus.
        
        Args:
            test_corpus: List of test sentences
            
        Returns:
            Perplexity score
        """
        total_log_prob = 0.0
        total_words = 0
        
        for sentence in test_corpus:
            tokens = tokenize(sentence)
            padded_tokens = ["<s>"] * (self.n - 1) + tokens + ["</s>"]
            total_words += len(tokens) + 1  # +1 for </s>
            
            for i in range(len(padded_tokens) - self.n + 1):
                ngram = tuple(padded_tokens[i:i+self.n])
                context = tuple(padded_tokens[i:i+self.n-1])
                word = padded_tokens[i+self.n-1]
                
                prob = self.get_probability(word, context)
                if prob > 0:
                    total_log_prob += math.log(prob)
                else:
                    # Avoid log(0) with a small epsilon
                    total_log_prob += math.log(1e-10)
        
        # Perplexity = 2^(-(1/N) * sum(log2 P(w_i|context)))
        # Using natural log: exp(-(1/N) * sum(ln P)) = 2^(-(1/N) * sum(log2 P))
        if total_words == 0:
            return float('inf')
        
        perplexity = math.exp(-total_log_prob / total_words)
        return perplexity


def main():
    # Set random seed for reproducibility
    random.seed(42)
    
    # 1. Generate corpus
    print("=" * 60)
    print("Step 1: Generating corpus...")
    corpus = generate_corpus(150)
    print(f"Generated {len(corpus)} sentences")
    print("Sample sentences:")
    for i, sent in enumerate(corpus[:3]):
        print(f"  {i+1}. {sent}")
    
    # 2. Split into train and test sets
    print("\n" + "=" * 60)
    print("Step 2: Splitting corpus into train and test sets...")
    random.shuffle(corpus)
    split_idx = int(0.8 * len(corpus))
    train_corpus = corpus[:split_idx]
    test_corpus = corpus[split_idx:]
    print(f"Training set size: {len(train_corpus)} sentences")
    print(f"Test set size: {len(test_corpus)} sentences")
    
    # 3. Train models with different N values
    print("\n" + "=" * 60)
    print("Step 3: Training N-Gram models...")
    
    models = {}
    for n in [2, 3]:
        model = NGramModel(n=n, smoothing="add1")
        model.train(train_corpus)
        models[n] = model
    
    # 4. Generate text samples
    print("\n" + "=" * 60)
    print("Step 4: Generating text samples...")
    
    for n, model in models.items():
        print(f"\n{n}-Gram model generated text:")
        for i in range(3):
            generated = model.generate_text(max_length=30)
            print(f"  Sample {i+1}: {generated}")
    
    # 5. Evaluate models
    print("\n" + "=" * 60)
    print("Step 5: Evaluating models with perplexity...")
    
    for n, model in models.items():
        perplexity = model.calculate_perplexity(test_corpus)
        print(f"{n}-Gram model perplexity on test set: {perplexity:.2f}")
    
    print("\n" + "=" * 60)
    print("All steps completed successfully!")


if __name__ == "__main__":
    main()
