import random
import math
from collections import defaultdict
from typing import List, Dict, Tuple


def generate_corpus() -> List[str]:
    sentences = [
        "今天天气真好，阳光明媚。",
        "明天可能会下雨，记得带伞。",
        "我喜欢在晴天出去散步。",
        "这个周末天气很棒。",
        "夏天很热，冬天很冷。",
        "春天来了，花儿开了。",
        "秋天是收获的季节。",
        "天气预报说后天有雪。",
        "早上起来看到外面下雾了。",
        "暴风雨即将来临。",
        "你好，很高兴认识你。",
        "今天你过得怎么样？",
        "我正在学习自然语言处理。",
        "这本书很有趣，我推荐给你。",
        "请问现在几点了？",
        "我们一起去吃饭吧。",
        "最近工作很忙。",
        "周末你有什么计划？",
        "我喜欢听音乐和看电影。",
        "这道菜味道很不错。",
        "请问洗手间在哪里？",
        "我需要买一些日用品。",
        "明天见！",
        "祝你生日快乐！",
        "谢谢你帮我这个忙。",
        "对不起，我迟到了。",
        "没关系，不用客气。",
        "请稍等一下。",
        "我同意你的观点。",
        "这个问题很有意思。",
        "从前有一座山，山上有座庙。",
        "庙里住着一个老和尚。",
        "老和尚给小和尚讲故事。",
        "故事讲的是从前的故事。",
        "小和尚听得很认真。",
        "有一天，小和尚长大了。",
        "他也开始给新的小和尚讲故事。",
        "这个故事就这样传下去了。",
        "山上的风景很美。",
        "和尚们过着平静的生活。",
        "太阳从东方升起。",
        "太阳从西方落下。",
        "月亮在夜晚照亮大地。",
        "星星在夜空中闪烁。",
        "地球绕着太阳转。",
        "一年有四个季节。",
        "每个月大约有三十天。",
        "一周有七天。",
        "一天有二十四小时。",
        "时间过得很快。",
        "我们要珍惜时间。",
        "学习使人进步。",
        "知识就是力量。",
        "读书破万卷，下笔如有神。",
        "学而时习之，不亦说乎。",
        "三人行，必有我师焉。",
        "温故而知新。",
        "不积跬步，无以至千里。",
        "千里之行，始于足下。",
        "坚持就是胜利。",
        "失败是成功之母。",
        "世上无难事，只怕有心人。",
        "有志者事竟成。",
        "勤能补拙。",
        "天道酬勤。",
        "一分耕耘，一分收获。",
        "机会总是留给有准备的人。",
        "今天是个好日子。",
        "我们要好好努力。",
        "梦想终会实现。",
        "相信自己很重要。",
        "团结就是力量。",
        "合作才能共赢。",
        "诚信是做人之本。",
        "尊重他人就是尊重自己。",
        "帮助别人是快乐的。",
        "感恩让生活更美好。",
        "健康是最重要的财富。",
        "运动有益健康。",
        "早睡早起身体好。",
        "饮食要均衡。",
        "多喝水对身体好。",
        "保持心情愉快。",
        "笑一笑，十年少。",
        "朋友是人生的财富。",
        "家人是最亲近的人。",
        "爱情是美好的。",
        "孩子是未来的希望。",
        "教育改变命运。",
        "科技改变生活。",
        "互联网连接世界。",
        "人工智能发展迅速。",
        "机器学习很有趣。",
        "深度学习是热门领域。",
        "自然语言处理应用广泛。",
        "计算机视觉发展很快。",
        "数据科学越来越重要。",
        "编程是一项有用的技能。",
        "Python是一门流行的语言。",
        "算法是计算机科学的核心。",
        "数据结构很重要。",
        "软件工程需要团队协作。",
        "项目管理需要经验。",
        "沟通能力很重要。",
        "领导力可以培养。",
        "创新推动发展。",
        "创业需要勇气。",
        "投资需要智慧。",
        "理财从储蓄开始。",
        "消费要理性。",
        "环保人人有责。",
        "保护地球家园。",
        "节约用水用电。",
        "垃圾分类很重要。",
        "绿色出行更环保。",
        "可持续发展是目标。",
        "和平是人类共同的愿望。",
        "世界需要更多理解。",
        "文化交流促进友谊。",
        "旅行开阔眼界。",
        "阅读丰富心灵。",
        "音乐陶冶情操。",
        "艺术美化生活。",
        "体育强健体魄。",
        "美食让人愉悦。",
        "生活充满希望。",
    ]
    return sentences


class NGramModel:
    def __init__(self, n: int):
        self.n = n
        self.ngram_counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.context_counts: Dict[Tuple[str, ...], int] = defaultdict(int)
        self.vocabulary: set = set()
        self.vocab_size: int = 0
    
    def tokenize(self, text: str) -> List[str]:
        return list(text)
    
    def train(self, corpus: List[str]):
        print(f"开始训练 {self.n}-Gram 模型...")
        print(f"语料库大小: {len(corpus)} 句")
        
        for sentence in corpus:
            tokens = self.tokenize(sentence)
            self.vocabulary.update(tokens)
            
            padded_tokens = ['<s>'] * (self.n - 1) + tokens + ['</s>']
            
            for i in range(len(padded_tokens) - self.n + 1):
                ngram = tuple(padded_tokens[i:i + self.n])
                context = tuple(padded_tokens[i:i + self.n - 1])
                
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
        
        self.vocab_size = len(self.vocabulary)
        print(f"词汇表大小: {self.vocab_size}")
        print(f"N-Gram 类型数: {len(self.ngram_counts)}")
        print(f"Context 类型数: {len(self.context_counts)}")
        print("训练完成！\n")
    
    def probability(self, word: str, context: Tuple[str, ...]) -> float:
        ngram = context + (word,)
        ngram_count = self.ngram_counts.get(ngram, 0)
        context_count = self.context_counts.get(context, 0)
        
        if context_count == 0:
            return 1.0 / self.vocab_size
        
        probability = (ngram_count + 1) / (context_count + self.vocab_size)
        return probability
    
    def predict_next_word(self, context: List[str]) -> str:
        if len(context) < self.n - 1:
            context = ['<s>'] * (self.n - 1 - len(context)) + context
        else:
            context = context[-(self.n - 1):]
        
        context_tuple = tuple(context)
        
        candidates = list(self.vocabulary) + ['</s>']
        
        best_word = None
        best_prob = -1
        
        for word in candidates:
            prob = self.probability(word, context_tuple)
            if prob > best_prob:
                best_prob = prob
                best_word = word
        
        return best_word
    
    def generate_text(self, prefix: str = "", max_length: int = 50) -> str:
        if prefix:
            tokens = self.tokenize(prefix)
        else:
            tokens = []
        
        context = ['<s>'] * (self.n - 1) + tokens
        
        generated = list(tokens)
        
        for _ in range(max_length):
            current_context = context[-(self.n - 1):]
            next_word = self.predict_next_word(current_context)
            
            if next_word == '</s>':
                break
            
            generated.append(next_word)
            context.append(next_word)
        
        return ''.join(generated)
    
    def sentence_probability(self, sentence: str) -> float:
        tokens = self.tokenize(sentence)
        padded_tokens = ['<s>'] * (self.n - 1) + tokens + ['</s>']
        
        log_prob = 0.0
        
        for i in range(self.n - 1, len(padded_tokens)):
            context = tuple(padded_tokens[i - self.n + 1:i])
            word = padded_tokens[i]
            
            prob = self.probability(word, context)
            
            if prob > 0:
                log_prob += math.log(prob)
        
        return log_prob
    
    def perplexity(self, test_corpus: List[str]) -> float:
        print("计算困惑度...")
        
        total_log_prob = 0.0
        total_words = 0
        
        for sentence in test_corpus:
            tokens = self.tokenize(sentence)
            total_words += len(tokens) + 1
            
            total_log_prob += self.sentence_probability(sentence)
        
        avg_log_prob = total_log_prob / total_words
        perplexity = math.exp(-avg_log_prob)
        
        return perplexity


def main():
    print("=" * 60)
    print("N-Gram 语言模型演示")
    print("=" * 60)
    print()
    
    corpus = generate_corpus()
    print(f"生成语料库完成，共 {len(corpus)} 句")
    print(f"示例句子:")
    for i in range(5):
        print(f"  {i+1}. {corpus[i]}")
    print()
    
    random.shuffle(corpus)
    split_idx = int(len(corpus) * 0.8)
    train_corpus = corpus[:split_idx]
    test_corpus = corpus[split_idx:]
    
    print(f"训练集大小: {len(train_corpus)} 句")
    print(f"测试集大小: {len(test_corpus)} 句")
    print()
    
    for n in [2, 3, 4]:
        print("=" * 60)
        print(f"训练 {n}-Gram 模型")
        print("=" * 60)
        
        model = NGramModel(n=n)
        model.train(train_corpus)
        
        print("-" * 40)
        print("文本生成示例:")
        print("-" * 40)
        
        prefixes = ["今天", "我", "天气", ""]
        for prefix in prefixes:
            generated = model.generate_text(prefix=prefix, max_length=30)
            prefix_display = f"'{prefix}'" if prefix else "(无前缀)"
            print(f"前缀 {prefix_display} -> {generated}")
        
        print()
        
        pp = model.perplexity(test_corpus)
        print(f"测试集困惑度 (Perplexity): {pp:.2f}")
        print()
    
    print("=" * 60)
    print("演示完成！")
    print("=" * 60)
    
    print("\n说明:")
    print("- N值越大，模型能捕捉更长的上下文依赖")
    print("- 但N值过大时，数据稀疏问题更严重")
    print("- Add-1平滑可以处理未见的N-Gram")
    print("- 困惑度越低，模型性能越好")


if __name__ == "__main__":
    main()
