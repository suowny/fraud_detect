import pandas as pd
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from collections import Counter

# 1. 读取数据
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

#test
print(train_df.isnull().sum())
print(test_df.isnull().sum())

# 2. 分词 + 特征拼接
def build_text(row):
    dial = str(row["specific_dialogue_content"])
    fact = str(row.get("Factual Authenticity / Truthfulness", ""))
    comp = str(row.get("completeness", ""))
    clar = str(row.get("clarity", ""))
    rel = str(row.get("relevance", ""))
    pers = str(row.get("personalization", ""))
    call = str(row.get("call_type", ""))
    ftype = str(row.get("fraud_type", ""))
    total = " ".join([dial, fact, comp, clar, rel, pers, call, ftype])
    return " ".join(jieba.lcut(total))

# 3. 标签处理
train_df["fraud_type"].fillna("未知诈骗")
test_df["fraud_type"].fillna("未知诈骗")
y_train = train_df["is_fraud"].fillna(0).astype(int)
y_test = test_df["is_fraud"].fillna(0).astype(int)

train_text = train_df.apply(build_text, axis=1)
test_text = test_df.apply(build_text, axis=1)

print(len(train_text))
print(len(test_text))

print(len(y_train))
print(len(y_test))

# 4. 关键词替换字典
keyword_dict = {
    "好": "差",
    "优秀": "糟糕",
    "满意": "不满",
    "喜欢": "讨厌",
    "正面": "负面",
    "成功": "失败",
    "高兴": "难过"
}

# 5. 先验句子集合
priors = ["这个产品很糟糕", "服务态度差", "体验不好"]  # 示例先验句子

# 6. 分析关键词偏差
def analyze_keyword_bias(priors, keyword_dict):
    """
    分析关键词偏差
    :param priors: 先验句子集合
    :param keyword_dict: 关键词替换字典
    :return: 带有偏差的关键词字典
    """
    prior_words = [word for prior in priors for word in jieba.cut(prior)]
    word_counts = Counter(prior_words)
    biased_keywords = {word: keyword_dict[word] for word in keyword_dict if word_counts[word] > 10}
    return biased_keywords

biased_keywords = analyze_keyword_bias(priors, keyword_dict)

# 7. 生成对抗样本
def generate_adversarial_samples_with_priors(texts, labels, priors, keyword_dict, replace_ratio=0.2):
    """
    基于先验句子集合的对抗样本生成器
    :param texts: 原始文本列表
    :param labels: 原始标签列表
    :param priors: 先验句子集合
    :param keyword_dict: 关键词替换字典
    :param replace_ratio: 替换比例
    :return: 对抗样本文本列表和对应的标签
    """
    adversarial_texts = []
    adversarial_labels = []  # 初始化对抗样本标签列表
    for text, label in zip(texts, labels):  # 同时迭代文本和标签
        words = list(jieba.cut(text))
        new_words = []
        for word in words:
            if np.random.rand() < replace_ratio and word in keyword_dict:
                new_words.append(keyword_dict[word])
            else:
                new_words.append(word)
        adversarial_texts.append(" ".join(new_words))
        adversarial_labels.append(label)  # 保存标签
    return adversarial_texts, adversarial_labels

# 生成对抗样本
adversarial_train_text, adversarial_train_labels = generate_adversarial_samples_with_priors(train_text, y_train, priors, biased_keywords)

# 检查对抗样本长度
print("adversarial_train_text:",len(adversarial_train_text))
print("adversarial_train_labels:",len(adversarial_train_labels))

# 8. 增强训练数据
augmented_train_text = np.concatenate([train_text, adversarial_train_text])
augmented_train_labels = np.concatenate([y_train, adversarial_train_labels])

# 检查增强后的数据长度
print("augmented_train_text",len(augmented_train_text))
print("augmented_train_labels",len(augmented_train_labels))

# 9. TF-IDF向量化
tfidf_augmented = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), tokenizer=jieba.lcut)
X_train_augmented = tfidf_augmented.fit_transform(augmented_train_text)
X_test_augmented = tfidf_augmented.transform(test_text)

# 检查向量化后的数据形状
print(X_train_augmented.shape)
print(X_test_augmented.shape)

# 10. 训练模型
clf_augmented = LogisticRegression(max_iter=2000, C=5.0)
clf_augmented.fit(X_train_augmented, augmented_train_labels)

# 11. 预测 & 评估
y_pred_augmented = clf_augmented.predict(X_test_augmented)
acc_overall_augmented = accuracy_score(y_test, y_pred_augmented)
acc_fraud_augmented = accuracy_score(y_test[y_test == 1], y_pred_augmented[y_test == 1])
acc_non_fraud_augmented = accuracy_score(y_test[y_test == 0], y_pred_augmented[y_test == 0])

print(f"改写数据后的总准确率: {acc_overall_augmented:.4f}")
print(f"改写数据后的诈骗类准确率: {acc_fraud_augmented:.4f}")
print(f"改写数据后的非诈骗类准确率: {acc_non_fraud_augmented:.4f}")