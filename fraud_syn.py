import pandas as pd
import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 读取数据
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# 分词 + 特征拼接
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

train_text = train_df.apply(build_text, axis=1)
test_text = test_df.apply(build_text, axis=1)

# 标签处理
train_df["fraud_type"].fillna("未知诈骗")
test_df["fraud_type"].fillna("未知诈骗")
y_train = train_df["is_fraud"].fillna(0).astype(int)
y_test = test_df["is_fraud"].fillna(0).astype(int)

# 关键词替换字典
keyword_dict = {
    "好": "差",
    "优秀": "糟糕",
    "满意": "不满",
    "喜欢": "讨厌",
    "正面": "负面",
    "成功": "失败",
    "高兴": "难过"
}

# 生成仅使用关键词替换的对抗样本
def generate_synonym_replacement_samples(texts, labels, keyword_dict, replace_ratio=0.2):
    adversarial_texts = []
    adversarial_labels = []
    for text, label in zip(texts, labels):
        words = list(jieba.cut(text))
        new_words = []
        for word in words:
            if np.random.rand() < replace_ratio and word in keyword_dict:
                new_words.append(keyword_dict[word])
            else:
                new_words.append(word)
        adversarial_texts.append(" ".join(new_words))
        adversarial_labels.append(label)
    return adversarial_texts, adversarial_labels

# 消融实验：生成对抗样本并增强训练数据
synonym_adversarial_train_text, synonym_adversarial_train_labels = generate_synonym_replacement_samples(train_text, y_train, keyword_dict)

augmented_train_text_syn = np.concatenate([train_text, synonym_adversarial_train_text])
augmented_train_labels_syn = np.concatenate([y_train, synonym_adversarial_train_labels])

# TF-IDF 向量化
tfidf_syn = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), tokenizer=jieba.lcut)
X_train_syn = tfidf_syn.fit_transform(augmented_train_text_syn)
X_test_syn = tfidf_syn.transform(test_text)

# 训练模型
clf_syn = LogisticRegression(max_iter=2000, C=5.0)
clf_syn.fit(X_train_syn, augmented_train_labels_syn)

# 预测 & 评估
y_pred_syn = clf_syn.predict(X_test_syn)
acc_overall_syn = accuracy_score(y_test, y_pred_syn)
acc_fraud_syn = accuracy_score(y_test[y_test == 1], y_pred_syn[y_test == 1])
acc_non_fraud_syn = accuracy_score(y_test[y_test == 0], y_pred_syn[y_test == 0])

print(f"消融实验后的总准确率: {acc_overall_syn:.4f}")
print(f"消融实验后的诈骗类准确率: {acc_fraud_syn:.4f}")
print(f"消融实验后的非诈骗类准确率: {acc_non_fraud_syn:.4f}")