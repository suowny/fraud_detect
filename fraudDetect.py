import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. 读数据
train_df = pd.read_csv("train.csv")
test_df  = pd.read_csv("test.csv")

# 2. 分词 + 特征拼接（含 call_type & fraud_type）
def build_text(row):
    dial  = str(row["specific_dialogue_content"])
    fact  = str(row.get("Factual Authenticity / Truthfulness", ""))
    comp  = str(row.get("completeness", ""))
    clar  = str(row.get("clarity", ""))
    rel   = str(row.get("relevance", ""))
    pers  = str(row.get("personalization", ""))
    call  = str(row.get("call_type", ""))
    ftype = str(row.get("fraud_type", ""))
    total = " ".join([dial, fact, comp, clar, rel, pers, call, ftype])
    return " ".join(jieba.lcut(total))

train_text = train_df.apply(build_text, axis=1)
test_text  = test_df.apply(build_text, axis=1)

# 3. 标签处理
y_train = train_df["is_fraud"].fillna(0).astype(int)
y_test  = test_df["is_fraud"].fillna(0).astype(int)

#TF-IDF 向量化
tfidf = TfidfVectorizer(max_features=40000, ngram_range=(1,2))
X_train = tfidf.fit_transform(train_text)
X_test  = tfidf.transform(test_text)

#训练模型
clf = LogisticRegression(max_iter=2000, C=5.0)
clf.fit(X_train, y_train)

# 6. 预测 & 评估
y_pred = clf.predict(X_test)
acc_overall   = accuracy_score(y_test, y_pred)
acc_fraud     = accuracy_score(y_test[y_test==1], y_pred[y_test==1])
acc_non_fraud = accuracy_score(y_test[y_test==0], y_pred[y_test==0])

print(f"总准确率: {acc_overall:.4f}")
print(f"诈骗类准确率: {acc_fraud:.4f}")
print(f"非诈骗类准确率: {acc_non_fraud:.4f}")

# 7. 错误分析（仅用 call_type | fraud_type 统计）
test_df["pred"] = y_pred
error_df = test_df[test_df["is_fraud"] != test_df["pred"]].copy()

def error_tag(row):
    call = str(row.get("call_type", "")).strip()
    ftype = str(row.get("fraud_type", "")).strip()
    return f"{call} | {ftype}" if (call or ftype) else "Unknown"

error_df["error_reason"] = error_df.apply(error_tag, axis=1)
reason_table = error_df["error_reason"].value_counts()
print("\n=== 误判原因分布（call_type | fraud_type） ===")
print(reason_table)