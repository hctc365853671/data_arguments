import jieba
from sklearn.feature_extraction.text import TfidfVectorizer

# 几份文档
docs = [
    "艾尔登法环是一款开放世界游戏",
    "黑魂是宫崎英高做的动作游戏",
    "iPhone 是苹果公司的手机产品"
]

# 分词函数
def cut_word(text):
    return " ".join(jieba.lcut(text))

# 全部分词
cut_docs = [cut_word(d) for d in docs]

# 初始化TF-IDF
vec = TfidfVectorizer()
tfidf_matrix = vec.fit_transform(cut_docs)

# 词表
words = vec.get_feature_names_out()
print("词表：", words)
print("\nTF-IDF 矩阵：")
print(tfidf_matrix.toarray())

# 拿一个词对应的权重
print("\n词 -> 索引：", vec.vocabulary_)
