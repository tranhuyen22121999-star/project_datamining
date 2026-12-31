"""Luật kết hợp bằng Apriori/FP-Growth.

Phụ trách: Người A.
"""
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

LABEL_ITEMS = {0: "LABEL=negative", 1: "LABEL=neutral", 2: "LABEL=positive"}
_COLUMNS = ["antecedent", "label", "support", "confidence", "lift", "count"]


def mine_rules(transactions, min_support, min_confidence, algorithm="fpgrowth", max_len=4):
    """Khai phá luật dạng tập từ sang nhãn cảm xúc.

    Args:
        transactions: danh sách tập từ kèm nhãn (mỗi tập có một phần tử
            trong LABEL_ITEMS).
        min_support: độ hỗ trợ tối thiểu.
        min_confidence: độ tin cậy tối thiểu.
        algorithm: "fpgrowth" hoặc "apriori".
        max_len: số phần tử tối đa của một tập phổ biến (tính cả nhãn).

    Returns:
        DataFrame gồm luật, support, confidence, lift.
    """
    miner = {"fpgrowth": fpgrowth, "apriori": apriori}[algorithm]
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions, sparse=True)
    onehot = pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)
    itemsets = miner(onehot, min_support=min_support, use_colnames=True, max_len=max_len)
    support = dict(zip(itemsets["itemsets"], itemsets["support"]))
    labels = set(LABEL_ITEMS.values())
    rows = []
    for items, value in support.items():
        found = items & labels
        antecedent = items - found
        if len(found) != 1 or not antecedent:
            continue
        label = next(iter(found))
        confidence = value / support[antecedent]
        if confidence >= min_confidence:
            rows.append((
                ", ".join(sorted(antecedent)), label.split("=")[1], value, confidence,
                confidence / support[frozenset(found)], round(value * len(transactions)),
            ))
    result = pd.DataFrame(rows, columns=_COLUMNS)
    return result.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)