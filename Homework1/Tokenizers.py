import re
import pandas as pd
from collections import Counter
from scipy.sparse import coo_matrix

df = pd.read_csv("Train Data.csv")
df_val = pd.read_csv("Dev Data.csv")

#--------

def tokenize(string):
    tokens = string.split()
    
    return tokens

def build_term_doc_matrix_basic(df, min_freq=250):
    all_tokens = []
    temp_tokens = []
    for doc in df["generation"]:
        temp = tokenize(doc)
        temp_tokens.append(temp)
        
    for doc_tokens in temp_tokens:
        for token in doc_tokens:
            all_tokens.append(token)

    token_counts = Counter(all_tokens)

    vocab = []
    for word, count in token_counts.items():
        if count > min_freq:
            vocab.append(word)

    word_indices = {}
    for index, word in enumerate(sorted(vocab)):
        word_indices[word] = index

    tdm_rows = []
    tdm_cols = []
    tdm_vals = []

    for doc_index, document in enumerate(df["generation"]):
        counts = Counter(tokenize(document))
        for token, count in counts.items():
            if token in word_indices:
                tdm_rows.append(doc_index)
                tdm_cols.append(word_indices[token])
                tdm_vals.append(count)

    num_docs = len(df)
    vocab_size = len(word_indices)
    term_doc_matrix = coo_matrix((tdm_vals, (tdm_rows, tdm_cols)), shape=(num_docs, vocab_size)).tocsr()

    return term_doc_matrix, word_indices

def build_val_matrix_basic(df_val, word_indices_train):
    tdm_rows, tdm_cols, tdm_vals = [], [], []

    for doc_index, doc in enumerate(df_val["generation"]):
        counts = Counter(tokenize(doc))
        for token, count in counts.items():
            if token in word_indices_train:
                tdm_rows.append(doc_index)
                tdm_cols.append(word_indices_train[token])
                tdm_vals.append(count)

    num_docs = len(df_val)
    vocab_size = len(word_indices_train)
    X_val = coo_matrix((tdm_vals, (tdm_rows, tdm_cols)), shape=(num_docs, vocab_size)).tocsr()
    return X_val

#----------

def better_tokenize(string):
    string = string.lower()
    string = re.sub(r'[^a-zA-Z\s.,!?%\$\£"\'\-\>\[\]#]', "", string)
    tokens = string.split()
    
    filtered_tokens = []
    for i in tokens:
        if len(i) >= 2:
            filtered_tokens.append(i)
    tokens = filtered_tokens

    return tokens

def build_term_doc_matrix(df, min_freq=250):
    all_tokens = []
    temp_tokens = []
    for doc in df["generation"]:
        temp = better_tokenize(doc)
        temp_tokens.append(temp)
        
    for doc_tokens in temp_tokens:
        for token in doc_tokens:
            all_tokens.append(token)

    token_counts = Counter(all_tokens)

    vocab = []
    for word, count in token_counts.items():
        if count > min_freq:
            vocab.append(word)

    word_indices = {}
    for index, word in enumerate(sorted(vocab)):
        word_indices[word] = index

    tdm_rows = []
    tdm_cols = []
    tdm_vals = []

    for doc_index, document in enumerate(df["generation"]):
        counts = Counter(better_tokenize(document))
        for token, count in counts.items():
            if token in word_indices:
                tdm_rows.append(doc_index)
                tdm_cols.append(word_indices[token])
                tdm_vals.append(count)

    num_docs = len(df)
    vocab_size = len(word_indices)
    term_doc_matrix = coo_matrix((tdm_vals, (tdm_rows, tdm_cols)), shape=(num_docs, vocab_size)).tocsr()

    return term_doc_matrix, word_indices

def build_val_matrix(df_val, word_indices_train):
    tdm_rows, tdm_cols, tdm_vals = [], [], []

    for doc_index, doc in enumerate(df_val["generation"]):
        counts = Counter(better_tokenize(doc))
        for token, count in counts.items():
            if token in word_indices_train:
                tdm_rows.append(doc_index)
                tdm_cols.append(word_indices_train[token])
                tdm_vals.append(count)

    num_docs = len(df_val)
    vocab_size = len(word_indices_train)
    X_val = coo_matrix((tdm_vals, (tdm_rows, tdm_cols)), shape=(num_docs, vocab_size)).tocsr()
    return X_val