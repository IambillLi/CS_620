# Zeyang Li
# CS 620
# Dec 22, 2026 
# Purpose: Assignment-3 - Vectorization. This assignment takes the next step
#      of working with data and turning the tokenized data into vectorized
#          data that can be used for machine learning applications.
# 
# Application Requirements:
#     1. Utilize the tokenized data as input to create TD-IDF vectors.
#     2. Apply any necessary vectorization settings to optimize the vectors.
#     3. Compute any necessary statistics to validate the vectorization process.
#     4. Validate your results and provide summary information with objective evidence.
#
# Expected Results:
#     1. The Jupyter notebook will extract the relevant records from the 
#        provided dataset.
#     2. The notebook will apply tokenization techniques to the appropriate
#        fields of the extracted records.
#     3. The notebook will apply vectorization techniques to the tokenized data.
#     4. The notebook will provide summary statistics and validation of the 
#        vectorization process.
#
#
# Version       Author         Date              Description
###############################################################################
#    1          fjm            27-Jan-2026        Initial Template
###############################################################################

##
## Imports for handling the dataset and creating a dataframe
##
from datasets import load_dataset
from pandas import DataFrame

## Import the list of plants in a manner that can be easily consumed.
from plants import plants

## Import Spacy for tokenization.
import spacy
from spacy.tokens import Doc
from spacy.language import Language

## Import for TF-IDF Vectorization 
from sklearn.feature_extraction.text import TfidfVectorizer

## Enable or disable debug information
DEBUG1=False

## Load Spacy's language model
nlp = spacy.load("en_core_web_lg")

## Register the custom extension attribute on the document
## to support the custom tokenizer component.
if not (Doc.has_extension("filtered_tokens")):
    Doc.set_extension("filtered_tokens", default=None)

##
## Load the dataset, and create a representative pandas dataframe.
##
dataset = load_dataset("parquet", data_dir="/home/ubuntu/Desktop/Data/Wikipedia", data_files="train*.parquet", split = "train")
df = dataset.to_pandas()

## Create a subset of the dataframe that contains only the plant records.
dfSub = df.loc[df['title'].isin(plants)]
if DEBUG1:
    print(len(dfSub), " records found matching plant list.")
    print(dfSub.iloc[0])
    print(type(dfSub))
    print(type(dfSub.iloc[0]))
    print(dfSub.iloc[0].to_list()[1])
    print(dfSub['title'].to_list())

## Select the 'maintext' field for tokenization
corpus = dfSub['maintext'].to_list()

## 
## Define custom component for the tokenizer to remove stop words
## and punctuation.
##
@Language.component("snhu_tokenizer")
def snhu_tokenizer(doc):
    ##
    ## Filter out tokens with the following characteristics:
    ##   1. Stop Words
    ##   2. Punctuation
    ##
    filtered_tokens = [ token for token in doc if ((not token.is_stop) and (not token.is_punct) and (not token.is_space)) ]

    ## Assign to the registered extension attribute of the doc
    doc._.filtered_tokens = filtered_tokens

    ## Return the processed doc
    return doc

## Add the custom component to the pipeline at the end of the process
##
## Note: This works well when you are only working with single documents.
##      When working with multiple documents, you need to accumulate the 
##      documents first, then re-process the combined document to get
##      accurate results. (The Doc.from_docs() method does not preserve 
##      custom pipeline component results.)
##
## If you are always working with multiple documents, you should comment
## this out to improve performance - you will call the custom component
## directly after combining the documents.
##  
nlp.add_pipe("snhu_tokenizer", last=True)

##
## TODO:
## You are going to create another custom tokenizer method that will
## be called by the TF-IDF vectorizer from SCI-Kit Learn. This eliminates
## the need to separately tokenize the documents prior to vectorization.

def snhu_tfidf_tokenizer(document):
    doc = nlp(document)
    return [
        token.lemma_.lower()
        for token in doc._.filtered_tokens
        if token.lemma_.strip()
    ]


# Create TF-IDF vectors using the custom tokenizer.
vectorizer = TfidfVectorizer(
    tokenizer=snhu_tfidf_tokenizer,
    token_pattern=None,
    lowercase=False,
    min_df=1,
    norm="l2",
    smooth_idf=True
)

tfidf_matrix = vectorizer.fit_transform(corpus)
feature_names = vectorizer.get_feature_names_out()

# Summarize the extracted documents and vectorization.
print("Articles found:", len(dfSub))
print("Article titles:", dfSub["title"].to_list())

missing = sorted(set(plants) - set(dfSub["title"]))
print("Plant titles not found:", missing)

print("\nMatrix shape:", tfidf_matrix.shape)
print("Unique tokens:", len(feature_names))
print("Sample features:", feature_names[:30])

total_cells = tfidf_matrix.shape[0] * tfidf_matrix.shape[1]
sparsity = 100 * (1 - tfidf_matrix.nnz / total_cells)
print(f"Zero-valued entries: {sparsity:.2f}%")

print("\nTF-IDF array:")
print(tfidf_matrix.toarray())

# Display the highest-weight terms for each article.
print("\nTOP TERMS BY ARTICLE")
for index, title in enumerate(dfSub["title"]):
    row = tfidf_matrix.getrow(index)
    top_positions = row.data.argsort()[::-1][:7]

    print(f"\n{title}")
    for position in top_positions:
        term = feature_names[row.indices[position]]
        weight = row.data[position]
        print(f"  {term}: {weight:.4f}")

print("\nDOCUMENT EXAMPLES")
print("Total documents:", len(corpus))

for i in range(min(3, len(corpus))):
    print("\nTitle:", dfSub["title"].iloc[i])
    print("maintext:", " ".join(corpus[i].split())[:180], "...")

print("\nTOKENIZATION AND TF-IDF EXAMPLE")

i = dfSub["title"].to_list().index("Pilea peperomioides")
doc = nlp(corpus[i])

print("Article:", dfSub["title"].iloc[i])
print("Original text:", doc[:25].text)
print("Filtered lowercase lemmas:", [
    t.lemma_.lower() for t in doc._.filtered_tokens
    if t.i < 25 and t.lemma_.strip()
])

print("\nHighest-weight terms from the full article:")
row = tfidf_matrix.getrow(i)
for position in row.data.argsort()[::-1][:5]:
    term = feature_names[row.indices[position]]
    print(f"{term}: {row.data[position]:.4f}")

import numpy as np

print("\nSPARSE MATRIX RESULTS")
print(tfidf_matrix)
print("Nonzero entries:", tfidf_matrix.nnz)

print("\nTERM STATISTICS")
document_frequency = np.asarray(
    (tfidf_matrix > 0).sum(axis=0)
).ravel()

for j in range(min(10, len(feature_names))):
    print(
        f"{feature_names[j]}: "
        f"document frequency={document_frequency[j]}, "
        f"IDF={vectorizer.idf_[j]:.4f}"
    )

print("\nVALIDATION CHECKS")
row_norms = np.sqrt(
    tfidf_matrix.multiply(tfidf_matrix).sum(axis=1)
).A1

checks = {
    "One row per article":
        tfidf_matrix.shape[0] == len(corpus),
    "One column per feature":
        tfidf_matrix.shape[1] == len(feature_names),
    "All weights are finite":
        np.isfinite(tfidf_matrix.data).all(),
    "All weights are nonnegative":
        (tfidf_matrix.data >= 0).all(),
    "No empty article vectors":
        (row_norms > 0).all(),
    "All rows have L2 norm of 1":
        np.allclose(row_norms, 1.0),
}

for description, passed in checks.items():
    print(f"{description}: {'PASS' if passed else 'FAIL'}")