# Zeyang Li
# CS 620
# Dec 16, 2025 

# Purpose: Assignment-2 - Tokenization. This assignment begins the process
#          of working with data and extracting useful tokens from the 
#          language present in the data records. This is a critical step
#          in the formation of a NLP pipeline as it provides the basis for
#          analysis and it is a primary impact on the quality of the results.
# 
# Application Requirements:
#     1. Identify the dataset elements that contain the data for tokenization.
#     2. Implement code that extracts the necessary records from the provided
#        dataset (topic extraction).
#     3. Apply tokenization techniques to the appropriate fields of the 
#        extracted records.
#     4. Demontrate NLP application capable results by showing tokenization
#        results from at least 3 representative records and a summary check.
#
# Expected Results:
#     1. The Jupyter notebook will extract the relevant records from the 
#        provided dataset.
#     2. The notebook will apply tokenization techniques to the appropriate
#        fields of the extracted records.
#     3. The notebook will provide summary results of the tokenization
#        process to validate successful completion.
#
#
# Version       Author         Date              Description
###############################################################################
#    1          fjm            26-Jan-2026        Initial Template
###############################################################################

##
## Imports for handling the dataset and creating a dataframe
##
from datasets import load_dataset
from pandas import DataFrame

## Import the list of minerals in a manner that can be easily consumed.
from minerals import minerals

## Import Spacy for tokenization.
import spacy
from spacy.tokens import Doc
from spacy.language import Language

## Enable or disable debug information
DEBUG1=False

## Load Spacy's language model
nlp = spacy.load("en_core_web_lg")
if not Doc.has_extension("filtered_tokens"):
    Doc.set_extension("filtered_tokens", default=None)


## Register the custom extension attribute on the document
## to support the custom tokenizer component.

##
## Load the dataset, and create a representative pandas dataframe.
##
dataset = load_dataset("parquet", data_dir="/home/ubuntu/Desktop/Data/Wikipedia", data_files="train*.parquet", split = "train")
df = dataset.to_pandas()


## Create a subset of the dataframe that contains only the mineral records.
# Match article titles against the provided mineral list.
mineral_names = {name.strip().casefold() for name in minerals}

dfSub = df.loc[
    df["title"].fillna("").str.strip().str.casefold().isin(mineral_names)
].copy()

# Keep records with usable article text.
dfSub = dfSub.dropna(subset=["maintext"])
dfSub = dfSub[dfSub["maintext"].str.strip().ne("")]
dfSub = dfSub.reset_index(drop=True)

if DEBUG1:
    ## DEBUG: Helpful print statements go here
    pass

## Select the appropriate field for tokenization
# Tokenize the article content.
trial = dfSub["maintext"]

## Define our list of doc items for accumulation
docAccumulate = []

## 

## Define custom component for the tokenizer to remove stop words,
## whitespace, and punctuation.
##
@Language.component("snhu_tokenizer")
def snhu_tokenizer(doc):
    """Filter unwanted tokens while preserving important scientific meaning."""
    protected_symbols = {
        "Am", "As", "At", "Be", "Ca",
        "He", "I", "In", "No", "Re"
    }

    negation_words = {
        "no", "not", "nor", "neither",
        "never", "without", "n't"
    }

    doc._.filtered_tokens = [
        token.text
        for token in doc
        if not token.is_space
        and not token.is_punct
        and (
            not token.is_stop
            or token.text in protected_symbols
            or token.lower_ in negation_words
        )
    ]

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

## Process each appropriate record through the spacy NLP pipeline
## You will have to process in multiple steps due to the volume of data.
##
if len(trial) < 3:
    raise ValueError(
        "Fewer than three mineral records were found. "
        "Check the title matching and dataset."
    )

print(f"Mineral records selected: {len(dfSub):,}")

# Allow the tokenizer to handle the longest selected article.
nlp.max_length = max(
    nlp.max_length,
    int(trial.str.len().max()) + 1
)

# Run tokenization and our filter without unnecessary model components.
with nlp.select_pipes(enable=["snhu_tokenizer"]):
    for item in trial:
        doc = nlp(item)
        docAccumulate.append(doc)

##

## Combine the tokenized information into a single document and
## Re-run the custom tokenizer component on the combined document
# Combine documents without copying their custom filtered lists.
combined_doc = Doc.from_docs(
    docAccumulate,
    ensure_whitespace=False,
    exclude=["user_data"]
)

# Rebuild the filtered list for the combined document.
combined_doc = snhu_tokenizer(combined_doc)

# Display tokenization samples from three mineral articles.
print("\nTOKENIZATION EXAMPLES")

for index in range(3):
    row = dfSub.iloc[index]
    sample_doc = docAccumulate[index]

    print(f"\nRecord {index + 1}: {row['title']}")
    print(f"Source: {row['url']}")
    print("Original text preview:")
    print(row["maintext"][:300])

    print("\nFirst 40 tokens before filtering:")
    print([token.text for token in sample_doc][:40])

    print("\nFirst 40 tokens after filtering:")
    print(sample_doc._.filtered_tokens[:40])

    print(f"Total tokens in record: {len(sample_doc):,}")
    print(
        "Filtered tokens retained in record: "
        f"{len(sample_doc._.filtered_tokens):,}"
    )

# Display totals for the complete selected mineral corpus.
filtered_tokens = combined_doc._.filtered_tokens
unique_tokens = set(filtered_tokens)

print("\nCORPUS TOKENIZATION SUMMARY")
print(f"Mineral records processed: {len(docAccumulate):,}")
print(f"Total tokens before filtering: {len(combined_doc):,}")
print(f"Total filtered tokens retained: {len(filtered_tokens):,}")
print(
    "Total unique filtered tokens (case-sensitive): "
    f"{len(unique_tokens):,}"
)
print(
    "Total tokens removed: "
    f"{len(combined_doc) - len(filtered_tokens):,}"
)
print("\nFirst 50 unique filtered tokens:")
print(sorted(unique_tokens)[:50])
