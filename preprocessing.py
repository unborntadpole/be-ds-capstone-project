import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


nltk.data.path.append('./.venv/nltk_data')

# nltk.download('punkt', download_dir='./.venv/nltk_data')
# nltk.download('punkt_tab', download_dir='./.venv/nltk_data')
# nltk.download('stopwords', download_dir='./.venv/nltk_data')
# nltk.download('wordnet', download_dir='./.venv/nltk_data')


def preprocessing(df_test):
    df_test = df_test.rename(columns={
        'tweet_text': 'text'
    })

    df_test = df_test.dropna(subset=['text'])

    stop_words = set(stopwords.words('english'))
    if 'not' in stop_words:
        stop_words.remove('not')
    if 'no' in stop_words:
        stop_words.remove('no')

    lemmatizer = WordNetLemmatizer()

    def clean_text(text):
        text = text.lower()
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(text):
        tokens = word_tokenize(text)
        return [word for word in tokens if word not in stop_words]

    def lemmatize(tokens):
        return [lemmatizer.lemmatize(word) for word in tokens]

    df_test['clean_text'] = df_test['text'].apply(clean_text)
    df_test['tokens'] = df_test['clean_text'].apply(tokenize)
    df_test['lemmatized'] = df_test['tokens'].apply(lemmatize)
    df_test['final_text'] = df_test['lemmatized'].apply(lambda x: ' '.join(x))
    return df_test



def main():
    df_test = pd.read_csv("test_data.csv")
    df_test = df_test.rename(columns={"Tweet":"text"})
    df_test = preprocessing(df_test)
    df_test.to_csv("processed_test_data.csv", index=False)

    print("Test data preprocessing complete <.v.>")


if __name__ == "__main__":
    main()