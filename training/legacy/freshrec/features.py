"""Fresh word/character/author/metadata preprocessing fitted per training fold."""

from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import Ridge


def author_tokens(value):return [s.strip().casefold() for s in value.split(',') if s.strip()]


class Features:
    def __init__(self):
        self.word=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True)
        self.author=TfidfVectorizer(tokenizer=author_tokens,token_pattern=None,lowercase=False,min_df=2)
        self.venue=OneHotEncoder(handle_unknown='ignore')
        self.scaler=StandardScaler()

    def numeric(self,rows):
        result=[]
        for row in rows:
            missing=not row['year'];year=self.year_median if missing else float(row['year'])
            count=len(author_tokens(row['authors']))
            result.append([year,float(missing),np.log1p(count),float(not count),len(row['title'].split())])
        return np.asarray(result,dtype=float)

    def fit_transform(self,rows):
        self.training_ids=[r['id'] for r in rows]
        years=[float(r['year']) for r in rows if r['year']]
        self.year_median=float(np.median(years)) if years else 0.
        word=self.word.fit_transform([r['title'] for r in rows]);char=self.char.fit_transform([r['title'] for r in rows])
        counts=Counter(a for r in rows for a in set(author_tokens(r['authors'])))
        self.author_active=any(n>=2 for n in counts.values())
        authors=self.author.fit_transform([r['authors'] for r in rows]) if self.author_active else sparse.csr_matrix((len(rows),0))
        venue=self.venue.fit_transform([[r['venue']] for r in rows])
        numeric=sparse.csr_matrix(self.scaler.fit_transform(self.numeric(rows)))
        return sparse.hstack([word,char,authors,venue,numeric],format='csr')

    def transform(self,rows):
        return sparse.hstack([self.word.transform([r['title'] for r in rows]),self.char.transform([r['title'] for r in rows]),
                              self.author.transform([r['authors'] for r in rows]) if self.author_active else sparse.csr_matrix((len(rows),0)),
                              self.venue.transform([[r['venue']] for r in rows]),
                              sparse.csr_matrix(self.scaler.transform(self.numeric(rows)))],format='csr')


def fit(training,predictions):
    if any('Label' in r for rows in predictions for r in rows):raise ValueError('Prediction labels present')
    if {r['id'] for r in training}&{r['id'] for rows in predictions for r in rows}:raise ValueError('Train/prediction overlap')
    features=Features();x=features.fit_transform(training)
    model=Ridge(alpha=3.,solver='lsqr',tol=1e-8)
    model.fit(x,np.array([(int(r['Label'])-1)/4 for r in training]))
    values=[np.clip(model.predict(features.transform(rows)),0,1) for rows in predictions]
    return features,model,values
