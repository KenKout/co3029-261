"""Prepare fresh grouped partitions from the untouched competition ZIP."""

from collections import Counter
import csv
import html
import io
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .common import digest,read_json,read_rows,write_json,write_rows,checksums

COLUMNS=['id','title','venue','year','authors','doi']
DIRECTORY='data/freshrec_v1'


def normalized(value): return ' '.join(unicodedata.normalize('NFC',html.unescape(value)).split())


def title_key(value): return ' '.join(re.findall(r'\w+',normalized(value).casefold()))


def decode(raw,labeled):
    from src.rtf_reader import rtf_to_text  # Generic decoder only; no cache/model imports.
    text=raw.decode('utf-8-sig');rtf=text.lstrip().startswith('{\\rtf')
    if rtf:
        text=rtf_to_text(text)
        text=re.sub(r"\\'([0-9a-fA-F]{2})",lambda m:bytes.fromhex(m[1]).decode('cp1252'),text)
    reader=csv.DictReader(io.StringIO(text),strict=True)
    assert reader.fieldnames==COLUMNS+(['Label'] if labeled else [])
    result=[]
    for original in reader:
        if None in original or any(v is None for v in original.values()):raise ValueError('Malformed CSV')
        row={k:normalized(v) for k,v in original.items()}
        assert row['id'] and title_key(row['title'])
        assert not row['year'] or re.fullmatch(r'\d{4}',row['year'])
        assert not any(re.search(r"\ufffd|[\ud800-\udfff]|\\(?:u-?\d+|'[a-fA-F0-9]{2})",row[k]) for k in ['title','venue','authors'])
        if labeled:assert row['Label'] in {'1','2','3','4','5'}
        result.append(row)
    assert len(result)==len({r['id'] for r in result})
    return result,rtf


def groups(rows):
    titles=[title_key(r['title']) for r in rows]
    identifiers=[]
    for row in rows:
        value=unquote(row['doi']).casefold();value=re.sub(r'^https?://(?:dx\.)?doi\.org/','',value)
        if re.fullmatch(r'10\.\d{4,9}/\S+',value):key='doi:'+value
        else:
            match=re.fullmatch(r'https?://(?:www\.)?semanticscholar\.org/paper/([a-f0-9]{40})/?',value)
            key='s2:'+match[1] if match else ''
        identifiers.append(key)
    valid={key for key in identifiers if key and len({t for t,k in zip(titles,identifiers) if k==key})==1}
    parents=list(range(len(rows)));seen={}
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    for i,(title,key) in enumerate(zip(titles,identifiers)):
        for value in ['title:'+title]+([key] if key in valid else []):
            if value in seen:
                a,b=root(i),root(seen[value]);parents[max(a,b)]=min(a,b)
            else:seen[value]=i
    return ['g_'+rows[root(i)]['id'] for i in range(len(rows))]


def prepare(archive,directory=DIRECTORY):
    directory=Path(directory)
    if directory.exists():raise ValueError('Preserve prepared inputs; use a new version')
    with zipfile.ZipFile(archive) as bundle:
        entries=[i for i in bundle.infolist() if not i.is_dir()]
        wanted=['train.csv','test.csv','submission.csv'];raw={}
        for name in wanted:
            matches=[i.filename for i in entries if Path(i.filename).name.casefold()==name]
            if len(matches)!=1:raise ValueError('Ambiguous/missing ZIP member '+name)
            raw[name]=bundle.read(matches[0])
    train,_=decode(raw['train.csv'],True);test,rtf=decode(raw['test.csv'],False)
    sample=list(csv.DictReader(io.StringIO(raw['submission.csv'].decode('utf-8-sig'))))
    assert len(train)==2494 and len(test)==len(sample)==596
    assert len({r['id'] for r in train+test})==3090
    assert len({r['id'] for r in sample})==596 and {r['id'] for r in sample}=={r['id'] for r in test}
    assert list(sample[0])==['id','priority']
    for row,group in zip(train+test,groups(train+test)):row['group']=group
    strata=[r['venue']+'_'+r['Label'] for r in train]
    cv=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    assignments=np.full(len(train),-1,dtype=int)
    for fold,(_,va) in enumerate(cv.split(np.zeros(len(train)),strata,[r['group'] for r in train])):assignments[va]=fold
    for row,fold in zip(train,assignments):row['fold']=str(int(fold))
    directory.mkdir(parents=True)
    write_rows(directory/'train.csv',train);write_rows(directory/'test.csv',test);write_rows(directory/'sample.csv',sample)
    manifest={'protocol':'freshrec-raw-zip-grouped-v1','archive_sha256':digest(archive),
              'member_sha256':{k:__import__('hashlib').sha256(v).hexdigest() for k,v in raw.items()},
              'train_rows':2494,'test_rows':596,'seed':42,'folds':5,'test_RTF_decoded':rtf,
              'features_from_original_columns_only':True,'historical_predictions_or_embeddings_read':False,
              'split':'SGKF venue+Label, train groups disjoint; no held-out test labels',
              'training_population':'All venues including ICLP; full refit uses all2494train rows',
              'primary_scoring_population':'NonICLP validation, because visible test has noICLP; all duplicate rows remain and groups stay together',
              'label_counts':dict(Counter(r['Label'] for r in train)),
              'duplicate_train_groups':sum(n>1 for n in Counter(r['group'] for r in train).values()),
              'files_sha256':checksums(directory)}
    write_json(directory/'manifest.json',manifest);return manifest


def load(directory=DIRECTORY):
    directory=Path(directory);manifest=read_json(directory/'manifest.json')
    for name,expected in manifest['files_sha256'].items():assert digest(directory/name)==expected
    train,test,sample=[read_rows(directory/name) for name in ['train.csv','test.csv','sample.csv']]
    assert groups(train+test)==[r['group'] for r in train+test]
    for fold in range(5):
        tr=[r for r in train if int(r['fold'])!=fold];va=[r for r in train if int(r['fold'])==fold]
        assert not {r['group'] for r in tr}&{r['group'] for r in va}
    return train,test,sample,manifest
