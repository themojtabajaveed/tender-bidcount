import gzip, json, re, collections, os
import pandas as pd

YEARS=['2021','2022','2023','2024','2025','2026']
rows=[]
missing=collections.Counter()

def cpv_of(obj):
    c=(obj or {}).get('classification') or {}
    return c.get('id'), c.get('description')

for y in YEARS:
    with gzip.open(os.path.join(os.environ.get('BULK_DIR','bulk'), '%s.jsonl.gz'%y),'rt') as f:
        for line in f:
            r=json.loads(line)
            t=r.get('tender') or {}
            ocid=r.get('ocid'); rdate=r.get('date')
            lots=t.get('lots') or []
            bidmap={}
            for s in ((r.get('bids') or {}).get('statistics') or []):
                if s.get('measure')!='bids': continue
                v=s.get('value')
                if v is None: continue
                bidmap[str(s.get('relatedLot')) if s.get('relatedLot') is not None else '__tender__']=v
            awards=r.get('awards') or []
            award_by_lot=collections.defaultdict(list)
            for a in awards:
                rl=a.get('relatedLots') or ['__tender__']
                for l in rl: award_by_lot[str(l)].append(a)
            lot_list=lots if lots else [{'id':'__tender__'}]
            if not bidmap and not awards:
                missing['no_bid_no_award']+=1
                continue
            tc, tcd = cpv_of(t)
            if not tc:
                for it in (t.get('items') or []):
                    c = it.get('classification') or {}
                    if c.get('id'):
                        tc, tcd = c.get('id'), c.get('description'); break
            for lot in lot_list:
                lid=str(lot.get('id'))
                bc=bidmap.get(lid)
                if bc is None and len(lot_list)==1: bc=bidmap.get('__tender__')
                aw=award_by_lot.get(lid,[])
                if bc is None and not aw: continue
                lc,lcd=cpv_of(lot)
                if not lc:
                    for it in (lot.get('items') or []):
                        c = it.get('classification') or {}
                        if c.get('id'):
                            lc, lcd = c.get('id'), c.get('description'); break
                val=(lot.get('value') or t.get('value') or {})
                award_val=[ (a.get('value') or {}).get('amount') for a in aw ]
                sup=[ (s.get('name') or '') for a in aw for s in (a.get('suppliers') or []) ]
                tp=t.get('tenderPeriod') or {}
                rows.append(dict(
                    ocid=ocid, release_date=rdate, year=y,
                    tender_id=t.get('id'), lot_id=lid, n_lots=len(lot_list),
                    cpv=tc, cpv_lot=lc, cpv_desc=tcd or lcd,
                    category=t.get('mainProcurementCategory'),
                    method=t.get('procurementMethod'), method_details=t.get('procurementMethodDetails'),
                    legal_basis=(lambda lb: None if lb is None else (str(lb.get('scheme',''))+':'+str(lb.get('id','')) if isinstance(lb,dict) else str(lb)))(t.get('legalBasis')),
                    status=t.get('status'),
                    buyer_id=(r.get('buyer') or {}).get('id'), buyer_name=(r.get('buyer') or {}).get('name'),
                    title=t.get('title'), desc_len=len(t.get('description') or ''),
                    tender_start=tp.get('startDate'), tender_end=tp.get('endDate'),
                    value_amount=val.get('amount'), value_currency=val.get('currency'),
                    lot_value=(lot.get('value') or {}).get('amount'),
                    n_items=len(lot.get('items') or t.get('items') or []),
                    n_docs=len((t.get('documents') or [])),
                    n_awards=len(aw), award_value=award_val[0] if award_val else None,
                    award_date=aw[0].get('date') if aw else None,
                    n_suppliers=len(sup), supplier_names='|'.join(sup)[:300],
                    bid_count=bc, bid_source=('lot' if lid in bidmap else ('tender' if bc is not None else None)),
                ))
df=pd.DataFrame(rows)
df.to_parquet('labels.parquet', index=False)
print('rows',len(df),'missing buckets',dict(missing))
lab=df[df.bid_count.notna()]
print('labelled lots',len(lab),'unique ocid',lab.ocid.nunique())
print('\nper-year coverage:')
g=lab.groupby('year').agg(lots=('bid_count','size'), ocids=('ocid','nunique'),
                          med=('bid_count','median'), mean=('bid_count','mean'),
                          single=('bid_count', lambda s:(s==1).mean()*100),
                          p90=('bid_count', lambda s:s.quantile(0.9)))
print(g.round(2).to_string())
print('\nbid_source counts', lab.bid_source.value_counts().to_dict())
print('total rows by year', df.groupby('year').size().to_dict())
print('\nlegal_basis top', df.legal_basis.value_counts().head(5).to_dict())
print('method top', df.method.value_counts().head(5).to_dict())
print('category top', df.category.value_counts().head(5).to_dict())
print('value present share', round(100*df.value_amount.notna().mean(),1))
aw=df[df.n_awards>0]
print('\nlot rows with an award', len(aw), 'of which labelled', round(100*aw.bid_count.notna().mean(),1),'%')
print('lot rows without an award', len(df)-len(aw), 'of which labelled', round(100*df[df.n_awards==0].bid_count.notna().mean(),1),'%')
print('\ntop 10 bid counts', sorted(lab.bid_count.dropna())[-10:])
print('share >100 bids', round(100*(lab.bid_count>100).mean(),2),'%  share >1000', round(100*(lab.bid_count>1000).mean(),3),'%')
print('label quantiles', {q: float(lab.bid_count.quantile(q)) for q in [0.5,0.75,0.9,0.95,0.99,0.999]})
print('\nprocedure detail top', df.method_details.value_counts().head(6).to_dict())
