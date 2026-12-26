"""Map a Find a Tender OCDS release to the lot-level rows the model consumes.

Shared by the corpus build and the forward log, so a live notice is featurised by exactly
the same code as a historical one. `verify_mapping.py` checks this against labels.parquet.
"""
import collections

def rows_from_release(r, keep_all=False):
    t = r.get('tender') or {}
    ocid = r.get('ocid'); rdate = r.get('date')
    lots = t.get('lots') or []
    bidmap = {}
    for s in ((r.get('bids') or {}).get('statistics') or []):
        if s.get('measure') != 'bids' or s.get('value') is None:
            continue
        bidmap[str(s.get('relatedLot')) if s.get('relatedLot') is not None else '__tender__'] = s.get('value')
    awards = r.get('awards') or []
    award_by_lot = collections.defaultdict(list)
    for a in awards:
        for l in (a.get('relatedLots') or ['__tender__']):
            award_by_lot[str(l)].append(a)
    lot_list = lots if lots else [{'id': '__tender__'}]
    tc, tcd = _cpv(t)
    if not tc:
        for it in (t.get('items') or []):
            c = it.get('classification') or {}
            if c.get('id'):
                tc, tcd = c.get('id'), c.get('description'); break
    out = []
    for lot in lot_list:
        lid = str(lot.get('id'))
        bc = bidmap.get(lid)
        if bc is None and len(lot_list) == 1:
            bc = bidmap.get('__tender__')
        aw = award_by_lot.get(lid, [])
        if bc is None and not aw and not keep_all:
            continue
        lc, lcd = _cpv(lot)
        if not lc:
            for it in (lot.get('items') or []):
                c = it.get('classification') or {}
                if c.get('id'):
                    lc, lcd = c.get('id'), c.get('description'); break
        val = (lot.get('value') or t.get('value') or {})
        award_val = [(a.get('value') or {}).get('amount') for a in aw]
        sup = [(s.get('name') or '') for a in aw for s in (a.get('suppliers') or [])]
        tp = t.get('tenderPeriod') or {}
        lb = t.get('legalBasis')
        out.append(dict(
            ocid=ocid, release_date=rdate, year=str(rdate)[:4],
            tender_id=t.get('id'), lot_id=lid, n_lots=len(lot_list),
            cpv=tc, cpv_lot=lc, cpv_desc=tcd or lcd,
            category=t.get('mainProcurementCategory'),
            method=t.get('procurementMethod'), method_details=t.get('procurementMethodDetails'),
            legal_basis=(None if lb is None else (str(lb.get('scheme', '')) + ':' + str(lb.get('id', ''))
                                                  if isinstance(lb, dict) else str(lb))),
            status=t.get('status'),
            buyer_id=(r.get('buyer') or {}).get('id'), buyer_name=(r.get('buyer') or {}).get('name'),
            title=t.get('title'), desc_len=len(t.get('description') or ''),
            tender_start=tp.get('startDate'), tender_end=tp.get('endDate'),
            value_amount=val.get('amount'), value_currency=val.get('currency'),
            lot_value=(lot.get('value') or {}).get('amount'),
            n_items=len(lot.get('items') or t.get('items') or []),
            n_docs=len(t.get('documents') or []),
            n_awards=len(aw), award_value=award_val[0] if award_val else None,
            award_date=aw[0].get('date') if aw else None,
            n_suppliers=len(sup), supplier_names='|'.join(sup)[:300],
            bid_count=bc, bid_source=('lot' if lid in bidmap else ('tender' if bc is not None else None)),
        ))
    return out

def _cpv(obj):
    c = (obj or {}).get('classification') or {}
    return c.get('id'), c.get('description')
