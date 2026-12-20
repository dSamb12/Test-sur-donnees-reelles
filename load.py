import gzip, pandas as pd
import xml.etree.ElementTree as ET
def load(path='DomesticDeclarations.xes.gz'):
    rows=[]; ev=[]
    with gzip.open(path) as f:
        for _, el in ET.iterparse(f, events=('end',)):
            if el.tag=='trace':
                a={c.get('key'):c.get('value') for c in el if c.tag in('string','float','int')}
                evs=[]
                for e in el.findall('event'):
                    d={c.get('key'):c.get('value') for c in e}
                    evs.append(d); d['case']=a['concept:name']
                ev+=evs
                rows.append(a); el.clear()
    return pd.DataFrame(rows), pd.DataFrame(ev)
if __name__=='__main__':
    c,e=load(); print(c.shape,e.shape); print(c.head()); 
    print(e['concept:name'].value_counts()); print(e['org:resource'].value_counts().head(10)); print(e['org:role'].value_counts())
    e['t']=pd.to_datetime(e['time:timestamp'],utc=True)
    g=e.groupby('case')['t'].agg(['min','max']); d=(g['max']-g['min']).dt.total_seconds()/86400
    print(d.describe(percentiles=[.5,.9,.95,.99]))
    c['Amount']=c['Amount'].astype(float); print(c['Amount'].describe()); print(c['BudgetNumber'].nunique(), c['DeclarationNumber'].nunique(), e['case'].nunique())
